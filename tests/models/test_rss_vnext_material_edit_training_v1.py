from dataclasses import replace
import pytest
import torch
from models.rss_vnext.material_edit_training_v1 import (
    MaterialEditTrainingPolicyV1,frozen_edit_parent_sha256_v1)
from models.rss_vnext.material_observation_pose_v1 import (
    GeneratedObservationPosePolicyV1,frozen_observation_pose_parent_sha256_v1)
from models.rss_vnext.material_record_search_v1 import (
    MaterialEditSearchBudgetV1,bounded_edit_rollout_v1)
from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditOutcomeV1
from models.rss_vnext.native_material_training_v1 import (
    EDIT_STAGE,EDIT_OWNERS,configure_material_stage_v1,
    frozen_material_stage_state_sha256_v1,NativeMaterialTrainerV1)
from tests.models.test_rss_vnext_material_domain_v1 import _case
from tests.models.test_rss_vnext_unified_character_model import model
from tests.models.test_rss_vnext_material_record_search_v1 import fixture


def test_edit_policy_binding_and_budget():
    boot=GeneratedObservationPosePolicyV1(3,4,64,16,64,128,(.1,.5),.01,.01)
    p=MaterialEditTrainingPolicyV1(boot,MaterialEditSearchBudgetV1(1,0,1,16,8),
        4,.1,64,.01)
    assert p.binding_fields()["search"]["max_nodes"]==16
    for invalid in (replace(p,max_choices=3),replace(p,max_delta=float("nan")),
                    replace(p,search=replace(p.search,max_nodes=513))):
        with pytest.raises(ValueError,match="BUDGET"):
            invalid.binding_fields()


def test_edit_optimizer_frozen_parent_scope():
    old,_,_,_=_case()
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24))
    owners=configure_material_stage_v1(net,EDIT_STAGE)
    assert owners and all(n.startswith(EDIT_OWNERS) for n in owners)
    assert not net.training and not net.tessa.material_domain.training
    assert not net.tessa.material_domain.record_pose_bridge.training
    assert net.tessa.material_domain.record_pose_bridge.fuse.training
    assert all(p.requires_grad for p in net.tessa.material_domain.record_pose_bridge.fuse.parameters())
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad])
    NativeMaterialTrainerV1(net,opt,EDIT_STAGE)
    frozen=frozen_material_stage_state_sha256_v1(net)
    obs=frozen_observation_pose_parent_sha256_v1(net)
    parent=frozen_edit_parent_sha256_v1(net)
    with torch.no_grad():
        net.tessa.material_domain.record_edit_policy.score[-1].bias.add_(1)
        net.tessa.material_domain.record_pose_bridge.fuse[0].bias.add_(1)
    assert frozen_material_stage_state_sha256_v1(net)==frozen
    assert frozen_observation_pose_parent_sha256_v1(net)==obs
    assert frozen_edit_parent_sha256_v1(net)==parent
    with torch.no_grad():
        net.tessa.material_domain.record_pose_bridge.pose[-1].bias.add_(1)
    assert frozen_edit_parent_sha256_v1(net)!=parent


def test_actual_bounded_rollout_score_and_delta_gradient():
    policy,state,memory,realize=fixture()
    calls=[]
    def evaluate(s):
        calls.append(s.retained_faces.clone())
        return MaterialEditOutcomeV1({"q":(s.bank.xyz-.2).square().mean()+.1*len(s.retained_faces)})
    r=bounded_edit_rollout_v1(policy,state,memory,budget=MaterialEditSearchBudgetV1(1,0,1,16,8),
        max_vertices=12,max_delta=.1,edit_penalty=.01,realize=realize,
        add_search=lambda _:(),evaluate=evaluate,cost_weights={"q":1.})
    assert r.evaluated_nodes==len(calls)>1
    assert r.loss.requires_grad
    r.loss.backward()
    for p in (policy.score[-1].weight,policy.delta[-1].weight):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0
