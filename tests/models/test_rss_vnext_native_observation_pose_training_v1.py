from dataclasses import replace
import pytest
import torch
from models.rss_vnext.material_observation_pose_v1 import (
    NativeObservationPoseTargetsV1,_indexed_observation_pose_v1,
    native_observation_pose_terms_v1,frozen_observation_pose_parent_sha256_v1)
from models.rss_vnext.material_record_pose_v1 import MaterialCanonicalPoseBridgeV1
from models.rss_vnext.material_bind_relation_v1 import MaterialBindRelationV1
from models.rss_vnext.native_material_training_v1 import (
    OBSERVATION_POSE_STAGE,OBSERVATION_POSE_OWNERS,configure_material_stage_v1,
    frozen_material_stage_state_sha256_v1,NativeMaterialTrainerV1)
from tests.models.test_rss_vnext_native_canonical_record_geometry_v1 import fixture
from tests.models.test_rss_vnext_material_domain_v1 import _case
from tests.models.test_rss_vnext_unified_character_model import model
from models.axis.rig_program_model_v6 import AXISSequenceV6,RigProgramEventV6,RigTokenKindV6 as K


def test_native_pose_bridge_real_lbs_gradient_and_independent_replay():
    w,s,g,a=fixture()
    x,j,basis=g.bind_evaluation(w,s,**a)
    bind=MaterialBindRelationV1(x.float(),j.float(),basis.float())
    source_m=torch.eye(4)[None]
    source_m[0,:3,:3]=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    source_m[0,:3,3]=torch.tensor([.3,-.2,.1])
    source_y=w.vertices@source_m[0,:3,:3].T+source_m[0,:3,3]
    t=NativeObservationPoseTargetsV1(source_m,source_y,
        torch.ones(3,dtype=torch.bool),torch.ones(1,dtype=torch.bool),
        torch.ones(1,dtype=torch.bool))
    bridge=MaterialCanonicalPoseBridgeV1(16,2)
    seq=AXISSequenceV6.from_events([RigProgramEventV6(K.BOS),
        RigProgramEventV6(K.JOINT,coord_indices=(128,128,128)),RigProgramEventV6(K.EOS)],
        device=torch.device("cpu"))
    pred=_indexed_observation_pose_v1(bridge,bind,torch.randn(1,1,16),
        torch.randn(1,4,16),(-1,),s,w.faces,seq)
    kw=dict(prediction=pred,student_bind=bind,targets=t,witness=w,native_skin=s,
        canonical=g,native_bind_joints=j,parents=(-1,))
    terms=native_observation_pose_terms_v1(**kw)
    assert set(terms)=={"observation_position","observation_local_rotation","observation_root_translation"}
    sum(terms.values()).backward()
    for param in (bridge.read.in_proj_weight,bridge.pose[-1].weight):
        assert param.grad is not None and bool(torch.isfinite(param.grad).all()) and param.grad.norm()>0
    assert bridge.fuse[0].weight.grad is None
    with pytest.raises(ValueError,match="INDEPENDENT_REPLAY_HOLD"):
        native_observation_pose_terms_v1(**dict(kw,targets=replace(t,source_posed_xyz=source_y+1)))
    masked=native_observation_pose_terms_v1(**dict(kw,targets=replace(t,root_translation_mask=torch.zeros(1,dtype=torch.bool))))
    assert "observation_root_translation" not in masked


def test_v8_pose_stage_frozen_parent_scope_and_optimizer():
    old,_,_,_=_case()
    net=model(replace(old.cfg,tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24))
    owners=configure_material_stage_v1(net,OBSERVATION_POSE_STAGE)
    assert owners and all(n.startswith(OBSERVATION_POSE_OWNERS) for n in owners)
    assert not net.training and not net.tessa.material_domain.training
    opt=torch.optim.AdamW([p for p in net.parameters() if p.requires_grad])
    NativeMaterialTrainerV1(net,opt,OBSERVATION_POSE_STAGE)
    frozen=frozen_material_stage_state_sha256_v1(net)
    parent=frozen_observation_pose_parent_sha256_v1(net)
    with torch.no_grad():
        net.tessa.material_domain.record_pose_bridge.pose[-1].bias.add_(1)
    assert frozen_material_stage_state_sha256_v1(net)==frozen
    assert frozen_observation_pose_parent_sha256_v1(net)==parent
    with torch.no_grad():
        net.tessa.material_domain.record_pose_bridge.fuse[0].bias.add_(1)
    # Fuse belongs to the downstream edit stage, not the matrix objective.
    assert frozen_material_stage_state_sha256_v1(net)==frozen
    assert frozen_observation_pose_parent_sha256_v1(net)==parent
    with torch.no_grad():
        net.tessa.material_domain.record_codec.xyz_head.bias.add_(1)
    assert frozen_material_stage_state_sha256_v1(net)!=frozen
    assert frozen_observation_pose_parent_sha256_v1(net)!=parent
