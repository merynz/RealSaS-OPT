"""Opt-in refined AXIS ABI: native teacher -> causal loss -> emitted payload."""
from dataclasses import asdict, replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from models.rss_vnext.experts.axis.rig_program_model_v6 import (
    AXISRigProgramConfigV6, AXISRigProgramModelV6, AXISSequenceV6,
    RigProgramEventV6, RigTokenKindV6 as K,
    qualified_axis_rig_skin_sequence_loss_v6, refined_coordinate_payload_v1,
)
from models.rss_vnext.experts.axis.rig_program_decode_v6 import _event_point
from models.rss_vnext.axis_causal_kv_cache_v1 import AXISV6CausalKVCacheV1
from models.rss_vnext.humanoid_reciprocal_skin_v1 import (
    axis_joint_rest_from_sequence_v1,axis_joint_rest_from_cas_events_v1,
)
from models.rss_vnext.native_rig_materialized_binding_v1 import build_native_axis_scaffold_v1
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1

def config():
    return AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
        max_sequence_length=32,max_pointer_entities=8,coord_bins=1024,
        coord_min=-256,coord_max=256,coordinate_policy="CORE_TAIL_REFINED_V1",
        root_policy="NATIVE_FOREST_V1")

def native_arrays():
    return dict(native_node_ids=np.array([3,7]),parent_joint_index=np.array([-1,0]),
        joint_xyz=np.array([[.1,.2,100.3],[.2,.4,-100.7]],np.float64),
        joint_rotation_candidate=np.array([[1.,0.,0.,0.,1.,0.]]*2),
        joint_rotation_numeric_valid=np.array([True,True]),
        joint_role_anchor_candidate=np.array([-1,-1]))

def test_refined_native_scaffold_and_qualified_causal_loss():
    torch.manual_seed(4)
    cfg=config()
    assert AXISRigProgramConfigV6.from_dict(cfg.to_dict())==cfg
    model=AXISRigProgramModelV6(cfg)
    wrapped=SimpleNamespace(axis=model,cfg=SimpleNamespace(skin_tokens_per_joint=1))
    seq,nodes=build_native_axis_scaffold_v1(model=wrapped,rig_arrays=native_arrays())
    assert nodes==(3,7)
    mask,fine=refined_coordinate_payload_v1(seq)
    assert mask.sum()==2
    assert (fine[:,2]!=512).any()
    scene=torch.randn(1,4,16,requires_grad=True)
    total,parts=qualified_axis_rig_skin_sequence_loss_v6(model,scene,seq,
        tokens_per_joint=1,executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
        control_intervention_qualified=False,frame_dof_qualified=False,
        skeleton_prefix_only=True)
    assert torch.isfinite(total) and parts["coordinate_refinement"]>0
    total.backward()
    assert model.coordinate_refinement.predictor[-1].weight.grad.abs().sum()>0
    assert model.fine_coordinate_projection.weight.grad.abs().sum()>0
    assert model.coord_head.weight.grad.abs().sum()>0
    assert scene.grad.abs().sum()>0
    xyz,parents=axis_joint_rest_from_sequence_v1(seq,cfg)
    assert parents==(-1,0)
    assert torch.linalg.vector_norm(xyz.double()-torch.tensor(native_arrays()["joint_xyz"]),dim=-1).max()<.0068
    bad=seq.scalar_params.clone();bad[0,1,3]=0
    with pytest.raises(ValueError,match="REFINED_COORDINATE_PAYLOAD"):
        replace(seq,scalar_params=bad).validate(cfg)
    with pytest.raises(ValueError,match="PAYLOAD_REQUIRED"):
        cfg.decode_coordinates(seq.coord_indices[mask])
    with pytest.raises(ValueError,match="ALTERNATE_CONDITIONING_NOT_MIGRATED"):
        qualified_axis_rig_skin_sequence_loss_v6(model,scene,seq,
            tokens_per_joint=1,executable_constraint_operators=RIG_CONSTRAINT_OPERATOR_IDS_V1,
            control_intervention_qualified=False,skeleton_prefix_only=True,
            student_coordinate_prefix_mix=.5)

@torch.no_grad()
def test_refined_generated_payload_kv_and_persisted_decode_agree():
    torch.manual_seed(5)
    cfg=config();model=AXISRigProgramModelV6(cfg).eval()
    # Choose delimiters whenever legal. The grammar requires one frame
    # per joint and one skin token per joint; the locked prefix supplies
    # coordinates solely for this generation test.
    model.kind_head.weight.zero_();model.kind_head.bias.zero_()
    for k in (K.FRAMES_START,K.CONTROLS_START,K.CHAINS_START,K.CONSTRAINTS_START,
              K.ANCHORS_START,K.SKIN_START,K.EOS):
        model.kind_head.bias[int(k)]=10
    scene=torch.randn(1,3,16)
    xyz=torch.tensor(native_arrays()["joint_xyz"],dtype=torch.float32)[None]
    events=model.generate_events(scene,tokens_per_joint=1,max_steps=32,
        aligned_body_joint_xyz=xyz,body_template_parents=(-1,0),
        allow_additional_joints=False)
    seq=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    seq.validate(cfg)
    result,parents=axis_joint_rest_from_sequence_v1(seq,cfg)
    stored=[dict(asdict(e),kind=int(e.kind)) for e in events]
    replay,rparents=axis_joint_rest_from_cas_events_v1(stored,cfg)
    assert parents==rparents==(-1,0)
    torch.testing.assert_close(result,replay,atol=0,rtol=0)
    points=torch.tensor([_event_point(cfg,e) for e in events if e.kind==K.JOINT])
    torch.testing.assert_close(points,result,atol=0,rtol=0)
    assert torch.linalg.vector_norm(result-xyz[0],dim=-1).max()<.0068
    cache=AXISV6CausalKVCacheV1(model,scene)
    full=model(scene,seq)
    for i,e in enumerate(events):
        out=cache.consume(e)
        torch.testing.assert_close(out["hidden"][0,0],full["hidden"][0,i],atol=3e-5,rtol=3e-5)
    broken=[dict(e) for e in stored]
    broken[1].pop("scalar_params")
    with pytest.raises(ValueError,match="REFINED_CAS_PAYLOAD"):
        axis_joint_rest_from_cas_events_v1(broken,cfg)

def test_old_policy_has_no_new_parameter_keys():
    cfg=replace(config(),coordinate_policy="CORE_TAIL_V1")
    old=AXISRigProgramModelV6(cfg)
    assert not any("refinement" in k or "fine_coordinate" in k for k in old.state_dict())
    refined=AXISRigProgramModelV6(config())
    assert set(old.state_dict())<set(refined.state_dict())
