"""Separate parent-frame learning and execution ABI; no source admission."""
import copy
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,AXISRigProgramModelV6,AXISSequenceV6,RigProgramEventV6,RigTokenKindV6 as K
from models.rss_vnext.busted_humanoid_taxonomy_v2 import ROLE_NAMES_V2
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_parent_control_v1 import native_parent_frame_trial_v1,native_parent_rotation_control_v1
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from tools.truth_foundry.native_axis_parent_control_binding_v1 import verify_native_parent_control_target_v1,native_parent_control_candidate_loss_v1


def _target(empty=False):
    parents=(-1,0,1);j=len(parents)
    record=SimpleNamespace(parents=parents,candidate_sha256="a"*64,reference_state_id="default",state_ids=("default","t1"))
    role_binding=dict(binding_sha256="b"*64,role_ids=np.array([-1,ROLE_NAMES_V2.index("elbow_l"),-1],np.int64))
    names=("elbow_l","elbow_r","knee_l","knee_r")
    prev=[dict(role=k,status="WITHHELD_ROLE_LANDMARK") for k in names]
    rows=[dict(role=k,status="RETAIN_PARTIAL_OR_WITHHELD") for k in names]
    z=dict(parent_control_frame_6d=np.zeros((j,6)),
        reference_chart_geometric_frame_6d=np.zeros((j,6)),
        reference_parent_linear=np.zeros((j,3,3)),
        reference_chart_axis_direction=np.zeros((j,3)),control_candidate_mask=np.zeros(j,bool))
    if not empty:
        prev[0].update(action=1,status="CORROBORATED_HINGE_FRAME_CANDIDATE")
        rows[0].update(action=1,status="PARENT_CONTROL_CANDIDATE",
            prior_frame_candidate=True,affine_only_recovery=False,fk_max_abs=0.,
            lbs_max_l2=0.,unaffected_max_abs=0.)
        z["control_candidate_mask"][1]=True
        z["parent_control_frame_6d"][1]=[0,0,1,0,1,0]
        z["reference_chart_geometric_frame_6d"][1]=[0,0,1,0,1,0]
        z["reference_parent_linear"][1]=np.diag([2.,1.,.7])
        z["reference_chart_axis_direction"][1]=[0,0,1]
    n=int(not empty)
    shared=dict(binder_sha256=record.candidate_sha256,reference_state_id="default",
        action_count=j,state_count=2,axis_frame_teacher_qualified=False,
        legal_dof_qualified=False,teacher_admission=False,training_admission=False)
    frame=dict(**shared,schema="BUSTED.NativeAxisFrameMotionCandidate.v1",
        structural_binding_sha256="c"*64,axis_role_binding_sha256=role_binding["binding_sha256"],
        anatomical_hinge_frame_candidate_count=n,hinge_rows=prev)
    identity=dict(**shared,schema="BUSTED.NativeAxisParentControlCandidate.v1",
        frame_motion_sha256=digest_json(frame),parent_control_convention="LEFT_DELTA_PARENT_LOCAL_R_PRESERVE_T_S_V1",
        reference_chart_frame_is_control_basis=False,physical_limits_qualified=False,
        rows=rows,control_candidate_count=n,prior_frame_count=n,affine_recovered_count=0,
        array_sha256={k:array_digest_v1(v) for k,v in z.items()})
    return dict(record=record,structural_sha256="c"*64,role_binding=role_binding,
        frame_identity=frame,expected_frame_motion_sha256=digest_json(frame),identity=identity,
        arrays=z,expected_binding_sha256=digest_json(identity))


def test_target_pins_and_empty_mask():
    kw=_target()
    v=verify_native_parent_control_target_v1(**kw)
    assert v["known"].tolist()==[False,True,False]
    bad=copy.deepcopy(kw);bad["arrays"]["parent_control_frame_6d"][1,0]=.5
    with pytest.raises(ValueError,match="ARRAY_PIN"):
        verify_native_parent_control_target_v1(**bad)
    bad=copy.deepcopy(kw);bad["role_binding"]["role_ids"][1]=-1
    with pytest.raises(ValueError,match="ACTION_ADDRESS"):
        verify_native_parent_control_target_v1(**bad)
    empty=verify_native_parent_control_target_v1(**_target(empty=True))
    assert empty["candidate_count"]==0
    assert native_parent_control_candidate_loss_v1(torch.randn(3,6),empty) is None


def test_actual_causal_axis_readout_masked_gradient_and_runtime_consumer():
    torch.manual_seed(17)
    config=AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
        max_sequence_length=32,max_pointer_entities=8,material_joint_readout=True,
        native_local_trs_readout=True,surface_bank_tokens=1,articulation_input_dim=16)
    net=AXISRigProgramModelV6(config)
    parents=(-1,0,1)
    seq=AXISSequenceV6.from_events([RigProgramEventV6(K.BOS),
        *[RigProgramEventV6(K.JOINT,pointer_a=p) for p in parents]],
        device=torch.device("cpu"))
    memory=torch.randn(1,4,16,requires_grad=True)
    control=net(memory,seq,material_joint_order=(0,1,2))
    prediction=net.read_native_parent_control_sequence_v1(seq,control,parents)
    verified=verify_native_parent_control_target_v1(**_target())
    loss=native_parent_control_candidate_loss_v1(prediction,verified)
    g=torch.autograd.grad(loss,prediction,retain_graph=True)[0]
    assert torch.count_nonzero(g[[0,2]])==0 and g[1].abs().sum()>0
    loss.backward()
    assert net.native_parent_control_head.weight.grad.abs().sum()>0
    assert memory.grad.abs().sum()>0
    assert net.frame_6d_head.weight.grad is None and net.dof_head.weight.grad is None
    t=torch.tensor([[0.,0.,0.],[0.,1.,0.],[1.,0.,0.]])
    r=torch.tensor([[1.,0.,0.,0.,1.,0.]]*3)
    s=torch.tensor([[2.,1.,.7],[1.,1.,1.],[1.,1.,1.]]).log()
    m=torch.as_tensor(verified["known"])
    p=prediction.detach().requires_grad_(True)
    a=torch.tensor(.2)
    out=native_parent_frame_trial_v1(parents,t,r,s,parent_control_frame_6d=p,
        reviewed_candidate_mask=m,action=1,radians=a)
    direct=native_parent_rotation_control_v1(parents,t,r,s,action=1,
        axis_parent=torch.nn.functional.normalize(p[1,:3],dim=0),radians=a)
    torch.testing.assert_close(out["worlds"],direct["worlds"])
    out["worlds"][2,:3,3].square().sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad[1].abs().sum()>0
    assert torch.count_nonzero(p.grad[[0,2]])==0
    with pytest.raises(ValueError,match="REVIEW_HOLD"):
        native_parent_frame_trial_v1(parents,t,r,s,parent_control_frame_6d=p,
            reviewed_candidate_mask=m,action=2,radians=a)
