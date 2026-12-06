"""Bind transport contract; no model/GPU execution claim."""
from dataclasses import replace
import torch
import pytest

from compiler.realsas_compiler_core.rig_program_ir_v1 import (
    RigProgramProposalIR,RigProgramJointProposalIR,RigProgramLocalFrameProposalIR,
    RigProgramControlProposalIR,RigProgramAttachmentAnchorProposalIR,seal_rig_program_proposal_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from compiler.rss_vnext.workers.rss_vnext_final_record_mechanics_v1 import _transport_bind_program


def fixture():
    j0="P:J:0000";j1="P:J:0001"
    identity=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
    p=seal_rig_program_proposal_v1(RigProgramProposalIR(
        joints=(RigProgramJointProposalIR(j0,(0.,0.,0.),None),
                RigProgramJointProposalIR(j1,(1.,0.,0.),j0,sequence_index=1)),
        local_frames=(RigProgramLocalFrameProposalIR(j0,identity,("RX",)),
                      RigProgramLocalFrameProposalIR(j1,identity,("RY",))),
        controls=(RigProgramControlProposalIR("P:C:0000","FK",(j1,),rest_P=(1.,1.,0.)),),
        chains=(),constraints=(),
        attachment_anchors=(RigProgramAttachmentAnchorProposalIR("P:A:0000",j1,local_P=(.2,.3,.4)),),
        mesh_lineage_hash="a"*64,feature_evidence_binding_hash="b"*64,model_provenance="test"))
    # Reference->bind rotates 90deg about Z and translates both joints.
    rot=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.]])
    t=dict(reference_joint_xyz=x,reference_basis=torch.eye(3).repeat(2,1,1),
           bind_joint_xyz=x@rot.T+torch.tensor([2.,3.,4.]),bind_joint_basis=rot.repeat(2,1,1))
    t.update(control_event_indices=torch.tensor([8]),control_parent_indices=torch.tensor([-1]),
        bind_control_xyz=torch.tensor([[1.,4.,4.]]),reference_control_xyz=torch.tensor([[1.,1.,0.]]),
        reference_control_rotation=rot.T[None])
    return p,t


def test_bind_frames_are_rows_and_joint_host_offset_is_transported():
    p,t=fixture()
    out=_transport_bind_program(p,t,tol=1e-6)
    assert out.joints[1].P==(2.,4.,4.)
    assert out.joints[1].parent_proposal_joint_id==p.joints[1].parent_proposal_joint_id
    assert out.local_frames[1].basis==((0.,1.,0.),(-1.,0.,0.),(0.,0.,1.))
    assert out.local_frames[1].dof_labels==p.local_frames[1].dof_labels
    assert out.controls[0].rest_P==(1.,4.,4.)
    a=out.attachment_anchors[0];source=p.attachment_anchors[0]
    assert a.parent_proposal_joint_id==source.parent_proposal_joint_id
    assert a.proposal_anchor_id==source.proposal_anchor_id
    assert a.local_P==(-.3,.2,.4)
    assert a.metadata["host_local_P"]==list(source.local_P)
    assert a.metadata["offset_coordinate_space"]=="BIND_REST_WORLD_OFFSET"
    assert out.metadata["reference_program_sha256"]==p.proposal_lineage_hash
    assert out.proposal_lineage_hash!=p.proposal_lineage_hash


def test_multitarget_control_uses_own_frame_not_joint_actions():
    p,t=fixture()
    c=replace(p.controls[0],target_proposal_joint_ids=tuple(j.proposal_joint_id for j in p.joints))
    p=seal_rig_program_proposal_v1(replace(p,controls=(c,)))
    t["bind_joint_basis"][1]=torch.eye(3)
    out=_transport_bind_program(p,t,tol=1e-6)
    assert out.controls[0].rest_P==(1.,4.,4.)
    assert out.controls[0].target_proposal_joint_ids==c.target_proposal_joint_ids


def test_control_host_anchor_preserves_local_offset_and_requires_relation():
    p,t=fixture()
    a=replace(p.attachment_anchors[0],parent_proposal_joint_id=None,parent_proposal_control_id=p.controls[0].proposal_control_id)
    p=seal_rig_program_proposal_v1(replace(p,attachment_anchors=(a,)))
    out=_transport_bind_program(p,t,tol=1e-6)
    assert out.attachment_anchors==(a,)
    from compiler.realsas_compiler_core.mechanics_attachment_socket_runtime_v1 import transport_reference_host_local_anchor_v1
    replay=transport_reference_host_local_anchor_v1(bind_origin=t["bind_control_xyz"][0],
        bind_basis=torch.eye(3),reference_origin=t["reference_control_xyz"][0],
        reference_basis=t["reference_control_rotation"][0],host_local_P=a.local_P)
    assert replay["position_replay_residual"]<1e-12
    assert not out.metadata["attachment_host_truth_qualified"]
    del t["bind_control_xyz"]
    with pytest.raises(QualificationError,match="CONTROL_RELATION_REQUIRED"):
        _transport_bind_program(p,t,tol=1e-6)


def test_control_relation_rejects_reference_and_parent_drift():
    p,t=fixture()
    t["reference_control_xyz"][0,0]+=1
    with pytest.raises(ValueError,match="CONTROL_REFERENCE_DRIFT"):
        _transport_bind_program(p,t,tol=1e-6)
    p,t=fixture();t["control_parent_indices"][0]=0
    with pytest.raises(QualificationError,match="CONTROL_PARENT_DRIFT"):
        _transport_bind_program(p,t,tol=1e-6)


def test_joint_host_bind_world_offset_matches_runtime_relative_rotation_and_scale():
    import numpy as np
    from compiler.realsas_compiler_core.mechanics_attachment_socket_runtime_v1 import transport_reference_host_local_anchor_v1
    p,t=fixture()
    # Both reference and bind bases are nonidentity, not mutual inverses.
    A=torch.tensor([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    t["reference_basis"][1]=A
    frames=tuple(replace(f,basis=tuple(tuple(float(v) for v in row) for row in A.T))
        if i==1 else f for i,f in enumerate(p.local_frames))
    p=seal_rig_program_proposal_v1(replace(p,local_frames=frames))
    q=_transport_bind_program(p,t,tol=1e-6)
    a=q.attachment_anchors[0]
    B=t["bind_joint_basis"][1].double().numpy();A=A.double().numpy()
    local=np.asarray(p.attachment_anchors[0].local_P)
    b=t["bind_joint_xyz"][1].double().numpy();r=t["reference_joint_xyz"][1].double().numpy()
    offset=np.asarray(a.local_P);R=A@B.T
    np.testing.assert_allclose(b+offset,b+B@local,atol=1e-12)
    np.testing.assert_allclose(r+R@offset,r+A@local,atol=1e-12)
    # Same scale-before-relative-rotation as deform_mesh_lbs_v1.
    scale=np.array([1.5,.8,1.2])
    np.testing.assert_allclose(r+R@(offset*scale),r+R@((b+B@local-b)*scale),atol=1e-12)
    assert not np.allclose(r+R@local,r+A@local)
    assert a.parent_proposal_joint_id==p.attachment_anchors[0].parent_proposal_joint_id
    assert not a.metadata["attachment_host_truth_qualified"]
