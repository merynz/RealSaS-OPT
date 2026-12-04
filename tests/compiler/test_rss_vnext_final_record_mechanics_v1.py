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
    return p,t


def test_bind_frames_are_rows_and_host_local_anchor_is_unchanged():
    p,t=fixture()
    out=_transport_bind_program(p,t,tol=1e-6)
    assert out.joints[1].P==(2.,4.,4.)
    assert out.joints[1].parent_proposal_joint_id==p.joints[1].parent_proposal_joint_id
    assert out.local_frames[1].basis==((0.,1.,0.),(-1.,0.,0.),(0.,0.,1.))
    assert out.local_frames[1].dof_labels==p.local_frames[1].dof_labels
    assert out.controls[0].rest_P==(1.,4.,4.)
    assert out.attachment_anchors==p.attachment_anchors
    assert out.metadata["reference_program_sha256"]==p.proposal_lineage_hash
    assert out.proposal_lineage_hash!=p.proposal_lineage_hash


def test_ambiguous_control_is_not_silently_rebound():
    p,t=fixture()
    c=replace(p.controls[0],target_proposal_joint_ids=tuple(j.proposal_joint_id for j in p.joints))
    p=seal_rig_program_proposal_v1(replace(p,controls=(c,)))
    t["bind_joint_basis"][1]=torch.eye(3)
    with pytest.raises(QualificationError,match="CONTROL_BIND_ACTION_AMBIGUOUS"):
        _transport_bind_program(p,t,tol=1e-6)


def test_control_host_anchor_requires_qualified_frame():
    p,t=fixture()
    a=replace(p.attachment_anchors[0],parent_proposal_joint_id=None,parent_proposal_control_id=p.controls[0].proposal_control_id)
    p=seal_rig_program_proposal_v1(replace(p,attachment_anchors=(a,)))
    with pytest.raises(QualificationError,match="CONTROL_HOST_ANCHOR_BIND_FRAME_UNKNOWN"):
        _transport_bind_program(p,t,tol=1e-6)
