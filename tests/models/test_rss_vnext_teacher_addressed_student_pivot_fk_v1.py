from __future__ import annotations

import pytest
import torch

from models.axis.rig_program_model_v6 import (
    AXISSequenceV6, AXISRigProgramConfigV6, RigProgramEventV6, RigTokenKindV6 as K,
)
from models.rss_vnext.teacher_addressed_student_pivot_fk_v1 import (
    student_axis_pivots_v1, teacher_addressed_student_pivot_fk_v1,
)


def _fixture(bad=True):
    cfg=AXISRigProgramConfigV6(scene_dim=8,coord_bins=5)
    seq=AXISSequenceV6.from_events([
        RigProgramEventV6(K.BOS),
        RigProgramEventV6(K.JOINT,coord_indices=(2,2,2),pointer_a=-1),
        RigProgramEventV6(K.JOINT,coord_indices=(3,2,2),pointer_a=0),
    ],device=torch.device("cpu"))
    logits=torch.zeros(1,3,3,5)
    logits[0,0,:,2]=2.
    logits[0,1,:,2]=2.
    if not bad:
        logits[0,1,0,3]=4.
    logits.requires_grad_()
    m=torch.eye(4).expand(1,2,2,4,4).clone()
    r=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    pivot=torch.tensor([.5,0.,0.])
    m[0,1,1,:3,:3]=r
    m[0,1,1,:3,3]=pivot-r@pivot
    x=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]],requires_grad=True)
    w=torch.tensor([[[1.,0.],[0.,1.],[0.,1.]]],requires_grad=True)
    mask=torch.ones(1,2,3,dtype=torch.bool)
    return dict(coord_logits=logits,sequence=seq,config=cfg,rest=x,
                faces=torch.tensor([[0,1,2]]),native_skin=w,matrices=m,mask=mask)


def test_hard_causal_pivots_and_isolated_gradient():
    args=_fixture()
    result=teacher_addressed_student_pivot_fk_v1(**args)
    assert result.qualified_pose_count==2
    assert result.loss>0
    result.loss.backward()
    g=args["coord_logits"].grad
    assert g[0,1,0].abs().sum()>0
    assert g[0,2].abs().sum()==0
    assert args["rest"].grad is None
    assert args["native_skin"].grad is None
    assert teacher_addressed_student_pivot_fk_v1(**_fixture(False)).loss<1.e-10


def test_nonrigid_or_translated_child_pose_abstains():
    args=_fixture()
    args["matrices"][0,0,1,0,3]=3.
    args["matrices"][0,1,1,0,0]=2.
    result=teacher_addressed_student_pivot_fk_v1(**args)
    assert result.loss is None and result.qualified_pose_count==0


def test_root_motion_is_preserved_without_child_translation_compensation():
    args=_fixture(False)
    args["matrices"][0,1,:,:3,3]+=torch.tensor([.1,.2,.3])
    result=teacher_addressed_student_pivot_fk_v1(**args)
    assert result.qualified_pose_count==2
    assert result.loss<1.e-10


def test_actual_axis_coordinate_head_receives_pivot_consequence():
    from models.axis.rig_program_model_v6 import AXISRigProgramModelV6
    args=_fixture()
    cfg=AXISRigProgramConfigV6(scene_dim=8,hidden_dim=16,layers=1,heads=2,
                              coord_bins=5,max_pointer_entities=8,max_sequence_length=16)
    model=AXISRigProgramModelV6(cfg)
    # Deliberately start the real coordinate head at the wrong child pivot.
    with torch.no_grad():
        model.coord_head.weight.zero_()
        model.coord_head.bias.zero_()
        model.coord_head.bias.view(3,5)[:,2]=2.
    memory=torch.randn(1,4,8)
    args["config"]=cfg
    args["coord_logits"]=model(memory,args["sequence"])["coord_logits"]
    result=teacher_addressed_student_pivot_fk_v1(**args)
    assert result.loss>0
    result.loss.backward()
    assert model.coord_head.weight.grad.abs().sum()>0
    assert model.coord_head.bias.grad.abs().sum()>0
