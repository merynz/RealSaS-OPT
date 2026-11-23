from __future__ import annotations

"""Opt-in dense joint learning signal: same source targets, different weighting."""
import pytest
import torch

from models.axis.rig_program_model_v6 import (
    AXISRigProgramConfigV6, AXISRigProgramModelV6, AXISSequenceV6,
    RigProgramEventV6 as E, RigTokenKindV6 as K,
    qualified_axis_rig_skin_sequence_loss_v6,
)


def _teacher(joints=9):
    torch.manual_seed(20261123)
    torch.set_num_threads(1)
    model=AXISRigProgramModelV6(AXISRigProgramConfigV6(
        scene_dim=32,hidden_dim=32,layers=1,heads=4,
        max_sequence_length=128,max_pointer_entities=32,
        skin_vocab_size=16,coord_bins=16,
    ))
    rows=[E(K.BOS)]
    rows.extend(
        E(K.JOINT,pointer_a=-1 if i == 0 else i-1,coord_indices=(1,2,3))
        for i in range(joints)
    )
    rows.append(E(K.FRAMES_START))
    rows.extend(
        E(K.FRAME,pointer_a=i,frame_6d=(1.,0.,0.,0.,1.,0.))
        for i in range(joints)
    )
    rows.extend([
        E(K.CONTROLS_START), E(K.CHAINS_START),
        E(K.CONSTRAINTS_START), E(K.ANCHORS_START), E(K.SKIN_START),
    ])
    rows.extend(E(K.SKIN_CODE,skin_code_id=i%16) for i in range(joints))
    rows.append(E(K.EOS))
    seq=AXISSequenceV6.from_events(rows,device=torch.device("cpu"))
    return model, seq


def _loss(model, seq, boost):
    return qualified_axis_rig_skin_sequence_loss_v6(
        model, torch.zeros(1,5,32),seq,
        tokens_per_joint=1, executable_constraint_operators=("IK",),
        control_intervention_qualified=False,
        dense_joint_structure_boost=boost,dense_joint_threshold=8,
    )


def test_dense_teacher_boost_is_opt_in_and_backpropagates_to_parent_head():
    model,teacher=_teacher()
    base,base_parts=_loss(model,teacher,0.)
    dense,dense_parts=_loss(model,teacher,.75)
    assert set(dense_parts)-set(base_parts)=={
        "dense_joint_continuation","dense_joint_parent",
    }
    assert dense > base
    assert torch.isfinite(dense)
    dense.backward()
    assert model.pointer_a_head.weight.grad is not None
    assert int(torch.count_nonzero(model.pointer_a_head.weight.grad))>0
    assert model.kind_head.weight.grad is not None
    assert int(torch.count_nonzero(model.kind_head.weight.grad))>0


def test_dense_policy_enables_only_at_source_joint_threshold():
    model,teacher=_teacher(joints=6)
    _,parts=_loss(model,teacher,1.)
    assert "dense_joint_continuation" not in parts
    assert "dense_joint_parent" not in parts
    with pytest.raises(ValueError,match="DENSE_TEACHER_BOOST_POLICY_INVALID"):
        _loss(model,teacher,-1.)
