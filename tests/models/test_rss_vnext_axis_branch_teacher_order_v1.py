from __future__ import annotations

"""AXIS branch serialization must change every joint pointer and skin code
together; old raw source joint order must never be interpreted as new.
"""

import torch

from models.axis.rig_program_model_v6 import (
    AXISSequenceV6,AXISRigProgramConfigV6,
    RigProgramEventV6 as E,RigTokenKindV6 as K,
)
from models.rss_vnext.axis_branch_teacher_order_v1 import (
    branch_order_axis_teacher_v1,
)


def _teacher():
    events=[E(K.BOS)]
    parent=(-1,0,1,0,3,4)
    for i,p in enumerate(parent):
        events.append(E(K.JOINT,pointer_a=p,coord_indices=(i,1,1)))
    events.append(E(K.FRAMES_START))
    for i in range(6):
        events.append(E(
            K.FRAME,pointer_a=i,frame_6d=(1.,0.,0.,0.,1.,0.),
        ))
    events.extend([
        E(K.CONTROLS_START),
        E(K.CONTROL,aux_type_id=0,coord_indices=(1,1,1)),
        E(K.CONTROL_TARGET,pointer_a=2),
        E(K.CHAINS_START),
        E(K.CHAIN,pointer_a=1,pointer_b=2),
        E(K.CHAIN,pointer_a=3,pointer_b=5),
        E(K.CONSTRAINTS_START),
        E(K.CONSTRAINT,pointer_a=1,aux_type_id=0),
        E(K.CONSTRAINT_INPUT,pointer_a=0),
        E(K.CONSTRAINT_OUTPUT,pointer_a=5),
        E(K.ANCHORS_START),
        E(K.ANCHOR,pointer_a=4,anchor_parent_kind=0,coord_indices=(1,1,1)),
        E(K.SKIN_START),
    ])
    for i in range(6):
        for k in range(4):
            events.append(E(K.SKIN_CODE,skin_code_id=i*4+k))
    events.append(E(K.EOS))
    return AXISSequenceV6.from_events(events,device=torch.device("cpu"))


def test_branch_teacher_permutation_reindexes_all_joint_references():
    source=_teacher()
    config=AXISRigProgramConfigV6(
        scene_dim=8,max_sequence_length=120,
        max_pointer_entities=32,skin_vocab_size=64,
    )
    source.validate(config)
    xyz=torch.tensor([
        [0.,0.,0.],
        [5.,0.,0.],[6.,0.,0.],
        [0.,1.,0.],[0.,2.,0.],[0.,3.,0.],
    ])
    new,mapping=branch_order_axis_teacher_v1(
        source_sequence=source,source_rest_xyz=xyz,
        config=config,tokens_per_joint=4,
    )
    new.validate(config)
    assert mapping.new_to_source.tolist()==[0,3,4,5,1,2]
    expected_parent=[-1,0,1,2,0,4]
    assert mapping.causal_parent.tolist()==expected_parent
    joints=new.pointer_a[0][new.kind_ids[0]==int(K.JOINT)].tolist()
    assert joints==expected_parent
    assert new.pointer_a[0][new.kind_ids[0]==int(K.FRAME)].tolist()==list(range(6))
    code=new.skin_code_ids[0][new.kind_ids[0]==int(K.SKIN_CODE)].tolist()
    assert code==[
        old*4+k for old in [0,3,4,5,1,2] for k in range(4)
    ]
    assert new.pointer_a[0][new.kind_ids[0]==int(K.CONTROL_TARGET)].tolist()==[5]
    assert new.pointer_a[0][new.kind_ids[0]==int(K.CONSTRAINT_OUTPUT)].tolist()==[3]
    assert new.pointer_a[0][new.kind_ids[0]==int(K.ANCHOR)].tolist()==[2]
    assert new.pointer_a[0][new.kind_ids[0]==int(K.CHAIN)].tolist()==[4,1]
    assert new.pointer_b[0][new.kind_ids[0]==int(K.CHAIN)].tolist()==[5,3]
    assert new.pointer_a[0][new.kind_ids[0]==int(K.CONSTRAINT)].tolist()==[1]
    assert torch.equal(
        new.kind_ids[0].bincount(minlength=19),
        source.kind_ids[0].bincount(minlength=19),
    )
