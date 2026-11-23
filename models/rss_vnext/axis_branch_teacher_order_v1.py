from __future__ import annotations

"""Lossless branch-centric source AXIS teacher serialization.

Source rig identity is reindexed BEFORE teacher receipts/skin-code packing.
The same bijection MUST reindex native skin columns, native pose matrices,
FSQ per-joint code order, JOINT/FRAME pointers, CHAIN endpoints, control
targets, constraint outputs and joint-owned anchors. Mechanical-part ordinal
and control/chain pointers refer to DIFFERENT namespaces and do not change.

This is opt-in teacher preprocessing, not a new runtime rig, and cannot be
applied to already qualified teacher receipts without re-registration.
"""

from dataclasses import replace
from typing import Sequence

import torch
from torch import Tensor

from models.axis.rig_program_model_v6 import (
    AXISRigProgramConfigV6,
    AXISSequenceV6,
    RigProgramEventV6,
    RigTokenKindV6 as K,
    AXISRigProgramGrammarV6Product,
    RigGrammarStateV6,
    RigSectionV6,
)
from .branch_centric_joint_address_v1 import (
    BranchCausalJointAddressV1, branch_causal_joint_address_v1,
)


def _events_from_sequence(seq: AXISSequenceV6) -> tuple[RigProgramEventV6, ...]:
    if seq.kind_ids.ndim != 2 or seq.kind_ids.shape[0] != 1:
        raise ValueError("RSS_VNEXT_BCT_TEACHER_BATCH_ONE_REQUIRED")
    if not bool(seq.attention_mask.all()):
        raise ValueError("RSS_VNEXT_BCT_TEACHER_COMPLETE_REQUIRED")
    values = []
    for i in range(seq.kind_ids.shape[1]):
        values.append(RigProgramEventV6(
            kind=K(int(seq.kind_ids[0,i])),
            coord_indices=tuple(int(x) for x in seq.coord_indices[0,i]),
            pointer_a=int(seq.pointer_a[0,i]),
            pointer_b=int(seq.pointer_b[0,i]),
            pointer_c=int(seq.pointer_c[0,i]),
            aux_type_id=int(seq.aux_type_ids[0,i]),
            dof_mask=tuple(float(x) for x in seq.dof_masks[0,i]),
            frame_6d=tuple(float(x) for x in seq.frame_6d[0,i]),
            scalar_params=tuple(float(x) for x in seq.scalar_params[0,i]),
            skin_code_id=int(seq.skin_code_ids[0,i]),
            anchor_parent_kind=int(seq.anchor_parent_kind[0,i]),
        ))
    return tuple(values)


def branch_order_axis_teacher_v1(
    *,
    source_sequence: AXISSequenceV6,
    source_rest_xyz: Tensor,  # source AXIS JOINT event order
    config: AXISRigProgramConfigV6,
    tokens_per_joint: int,
    body_template_joint_mask: Tensor | None = None,
) -> tuple[AXISSequenceV6, BranchCausalJointAddressV1]:
    """New source sequence with all causal pointers and code order preserved.

    Caller must rebuild qualified source-native skin order and all SHA receipts
    from this exact new identity. NEVER change AXIS target sequence while
    leaving MIRA source skin, motions or registered admission hashes untouched.
    """
    source_sequence.validate(config)
    if tokens_per_joint < 1 or tokens_per_joint > 32:
        raise ValueError("RSS_VNEXT_BCT_SKIN_CODE_WIDTH_INVALID")
    events = _events_from_sequence(source_sequence)
    joint_rows = [e for e in events if e.kind == K.JOINT]
    frame_rows = [e for e in events if e.kind == K.FRAME]
    code_rows = [e for e in events if e.kind == K.SKIN_CODE]
    j = len(joint_rows)
    if (
        j < 1 or source_rest_xyz.shape != (j,3)
        or len(frame_rows) != j
        or len(code_rows) != j*tokens_per_joint
    ):
        raise ValueError("RSS_VNEXT_BCT_SOURCE_JOINT_FRAME_CODE_COVERAGE")
    frame_owners = [e.pointer_a for e in frame_rows]
    if sorted(frame_owners) != list(range(j)):
        raise ValueError("RSS_VNEXT_BCT_FRAME_OWNER_INVALID")
    source_parent = torch.tensor(
        [e.pointer_a for e in joint_rows],
        dtype=torch.long, device=source_rest_xyz.device,
    )
    mapping = branch_causal_joint_address_v1(
        source_parent=source_parent,source_rest_xyz=source_rest_xyz,
        body_template_joint_mask=body_template_joint_mask,
    )
    rev = mapping.source_to_new.detach().cpu().tolist()
    fwd = mapping.new_to_source.detach().cpu().tolist()
    frames_by_owner = {e.pointer_a:e for e in frame_rows}

    def map_joint(index: int) -> int:
        if index == -1:
            return -1
        if not 0 <= index < j:
            raise ValueError("RSS_VNEXT_BCT_JOINT_REFERENCE_OUT_OF_RANGE")
        return int(rev[index])

    ordered_joints=[
        replace(joint_rows[old],pointer_a=map_joint(joint_rows[old].pointer_a))
        for old in fwd
    ]
    ordered_frames=[
        replace(frames_by_owner[old],pointer_a=map_joint(old))
        for old in fwd
    ]
    ordered_codes=[
        code_rows[old*tokens_per_joint+k]
        for old in fwd for k in range(tokens_per_joint)
    ]

    new_events: list[RigProgramEventV6] = []
    emitted_joints=emitted_frames=emitted_codes=False
    for e in events:
        if e.kind == K.JOINT:
            if not emitted_joints:
                new_events.extend(ordered_joints)
                emitted_joints=True
            continue
        if e.kind == K.FRAME:
            if not emitted_frames:
                new_events.extend(ordered_frames)
                emitted_frames=True
            continue
        if e.kind == K.SKIN_CODE:
            if not emitted_codes:
                new_events.extend(ordered_codes)
                emitted_codes=True
            continue
        if e.kind in (K.CONTROL_TARGET, K.CONSTRAINT_OUTPUT):
            e = replace(e,pointer_a=map_joint(e.pointer_a))
        elif e.kind == K.CHAIN:
            e = replace(
                e,pointer_a=map_joint(e.pointer_a),
                pointer_b=map_joint(e.pointer_b),
            )
        elif e.kind == K.ANCHOR and e.anchor_parent_kind==0:
            e = replace(e,pointer_a=map_joint(e.pointer_a))
        # CONTROL pointers belong to controls, CONSTRAINT to chain ordinal,
        # CHAIN.pointer_c to mechanical part ordinal, not joint IDs.
        new_events.append(e)

    state=RigGrammarStateV6()
    for e in new_events:
        state=AXISRigProgramGrammarV6Product.advance(
            state,e.kind,tokens_per_joint=tokens_per_joint,
        )
    if state.section != RigSectionV6.DONE:
        raise ValueError("RSS_VNEXT_BCT_REORDERED_GRAMMAR_NOT_COMPLETE")
    result=AXISSequenceV6.from_events(
        new_events,device=source_sequence.kind_ids.device,
    )
    result.validate(config)
    return result,mapping


__all__=["branch_order_axis_teacher_v1"]
