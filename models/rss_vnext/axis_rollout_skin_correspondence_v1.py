from __future__ import annotations

"""Conservative loss-only correspondence for an independently emitted AXIS rig.

A complete parent-preserving joint bijection is required for column-wise
skin supervision. No source joint is fed into the free-running generator.
A failed correspondence is not evidence that a source joint is absent.
"""
from dataclasses import dataclass
import math
import torch
from torch import Tensor
from models.axis.rig_program_model_v6 import AXISSequenceV6, RigTokenKindV6
from .humanoid_tailorrig_geodesic_skin_v1 import axis_joint_rest_from_sequence_v1


@dataclass(frozen=True)
class RolloutJointCourtV1:
    source_to_student: tuple[int, ...] | None
    source_joint_count: int
    student_joint_count: int
    matched_joint_count: int


@torch.no_grad()
def match_rollout_joint_graph_v1(
    source_xyz: Tensor, source_parents: tuple[int, ...], source_roles: Tensor,
    student_xyz: Tensor, student_parents: tuple[int, ...], student_roles: Tensor,
    *, max_distance: float = .04, margin: float = .01,
) -> RolloutJointCourtV1:
    """Parent/role-restricted mutual nearest with ambiguity rejection.

    Distances use normalized canonical coordinates; provisional thresholds.
    This does not establish exact semantic or attachment identity.
    """
    n, m = len(source_parents), len(student_parents)
    if (not math.isfinite(max_distance) or not math.isfinite(margin)
        or max_distance <= 0 or margin <= 0
        or source_xyz.shape != (n, 3) or student_xyz.shape != (m, 3)
        or source_roles.shape != (n,) or student_roles.shape != (m,)
        or not bool(torch.isfinite(source_xyz).all())
        or not bool(torch.isfinite(student_xyz).all())
        or any(p < -1 or p >= i for i,p in enumerate(source_parents))
        or any(p < -1 or p >= i for i,p in enumerate(student_parents))):
        raise ValueError("RSS_VNEXT_ROLLOUT_JOINT_COURT_INPUT")
    # One bounded CPU distance table; no gradient through association.
    d = torch.cdist(source_xyz.detach().float().cpu(), student_xyz.detach().float().cpu())
    sr, tr = source_roles.tolist(), student_roles.tolist()
    sc, tc = {}, {}
    for i,p in enumerate(source_parents):
        sc.setdefault(p, []).append(i)
    for k,p in enumerate(student_parents):
        tc.setdefault(p, []).append(k)
    mapping = {}
    queue = [(-1,-1)]
    while queue:
        p,q = queue.pop()
        for i in sc.get(p, []):
            candidates = sorted((float(d[i,k]),k) for k in tc.get(q, []) if sr[i]==tr[k])
            if not candidates or candidates[0][0] > max_distance:
                continue
            dist,k = candidates[0]
            if len(candidates)>1 and candidates[1][0]-dist < margin:
                continue
            reverse = sorted((float(d[j,k]),j) for j in sc.get(p, []) if sr[j]==tr[k])
            if reverse[0][1]!=i or (len(reverse)>1 and reverse[1][0]-dist < margin):
                continue
            mapping[i]=k
            queue.append((i,k))
    full = (n>0 and n==m==len(mapping) and len(set(mapping.values()))==m)
    return RolloutJointCourtV1(
        tuple(mapping[i] for i in range(n)) if full else None,n,m,len(mapping))


def match_rollout_sequences_v1(source, student, config):
    def roles(seq):
        mask = seq.attention_mask[0].bool() & (seq.kind_ids[0]==int(RigTokenKindV6.JOINT))
        return seq.pointer_b[0,mask]
    x,p = axis_joint_rest_from_sequence_v1(source,config)
    y,q = axis_joint_rest_from_sequence_v1(student,config)
    return match_rollout_joint_graph_v1(x,p,roles(source),y,q,roles(student))


@torch.no_grad()
def generate_training_rollout_v1(model, memory, body_alignment, operators):
    """Use deployed grammar and predicted memory; restore exact module modes."""
    axis=model.axis
    modes=[(m,m.training) for m in axis.modules()]
    locked=model.cfg.axis_body_role_policy=="LOCKED_PREFIX_V1"
    dynamic=model.cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
    try:
        events=axis.generate_events(
            memory.detach(),tokens_per_joint=model.cfg.skin_tokens_per_joint,
            max_steps=model.cfg.control_max_seq,
            allowed_constraint_operators=operators,
            emit_mechanical_parts=(model.cfg.axis_mechanical_part_policy
                                   =="EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1"),
            aligned_body_joint_xyz=(body_alignment.aligned_joint_xyz
                                    if locked and body_alignment is not None else None),
            body_template_parents=(body_alignment.parents
                                   if locked and body_alignment is not None else None),
            body_role_count=(len(body_alignment.parents)
                             if dynamic and body_alignment is not None else 0),
            dynamic_body_role_parents=(body_alignment.parents
                                       if dynamic and body_alignment is not None else None),
            allow_additional_joints=True,
        )
    except RuntimeError as exc:
        if str(exc)!="AXIS_V6_GENERATION_RESOURCE_LIMIT_EXHAUSTED":
            raise
        return None
    finally:
        for module,training in modes:
            module.training=training
    return AXISSequenceV6.from_events(events,device=memory.device)


def rollout_skin_column_view_v1(values: Tensor, court: RolloutJointCourtV1) -> Tensor:
    if court.source_to_student is None or values.shape[-1]!=court.student_joint_count:
        raise ValueError("RSS_VNEXT_ROLLOUT_SKIN_UNQUALIFIED_JOINT_ADDRESS")
    order=torch.tensor(court.source_to_student,device=values.device,dtype=torch.long)
    return values.index_select(-1,order)
