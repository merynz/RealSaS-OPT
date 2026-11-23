from __future__ import annotations

"""Source-only BranchTokens-inspired branch-contiguous causal joint address.

This is an identity-preserving TRAINING serialization for source-qualified rig
teachers, not an inferred skeleton repair, an extra inference skeleton, or a
claim to reproduce the full BranchTokens paper's learned tokenizer / TTA.
Every joint, native skin column, joint transform and AXIS causal pointer must
share the SAME explicit bijection. DAT sibling order uses Euclidean rest
distance, and a single uninterrupted chain stays adjacent in token order.
"""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class BranchCausalJointAddressV1:
    """new_to_source[new_joint]=source_joint and exact reversible inverse."""

    new_to_source: Tensor
    source_to_new: Tensor
    source_parent: Tensor
    causal_parent: Tensor
    causal_branch_id: Tensor
    branch_count: int

    def validate(self) -> None:
        n = self.new_to_source.numel()
        a, b, p, q, c = (
            self.new_to_source, self.source_to_new,
            self.source_parent, self.causal_parent, self.causal_branch_id,
        )
        if (
            n < 1 or any(x.shape != (n,) or x.dtype != torch.long
                         for x in (a, b, p, q, c))
            or any(x.device != a.device for x in (b, p, q, c))
            or not torch.equal(torch.sort(a).values, torch.arange(n, device=a.device))
            or not torch.equal(torch.sort(b).values, torch.arange(n, device=a.device))
            or not torch.equal(b[a], torch.arange(n, device=a.device))
            or bool(((p < -1) | (p >= n)).any())
            or bool(((q < -1) | (q >= n)).any())
            or (q != torch.where(p[a] == -1, -1, b[p[a].clamp_min(0)])).any()
            or int((p == -1).sum()) != 1
            or int((q == -1).sum()) != 1
            or int(q[0]) != -1
            or bool((q[1:] >= torch.arange(1, n, device=a.device)).any())
            or bool((c < 0).any())
            or int(c.max()) + 1 != self.branch_count
        ):
            raise ValueError("RSS_VNEXT_BCT_JOINT_ADDRESS_INVALID")


def branch_causal_joint_address_v1(
    *, source_parent: Tensor,
    source_rest_xyz: Tensor,
    body_template_joint_mask: Tensor | None = None,
) -> BranchCausalJointAddressV1:
    """One-root acyclic source rig → deterministic branch-contiguous order.

    BODY template membership, when available, must come from independently
    approved source identity. It affects only sibling order, NEVER parenting
    or the number of generated joints. With no template mask the canonical
    order uses parent-to-child Euclidean distance (DAT).
    """
    n = source_parent.numel()
    if (
        n < 1 or source_parent.shape != (n,)
        or source_parent.dtype != torch.long
        or source_rest_xyz.shape != (n, 3)
        or not torch.is_floating_point(source_rest_xyz)
        or source_parent.device != source_rest_xyz.device
        or not bool(torch.isfinite(source_rest_xyz).all())
        or bool(((source_parent < -1) | (source_parent >= n)).any())
        or int((source_parent == -1).sum()) != 1
        or (body_template_joint_mask is not None and (
            body_template_joint_mask.shape != (n,)
            or body_template_joint_mask.dtype != torch.bool
            or body_template_joint_mask.device != source_parent.device
        ))
    ):
        raise ValueError("RSS_VNEXT_BCT_SOURCE_TREE_DOMAIN")
    parents = source_parent.detach().cpu().tolist()
    rest = source_rest_xyz.detach().cpu()
    roots = [i for i, p in enumerate(parents) if p == -1]
    children: list[list[int]] = [[] for _ in range(n)]
    for j, p in enumerate(parents):
        if p >= 0:
            if p == j:
                raise ValueError("RSS_VNEXT_BCT_SOURCE_CYCLE")
            children[p].append(j)

    template = (
        body_template_joint_mask.detach().cpu().tolist()
        if body_template_joint_mask is not None
        else [False] * n
    )

    def sibling_key(j: int, parent: int) -> tuple[float, float, int]:
        dist = float(((rest[j] - rest[parent]) ** 2).sum())
        return (0. if template[j] else 1., dist, j)

    for i, kids in enumerate(children):
        kids.sort(key=lambda j: sibling_key(j, i))

    order: list[int] = []
    branch_ids: list[int] = []
    visiting: set[int] = set()
    visited: set[int] = set()
    branch_count = 0

    def walk(root: int, group: int) -> None:
        nonlocal branch_count
        if root in visiting or root in visited:
            raise ValueError("RSS_VNEXT_BCT_SOURCE_CYCLE")
        visiting.add(root)
        order.append(root)
        branch_ids.append(group)
        visited.add(root)
        current = root
        # Process uninterrupted degree-one paths contiguously; then branch.
        while len(children[current]) == 1:
            only = children[current][0]
            if only in visited or only in visiting:
                raise ValueError("RSS_VNEXT_BCT_SOURCE_CYCLE")
            visiting.add(only)
            order.append(only)
            branch_ids.append(group)
            visited.add(only)
            current = only
        if len(children[current]) > 1:
            for child in children[current]:
                branch_count += 1
                walk(child, branch_count)
        visiting.difference_update(order)

    walk(roots[0], 0)
    if len(order) != n:
        raise ValueError("RSS_VNEXT_BCT_DISCONNECTED_SOURCE_RIG")
    device = source_parent.device
    forward = torch.tensor(order, dtype=torch.long, device=device)
    reverse = torch.empty_like(forward)
    reverse[forward] = torch.arange(n, device=device)
    q = source_parent[forward]
    q = torch.where(q < 0, -1, reverse[q.clamp_min(0)])
    result = BranchCausalJointAddressV1(
        new_to_source=forward, source_to_new=reverse,
        source_parent=source_parent.clone(), causal_parent=q,
        causal_branch_id=torch.tensor(
            branch_ids, dtype=torch.long, device=device,
        ), branch_count=branch_count+1,
    )
    result.validate()
    return result


def reorder_native_joint_columns_v1(
    *, values: Tensor, mapping: BranchCausalJointAddressV1,
    joint_axis: int,
) -> Tensor:
    """Identity-preserving reindex for skin [V,J], pose [P,J,4,4] etc."""
    mapping.validate()
    if (
        values.ndim < 1 or type(joint_axis) is not int
        or not -values.ndim <= joint_axis < values.ndim
        or values.shape[joint_axis] != len(mapping.new_to_source)
        or values.device != mapping.new_to_source.device
    ):
        raise ValueError("RSS_VNEXT_BCT_JOINT_TENSOR_DOMAIN")
    return values.index_select(joint_axis, mapping.new_to_source)


def restore_native_joint_columns_v1(
    *, values: Tensor, mapping: BranchCausalJointAddressV1,
    joint_axis: int,
) -> Tensor:
    mapping.validate()
    if (
        values.ndim < 1 or type(joint_axis) is not int
        or not -values.ndim <= joint_axis < values.ndim
        or values.shape[joint_axis] != len(mapping.source_to_new)
        or values.device != mapping.source_to_new.device
    ):
        raise ValueError("RSS_VNEXT_BCT_JOINT_TENSOR_DOMAIN")
    return values.index_select(joint_axis, mapping.source_to_new)


__all__ = [
    "BranchCausalJointAddressV1",
    "branch_causal_joint_address_v1",
    "reorder_native_joint_columns_v1",
    "restore_native_joint_columns_v1",
]
