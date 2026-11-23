from __future__ import annotations

"""Source-native, branch-contiguous AXIS teacher ordering and dense-rig audit.

A kinematic tree is not a flat list of equally likely tokens. In particular,
tail/wing/garment branches in real native rigs may contain hundreds of joints.
This deterministic source-only builder changes neither topology nor motion
and has no authority to create, delete or infer joints.

Inspired by branch-centric token ordering, but deliberately NOT the same
serialized grammar as BranchTokens: AXIS V6 already has JOINT parent pointers
and exact FRAME/SKIN_CODE columns. Those fields MUST be reindexed under the
same causal permutation, never silently permuted in isolation.

All returned fields are teacher production metadata, not student conditioning.
"""

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor


@dataclass(frozen=True)
class AXISBranchCentricJointOrderV1:
    # new-to-source joint index, inverse source-to-new index
    order: tuple[int, ...]
    inverse: tuple[int, ...]
    remapped_parents: tuple[int, ...]
    # Maximal unbranched causal paths in NEW joint order. First node is
    # the initial child; parent of this node may sit in a separate branch.
    branch_paths: tuple[tuple[int, ...], ...]
    original_root_joint: int
    max_depth: int
    authority: str = "SOURCE_NATIVE_RIG_ORDERING_NOT_INFERENCE_PROOF"


def branch_contiguous_joint_order_v1(
    parents: Sequence[int], joint_xyz: Tensor,
) -> AXISBranchCentricJointOrderV1:
    """Reindex source joint graph without changing its parent relation.

    Joint branches are emitted contiguously. Sibling branches use a
    distance-aware ordering with original-index tie break; no category name
    (WING, SKIRT, BODY) enters the ordering.
    """
    if (
        not isinstance(parents, (tuple, list))
        or not len(parents)
        or joint_xyz.shape != (len(parents), 3)
        or not torch.is_floating_point(joint_xyz)
        or not bool(torch.isfinite(joint_xyz).all())
    ):
        raise ValueError("RSS_VNEXT_DENSE_BRANCH_SOURCE_DOMAIN")
    n = len(parents)
    if n > 4096 or any(type(x) is not int or x < -1 or x >= n for x in parents):
        raise ValueError("RSS_VNEXT_DENSE_BRANCH_JOINT_DOMAIN")
    roots = [i for i, parent in enumerate(parents) if parent == -1]
    if len(roots) != 1:
        raise ValueError("RSS_VNEXT_DENSE_BRANCH_SINGLE_SOURCE_ROOT_REQUIRED")
    root = roots[0]
    children: list[list[int]] = [[] for _ in range(n)]
    for i, p in enumerate(parents):
        if p == i:
            raise ValueError("RSS_VNEXT_DENSE_BRANCH_SELF_PARENT")
        if p >= 0:
            children[p].append(i)
    xyz = joint_xyz.detach().cpu()
    for i, row in enumerate(children):
        row.sort(key=lambda c: (
            float((xyz[c] - xyz[i]).square().sum()),
            c,
        ))

    # Visit once; refuse unreachable/cyclic graphs instead of repairing them.
    order: list[int] = [root]
    paths: list[tuple[int, ...]] = []
    seen = {root}
    depth = [0] * n

    # BCT: breadth-first traversal over the REDUCED junction/leaf tree.
    # Each reduced edge is expanded as one consecutive unbranched joint path.
    # This differs from a naive DFS, which can over-prioritize an entire wing
    # subgraph before introducing other sibling auxiliary branches.
    from collections import deque
    frontier = deque([root])
    while frontier:
        parent = frontier.popleft()
        for c in children[parent]:
            if c in seen:
                raise ValueError("RSS_VNEXT_DENSE_BRANCH_CYCLE")
            path = []
            node = c
            while True:
                if node in seen:
                    raise ValueError("RSS_VNEXT_DENSE_BRANCH_CYCLE")
                seen.add(node)
                order.append(node)
                path.append(node)
                depth[node] = depth[parents[node]] + 1
                if len(children[node]) != 1:
                    break
                node = children[node][0]
            paths.append(tuple(path))
            frontier.append(path[-1])
    if len(order) != n:
        raise ValueError("RSS_VNEXT_DENSE_BRANCH_DISCONNECTED_OR_CYCLE")
    inverse = [0] * n
    for new, old in enumerate(order):
        inverse[old] = new
    remapped = tuple(
        -1 if parents[old] == -1 else inverse[parents[old]]
        for old in order
    )
    if any(p >= j for j, p in enumerate(remapped)):
        raise RuntimeError("RSS_VNEXT_DENSE_BRANCH_NONCAUSAL_ORDER")
    branch_paths = tuple(tuple(inverse[j] for j in p) for p in paths)
    return AXISBranchCentricJointOrderV1(
        order=tuple(order), inverse=tuple(inverse),
        remapped_parents=remapped, branch_paths=branch_paths,
        original_root_joint=root, max_depth=max(depth),
    )


def reorder_native_joint_columns_v1(
    *, order: AXISBranchCentricJointOrderV1,
    source_skin: Tensor,
    source_joint_matrices: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Reindex skin/J matrices together; preserve LBS and exact joint IDs.

    source_skin [...,J], matrices [...,J,4,4]. The native vertex index and
    mesh topology do NOT change. This operation is source-only training prep.
    """
    n = len(order.order)
    if (
        source_skin.ndim < 2 or source_skin.shape[-1] != n
        or not bool(torch.isfinite(source_skin).all())
        or bool((source_skin < 0).any())
        or not bool(torch.allclose(
            source_skin.sum(-1), torch.ones_like(source_skin[..., 0]),
            atol=1.e-5, rtol=0.,
        ))
    ):
        raise ValueError("RSS_VNEXT_DENSE_BRANCH_NATIVE_SKIN_INVALID")
    if source_joint_matrices is not None and (
        source_joint_matrices.ndim < 3
        or source_joint_matrices.shape[-3:] != (n, 4, 4)
        or source_joint_matrices.device != source_skin.device
        or not bool(torch.isfinite(source_joint_matrices).all())
    ):
        raise ValueError("RSS_VNEXT_DENSE_BRANCH_NATIVE_MATRICES_INVALID")
    index = torch.tensor(
        order.order, dtype=torch.long, device=source_skin.device,
    )
    weights = source_skin.index_select(-1, index)
    matrices = (
        source_joint_matrices.index_select(-3, index)
        if source_joint_matrices is not None else None
    )
    return weights, matrices


def dense_rig_curriculum_bucket_v1(
    *, joints: int, chains: int, source_native_qualified: bool,
) -> int:
    """Diagnostic/stratified-sampling tier, not a proof of learned quality.

    64 -> 128 -> 256 -> 512 -> 1024. No source-native qualification means
    the item is ineligible for joint/chain supervision, NOT 'zero joints'.
    """
    if (
        type(joints) is not int or type(chains) is not int
        or not 1 <= joints <= 4096 or not 0 <= chains <= joints
        or type(source_native_qualified) is not bool
        or not source_native_qualified
    ):
        raise ValueError("RSS_VNEXT_DENSE_CURRICULUM_SOURCE_REQUIRED")
    for cap in (64, 128, 256, 512, 1024, 2048, 4096):
        if joints <= cap:
            return cap
    raise AssertionError("unreachable")


__all__ = [
    "AXISBranchCentricJointOrderV1",
    "branch_contiguous_joint_order_v1",
    "reorder_native_joint_columns_v1",
    "dense_rig_curriculum_bucket_v1",
]
