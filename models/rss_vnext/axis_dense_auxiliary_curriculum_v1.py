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



def branch_ordered_axis_teacher_events_v1(
    *, events, order: AXISBranchCentricJointOrderV1,
    tokens_per_joint: int,
):
    """Permute an authored AXIS teacher program WITHOUT changing its meaning.

    JOINT and FRAME addresses, all joint-target pointers, and the positional
    SKIN_CODE blocks change together. CONTROL/CONSTRAINT/CHAIN ordinal IDs do
    not change; every joint reference within these events does.
    Fail closed on incomplete or non-causal source programs. Apply BEFORE
    hashing/qualifying the source teacher and before training the checkpoint.
    """
    from dataclasses import replace
    from models.axis.rig_program_model_v6 import (
        AXISRigProgramGrammarV6Product as Grammar,
        RigGrammarStateV6, RigTokenKindV6 as K,
    )
    ev = tuple(events)
    n = len(order.order)
    if (
        type(tokens_per_joint) is not int or not 1 <= tokens_per_joint <= 32
        or not ev or len(order.inverse) != n
        or sorted(order.order) != list(range(n))
        or sorted(order.inverse) != list(range(n))
    ):
        raise ValueError("RSS_VNEXT_BCT_AXIS_TEACHER_DOMAIN")
    state = RigGrammarStateV6()
    for item in ev:
        state = Grammar.advance(
            state, item.kind, tokens_per_joint=tokens_per_joint,
        )
    if state.section.name != "DONE" or state.joint_count != n:
        raise ValueError("RSS_VNEXT_BCT_AXIS_INCOMPLETE_TEACHER")
    joints = [e for e in ev if e.kind == K.JOINT]
    frames = [e for e in ev if e.kind == K.FRAME]
    codes = [e for e in ev if e.kind == K.SKIN_CODE]
    if len(frames) != n or len(codes) != n * tokens_per_joint:
        raise ValueError("RSS_VNEXT_BCT_AXIS_FRAME_OR_CODE_COVERAGE")
    source_parents = tuple(int(e.pointer_a) for e in joints)
    # Original source sequence is causally ordered. Branch order is built
    # using the SAME native indexed joint table and source 3D coordinates.
    if any(p >= i or p < -1 for i, p in enumerate(source_parents)):
        raise ValueError("RSS_VNEXT_BCT_AXIS_SOURCE_PARENT_NONCAUSAL")
    if tuple(
        -1 if source_parents[old] < 0
        else order.inverse[source_parents[old]]
        for old in order.order
    ) != order.remapped_parents:
        raise ValueError("RSS_VNEXT_BCT_AXIS_PARENT_PERMUTATION_DRIFT")
    frame_by_joint = {}
    for frame in frames:
        if frame.pointer_a in frame_by_joint or not 0 <= frame.pointer_a < n:
            raise ValueError("RSS_VNEXT_BCT_AXIS_FRAME_OWNER_INVALID")
        frame_by_joint[frame.pointer_a] = frame
    if len(frame_by_joint) != n:
        raise ValueError("RSS_VNEXT_BCT_AXIS_FRAME_COVERAGE")
    inverse = order.inverse
    def translate(v):
        return -1 if v == -1 else inverse[v]
    # Reconstruct individual typed sections while retaining their order.
    output = []
    sections = {
        K.JOINT: [replace(joints[old], pointer_a=translate(
            joints[old].pointer_a
        )) for old in order.order],
        K.FRAME: [replace(
            frame_by_joint[old], pointer_a=inverse[old],
        ) for old in order.order],
        K.SKIN_CODE: [
            e for old in order.order
            for e in codes[old*tokens_per_joint:(old+1)*tokens_per_joint]
        ],
    }
    counters = {key: 0 for key in sections}
    for item in ev:
        if item.kind in sections:
            k = item.kind
            output.append(sections[k][counters[k]])
            counters[k] += 1
        elif item.kind in (
            K.CONTROL_TARGET, K.CONSTRAINT_OUTPUT,
        ):
            if not 0 <= item.pointer_a < n:
                raise ValueError("RSS_VNEXT_BCT_AXIS_JOINT_TARGET_INVALID")
            output.append(replace(item, pointer_a=translate(item.pointer_a)))
        elif item.kind == K.CHAIN:
            if not 0 <= item.pointer_a < n or not 0 <= item.pointer_b < n:
                raise ValueError("RSS_VNEXT_BCT_AXIS_CHAIN_ENDPOINT_INVALID")
            output.append(replace(
                item, pointer_a=translate(item.pointer_a),
                pointer_b=translate(item.pointer_b),
            ))
        elif item.kind == K.ANCHOR and item.anchor_parent_kind == 0:
            if not 0 <= item.pointer_a < n:
                raise ValueError("RSS_VNEXT_BCT_AXIS_ANCHOR_JOINT_INVALID")
            output.append(replace(item, pointer_a=translate(item.pointer_a)))
        else:
            output.append(item)
    # Strictly validate entire output and CHAIN ancestry after reindexing.
    state = RigGrammarStateV6()
    for item in output:
        state = Grammar.advance(
            state,item.kind,tokens_per_joint=tokens_per_joint,
        )
    if state.section.name != "DONE":
        raise ValueError("RSS_VNEXT_BCT_AXIS_OUTPUT_GRAMMAR")
    for item in output:
        if item.kind == K.CHAIN:
            cursor = item.pointer_b
            while cursor >= 0 and cursor != item.pointer_a:
                cursor = order.remapped_parents[cursor]
            if cursor != item.pointer_a:
                raise ValueError("RSS_VNEXT_BCT_AXIS_CHAIN_NO_LONGER_ANCESTRAL")
    return tuple(output)


def validate_branch_ordered_axis_teacher_v1(
    *, original_events, branch_events,
    source_parents: Sequence[int], source_joint_xyz: Tensor,
    tokens_per_joint: int,
) -> AXISBranchCentricJointOrderV1:
    """Truth Foundry admission gate for the exact branch-reordered sequence."""
    order=branch_contiguous_joint_order_v1(source_parents,source_joint_xyz)
    expected=branch_ordered_axis_teacher_events_v1(
        events=original_events,order=order,
        tokens_per_joint=tokens_per_joint,
    )
    if tuple(branch_events) != expected:
        raise ValueError("RSS_VNEXT_BCT_AXIS_TEACHER_REPLAY_DRIFT")
    return order


__all__ = [
    "AXISBranchCentricJointOrderV1",
    "branch_contiguous_joint_order_v1",
    "reorder_native_joint_columns_v1",
    "dense_rig_curriculum_bucket_v1",
    "branch_ordered_axis_teacher_events_v1",
    "validate_branch_ordered_axis_teacher_v1",
]
