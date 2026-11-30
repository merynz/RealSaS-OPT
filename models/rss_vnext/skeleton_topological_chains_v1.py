from __future__ import annotations

"""Topological paths of the actual joint tree, independent of semantic PART.

Every parent edge belongs to exactly one maximal nonbranching path.
Branch junctions can appear in more than one path; this is structural
incidence, not multiple skin ownership. No new joints or edges are minted.
"""
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class SkeletonTopologicalChainsV1:
    paths: tuple[tuple[int, ...], ...]
    joint_memberships: tuple[tuple[int, ...], ...]


def skeleton_topological_chains_v1(parents: Sequence[int], *, allow_forest: bool = False) -> SkeletonTopologicalChainsV1:
    parents = tuple(parents)
    n = len(parents)
    if not 1 <= n <= 4096 or any(type(p) is not int or p < -1 or p >= n or p == i
                               for i, p in enumerate(parents)):
        raise ValueError("RSS_VNEXT_SKELETON_PARENT_DOMAIN")
    roots = [i for i, p in enumerate(parents) if p == -1]
    if type(allow_forest) is not bool or not roots or (not allow_forest and len(roots) != 1):
        raise ValueError("RSS_VNEXT_SKELETON_ROOT_COUNT")
    children = [[] for _ in parents]
    for i, p in enumerate(parents):
        if p >= 0:
            children[p].append(i)
    seen = set()
    stack = roots[:]
    while stack:
        i = stack.pop()
        if i in seen:
            raise ValueError("RSS_VNEXT_SKELETON_PARENT_CYCLE")
        seen.add(i)
        stack.extend(children[i])
    if len(seen) != n:
        raise ValueError("RSS_VNEXT_SKELETON_DISCONNECTED_CYCLE")
    paths = []
    for i in range(n):
        if parents[i] == -1 or len(children[i]) != 1:
            for child in children[i]:
                path = [i, child]
                while len(children[path[-1]]) == 1:
                    path.append(children[path[-1]][0])
                paths.append(tuple(path))
    # Isolated roots still need one incidence row for residual pooling.
    paths.extend((root,) for root in roots if not children[root])
    memberships = [[] for _ in parents]
    for k, path in enumerate(paths):
        for j in path:
            memberships[j].append(k)
    if any(not row for row in memberships) or sum(len(p)-1 for p in paths) != n-len(roots):
        raise RuntimeError("RSS_VNEXT_SKELETON_CHAIN_COVERAGE")
    return SkeletonTopologicalChainsV1(tuple(paths), tuple(tuple(x) for x in memberships))
