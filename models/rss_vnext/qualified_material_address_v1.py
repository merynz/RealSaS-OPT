from __future__ import annotations

"""Loss-only geometric QMAS gate. No material identity or product authority.

A uniquely supported local projection is an inferred observation, NOT a
native witness. Ambiguity, missing support, or exhausted work yield no target.
A categorical face target needs a unique face; skin uses local surface support.
"""
from enum import IntEnum
import numpy as np

LEGACY = "GEOMETRIC_NEAREST_V1"
QMAS = "QMAS_GEOMETRIC_GATE_V1"
MAX_FACES = 250_000
MAX_CANDIDATES_PER_POINT = 4096
MAX_CANDIDATE_TESTS = 2_000_000


class MaterialAddressStatusV1(IntEnum):
    NO_SUPPORT = 0
    INFERRED_LOCAL = 1
    AMBIGUOUS = 2
    RESOURCE_LIMIT = 3
    NORMAL_MISMATCH = 4


class MaterialProjectionBudgetV1:
    def __init__(self):
        self.remaining = MAX_CANDIDATE_TESTS


def infer_material_addresses_v1(*, vertices, faces, points, normals,
                                distance_limit, min_normal_dot, source_span,
                                scope, budget):
    """Return local face IDs, barycentrics and detached reason codes.

    Center/radius bounds are conservative for every triangle. The margin is
    a geometric rejection heuristic, not calibrated confidence. No teacher
    labels, weights or student loss are used to select an address.
    """
    from scipy.spatial import cKDTree
    from trimesh.triangles import closest_point, points_to_barycentric

    if (scope not in ("SURFACE", "FACE") or not isinstance(budget, MaterialProjectionBudgetV1)
            or not np.isfinite(source_span) or source_span <= 0
            or not 0 < distance_limit <= .07 * source_span
            or not 0 <= min_normal_dot <= 1):
        raise ValueError("RSS_VNEXT_QMAS_PROJECTION_POLICY")
    ids = np.full(len(points), -1, dtype=np.int64)
    bary = np.zeros((len(points), 3), dtype=np.float64)
    status = np.full(len(points), MaterialAddressStatusV1.NO_SUPPORT, dtype=np.int64)
    if len(faces) > MAX_FACES:
        status[:] = MaterialAddressStatusV1.RESOURCE_LIMIT
        return ids, bary, status
    tri = vertices[faces]
    if not len(tri):
        return ids, bary, status
    centers = tri.mean(1)
    radii = np.linalg.norm(tri - centers[:, None], axis=-1).max(1)
    face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area2 = np.linalg.norm(face_normals, axis=-1)
    tree = cKDTree(centers)
    rmax = float(radii.max())
    margin = .001 * source_span
    eps = 1.e-8 * source_span
    for i, (x, n) in enumerate(zip(points, normals)):
        nn = np.linalg.norm(n)
        if nn <= 1.e-8:
            status[i] = MaterialAddressStatusV1.NORMAL_MISMATCH
            continue
        # Count before allocating the candidate list. Conservative overflow
        # is unknown, never a nearest-face fallback that hides alternatives.
        radius = distance_limit + rmax + eps
        count = tree.query_ball_point(x, radius, return_length=True)
        if count > MAX_CANDIDATES_PER_POINT or count > budget.remaining:
            status[i] = MaterialAddressStatusV1.RESOURCE_LIMIT
            continue
        budget.remaining -= count
        rows = np.asarray(tree.query_ball_point(x, radius), dtype=np.int64)
        rows = rows[np.linalg.norm(centers[rows] - x, axis=-1) <= distance_limit + radii[rows] + eps]
        rows = rows[area2[rows] > 1.e-11]
        if not len(rows):
            continue
        close = closest_point(tri[rows], np.broadcast_to(x, (len(rows), 3)))
        dist = np.linalg.norm(close - x, axis=-1)
        valid = np.isfinite(dist) & (dist <= distance_limit + eps)
        rows, close, dist = rows[valid], close[valid], dist[valid]
        if not len(rows):
            continue
        cosine = (face_normals[rows] @ n) / (area2[rows] * nn)
        # Reject a closest incompatible normal rather than silently selecting
        # a more distant compatible surface on the other side of a fold.
        best = int(np.lexsort((rows, dist))[0])
        if np.any((dist <= dist[best] + eps) & (cosine < min_normal_dot)):
            status[i] = MaterialAddressStatusV1.NORMAL_MISMATCH
            continue
        near = dist <= dist[best] + margin + eps
        # A slightly more distant, incompatible surface may be the other
        # side of a thin fold. Normal agreement alone is not material identity.
        # Reject even a compatible nearest face in this near-tie region.
        if np.any(near & (cosine < min_normal_dot)):
            status[i] = MaterialAddressStatusV1.AMBIGUOUS
            continue
        rivals = np.flatnonzero(near)
        chosen = rows[best]
        ambiguous = False
        for k in rivals:
            if k == best:
                continue
            if scope == "FACE":
                ambiguous = True
                break
            shared = np.intersect1d(faces[chosen], faces[rows[k]])
            # Only a local shared support can identify a harmless triangle
            # boundary tie. Distinct disconnected or overlapping addresses
            # are never identified just because XYZ coincides.
            if not len(shared) or len(shared) == 3 or np.linalg.norm(close[k] - close[best]) > 2 * margin + eps:
                ambiguous = True
                break
            if len(shared) == 1:
                d0 = np.linalg.norm(close[best] - vertices[shared[0]])
                d1 = np.linalg.norm(close[k] - vertices[shared[0]])
            else:
                a, b = vertices[shared]
                edge = b - a
                sq = float(edge @ edge)
                def edge_distance(p):
                    t = np.clip(float((p - a) @ edge) / max(sq, 1.e-30), 0., 1.)
                    return np.linalg.norm(p - (a + t * edge))
                d0, d1 = edge_distance(close[best]), edge_distance(close[k])
            if max(d0, d1) > 2 * margin + eps:
                ambiguous = True
                break
        if ambiguous:
            status[i] = MaterialAddressStatusV1.AMBIGUOUS
            continue
        bc = points_to_barycentric(tri[chosen:chosen+1], close[best:best+1])[0]
        if not np.isfinite(bc).all() or (bc < -1.e-6).any() or (bc > 1+1.e-6).any():
            continue
        bc = np.clip(bc, 0., 1.)
        if bc.sum() <= 0:
            continue
        ids[i], bary[i] = chosen, bc / bc.sum()
        status[i] = MaterialAddressStatusV1.INFERRED_LOCAL
    return ids, bary, status
