from __future__ import annotations

"""Exact source-native 4-sparse skin -> one TESSA M* topology.

This route is intentionally narrower than the independent native-face +
barycentric candidate transport: it is only valid when the original IRIS M0
indexed surface has an independently certified *bijective* native-source
vertex correspondence and exactly the same source face graph. TESSA's
approved original-vertex/edge-midpoint lineage then gives exact source
weights on M*, without coordinates, nearest-point search, a second rig, or
silently dropping a source influence. Midpoints can have up to eight source
joint influences. Unknown/reshaped M0 correspondence must ABSTAIN; a more
general projection uses independent native-face+barycentric evidence.

These are train-only source targets, never model inputs or inference labels.
"""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Mapping

import torch
from torch import Tensor

from .native_face_layer_truth_v1 import tensor_sha256_v1
from .seeded_mstar_teacher_address_v1 import (
    seeded_mstar_teacher_address_sha256_v1,
    require_qualified_mstar_teacher_address_v1,
)
from .tessa_seeded_surface_v1 import TESSASeededSurfaceV1

SCHEMA = "BUSTED.NativeSparseSkinMStarTransport.v1"
RECEIPT_SCHEMA = "BUSTED.IndependentNativeSparseSkinMStarReceipt.v1"
MAX_SOURCE_SPARSE_SLOTS = 8


def _is_sha(value: object) -> bool:
    return (type(value) is str and len(value) == 64 and
            all(c in "0123456789abcdef" for c in value))


def _face_multiset(faces: Tensor) -> Counter:
    # Triangle winding/face file order is not a vertex-skin identity.
    return Counter(tuple(sorted(row)) for row in faces.detach().cpu().tolist())


@dataclass(frozen=True)
class NativeSparseSkinMStarTeacherV1:
    source_asset_sha256: str
    source_qualification_key: str
    axis_teacher_sequence_sha256: str
    native_skin_joint_order_sha256: str
    candidate_mstar_topology_address_sha256: str
    native_rest_vertices: Tensor  # [N,3], independently observed
    native_faces: Tensor          # [F,3], independently observed
    native_skin_indices_4: Tensor # [N,4], original source native joint addresses
    native_skin_weights_4: Tensor # [N,4], original source simplex
    native_joint_count: int
    # Original M0 -> original source vertex. Independently certified bijection.
    m0_to_native_vertex: Tensor   # [M0V], never inferred by nearest XYZ

    def receipt_sha256(self) -> str:
        fields = {
            "schema": SCHEMA,
            "source_asset_sha256": self.source_asset_sha256,
            "source_qualification_key": self.source_qualification_key,
            "axis_teacher_sequence_sha256": self.axis_teacher_sequence_sha256,
            "native_skin_joint_order_sha256": self.native_skin_joint_order_sha256,
            "candidate_mstar_topology_address_sha256": self.candidate_mstar_topology_address_sha256,
            "native_joint_count": self.native_joint_count,
            **{k + "_sha256": tensor_sha256_v1(getattr(self, k))
               for k in (
                   "native_rest_vertices", "native_faces",
                   "native_skin_indices_4", "native_skin_weights_4",
                   "m0_to_native_vertex",
               )},
        }
        return sha256(json.dumps(
            fields, sort_keys=True, separators=(",", ":"),
            allow_nan=False,
        ).encode()).hexdigest()


@dataclass(frozen=True)
class ReplayedMStarSparseSkinV1:
    indices: Tensor       # [1,M*V,8] in native/AXIS-confirmed joint order
    weights: Tensor       # [1,M*V,8] exact positive merged support
    mstar_topology_address_sha256: str
    source_teacher_receipt_sha256: str
    source_positive_influences: int
    max_positive_influences_per_vertex: int
    product_training_admitted: bool = False


def replay_native_sparse_skin_on_mstar_v1(
    *,
    source: NativeSparseSkinMStarTeacherV1,
    mstar: TESSASeededSurfaceV1,
    candidate_rest: Tensor,  # final model M* rest [1,V,3], not just M0 seed
    active_mstar_topology_address_sha256: str,
    trusted_source_registry: Mapping[str, Mapping[str, object]],
    dataset_manifest_sha256: str,
    expected_axis_teacher_sequence_sha256: str,
    rest_tolerance_ratio: float = .07,
) -> ReplayedMStarSparseSkinV1:
    """Fail closed unless independent source M0 permutation + exact graph exist.

    This is a *target transport only*. A caller still has to qualify the
    actual M* shared-H model, causal AXIS hidden states, codec and data split.
    """
    if type(source) is not NativeSparseSkinMStarTeacherV1:
        raise ValueError("RSS_MSTAR_SPARSE_SOURCE_TYPE")
    mstar.validate()
    active_address = seeded_mstar_teacher_address_sha256_v1(mstar)
    require_qualified_mstar_teacher_address_v1(
        transport_address_sha256=source.candidate_mstar_topology_address_sha256,
        active_mstar_address_sha256=active_mstar_topology_address_sha256,
    )
    require_qualified_mstar_teacher_address_v1(
        transport_address_sha256=active_address,
        active_mstar_address_sha256=active_mstar_topology_address_sha256,
    )
    if (
        not all(_is_sha(x) for x in (
            source.source_asset_sha256, source.axis_teacher_sequence_sha256,
            source.native_skin_joint_order_sha256, dataset_manifest_sha256,
            expected_axis_teacher_sequence_sha256,
        ))
        or not source.source_qualification_key
        or source.axis_teacher_sequence_sha256 != expected_axis_teacher_sequence_sha256
        or type(rest_tolerance_ratio) not in (float, int)
        or not 0 < rest_tolerance_ratio <= .07
        or type(source.native_joint_count) is not int
        or not 1 <= source.native_joint_count <= 4096
    ):
        raise ValueError("RSS_MSTAR_SPARSE_IDENTITY_POLICY")
    n = source.native_rest_vertices.shape[0] if source.native_rest_vertices.ndim == 2 else -1
    f = source.native_faces.shape[0] if source.native_faces.ndim == 2 else -1
    m0 = mstar.original_vertex_count
    dev = mstar.xyz.device
    if (
        n < 3 or f < 1 or m0 != n
        or source.native_rest_vertices.shape != (n, 3)
        or source.native_faces.shape != (f, 3)
        or source.native_faces.dtype != torch.long
        or source.native_skin_indices_4.shape != (n, 4)
        or source.native_skin_indices_4.dtype != torch.long
        or source.native_skin_weights_4.shape != (n, 4)
        or source.m0_to_native_vertex.shape != (m0,)
        or source.m0_to_native_vertex.dtype != torch.long
        or any(t.device != dev for t in (
            source.native_rest_vertices, source.native_faces,
            source.native_skin_indices_4, source.native_skin_weights_4,
            source.m0_to_native_vertex,
        ))
        or any(t.dtype != mstar.xyz.dtype for t in (
            source.native_rest_vertices, source.native_skin_weights_4,
        ))
        or not all(bool(torch.isfinite(t).all()) for t in (
            source.native_rest_vertices, source.native_skin_weights_4,
        ))
        or bool((source.native_faces < 0).any())
        or int(source.native_faces.max()) >= n
        or bool((source.native_skin_indices_4 < 0).any())
        or int(source.native_skin_indices_4.max()) >= source.native_joint_count
        or bool((source.native_skin_weights_4 < 0).any())
        or bool((source.native_skin_weights_4 > 1).any())
        or not bool(torch.allclose(
            source.native_skin_weights_4.sum(-1),
            torch.ones(n, dtype=mstar.xyz.dtype, device=dev),
            atol=1e-6, rtol=0.,
        ))
        or bool((source.m0_to_native_vertex < 0).any())
        or int(source.m0_to_native_vertex.max()) >= n
        or len(torch.unique(source.m0_to_native_vertex)) != n
    ):
        raise ValueError("RSS_MSTAR_SPARSE_NATIVE_DOMAIN")

    # Independent source & original M0 graph must have EXACT triangle sets.
    # Faces are allowed to be in different file order / winding, but there
    # is no coordinate-nearest bridge or semantic guess.
    native_source_faces = source.m0_to_native_vertex[mstar.original_faces]
    if (len(mstar.original_faces) != f or
            _face_multiset(native_source_faces) != _face_multiset(source.native_faces)):
        raise ValueError("RSS_MSTAR_SPARSE_NATIVE_FACE_GRAPH_MISMATCH")

    # Geometry only checks the already-certified topology/permutation. It
    # cannot invent a vertex matching. The source bbox is a source-unit scale.
    source_span = torch.linalg.vector_norm(
        source.native_rest_vertices.amax(dim=0) -
        source.native_rest_vertices.amin(dim=0),
    )
    if not bool(torch.isfinite(source_span)) or float(source_span) <= 1.e-9:
        raise ValueError("RSS_MSTAR_SPARSE_SOURCE_SCALE_INVALID")
    parent = torch.as_tensor(
        mstar.parent_seed_edges, device=dev, dtype=torch.long,
    )
    native_ends = source.m0_to_native_vertex[parent]
    parent_weights = torch.as_tensor(
        mstar.parent_seed_weights, device=dev, dtype=mstar.xyz.dtype,
    )
    expected_xyz = (
        source.native_rest_vertices[native_ends] * parent_weights[:, :, None]
    ).sum(dim=1)
    if (
        not isinstance(candidate_rest, Tensor)
        or candidate_rest.shape != mstar.xyz.shape
        or candidate_rest.device != dev
        or candidate_rest.dtype != mstar.xyz.dtype
        or not bool(torch.isfinite(candidate_rest).all())
    ):
        raise ValueError("RSS_MSTAR_SPARSE_FINAL_REST_DOMAIN")
    for predicted in (mstar.xyz, candidate_rest):
        rest_error = torch.linalg.vector_norm(
            predicted[0].detach() - expected_xyz, dim=-1,
        )
        if not bool((rest_error <= source_span * rest_tolerance_ratio).all()):
            raise ValueError("RSS_MSTAR_SPARSE_REST_SUPPORT_DRIFT")

    # Verify every independently witnessed source skin row is <=4-sparse in
    # source joint space; no duplicate *positive* native joint ID.
    active = source.native_skin_weights_4 > 0
    for i in range(1, 4):
        if bool(((source.native_skin_indices_4[:, :i] ==
                  source.native_skin_indices_4[:, i:i+1]) &
                 active[:, :i] & active[:, i:i+1]).any()):
            raise ValueError("RSS_MSTAR_SPARSE_DUPLICATE_NATIVE_JOINT")

    expected = {
        "schema": RECEIPT_SCHEMA,
        "admission_status": "QUALIFIED_SOURCE_NATIVE_EXACT_M0_TO_MSTAR",
        "dataset_manifest_sha256": dataset_manifest_sha256,
        "source_asset_sha256": source.source_asset_sha256,
        "native_sparse_transport_sha256": source.receipt_sha256(),
        "mstar_topology_address_sha256": active_address,
        "axis_teacher_sequence_sha256": expected_axis_teacher_sequence_sha256,
        "native_skin_joint_order_sha256": source.native_skin_joint_order_sha256,
        "m0_native_reindex_independently_verified": True,
        "native_face_graph_independently_verified": True,
        "native_skin_columns_match_axis_joint_order": True,
        "source_rights_independently_verified": True,
        "generated_views_as_source_skin_truth": False,
    }
    receipt = trusted_source_registry.get(source.source_qualification_key)
    if not isinstance(receipt, Mapping) or any(
        receipt.get(k) != val for k, val in expected.items()
    ):
        raise ValueError("RSS_MSTAR_SPARSE_INDEPENDENT_RECEIPT_REQUIRED")

    # Every approved TESSA vertex is exactly a source M0 vertex or an M0 edge
    # midpoint; preserve ALL original skin joint support. No arbitrary top-K.
    source_indices = source.native_skin_indices_4[native_ends]    # [V,2,4]
    source_weights = source.native_skin_weights_4[native_ends]    # [V,2,4]
    candidate_weights = (
        source_weights * parent_weights[:, :, None]
    ).reshape(1, -1, MAX_SOURCE_SPARSE_SLOTS)
    candidate_indices = source_indices.reshape(1, -1, MAX_SOURCE_SPARSE_SLOTS)

    # Coalesce repeated native joint addresses without deleting an influence.
    # The earliest position owns the total sum; later duplicates stay as zero.
    merged = torch.zeros_like(candidate_weights)
    for col in range(MAX_SOURCE_SPARSE_SLOTS):
        if col == 0:
            target = torch.zeros_like(candidate_indices[:, :, 0])
        else:
            earlier = (candidate_indices[:, :, :col] ==
                       candidate_indices[:, :, col:col+1])
            first = earlier.int().argmax(dim=-1)
            target = torch.where(earlier.any(dim=-1), first,
                                 torch.full_like(first, col))
        merged.scatter_add_(2, target[..., None],
                            candidate_weights[:, :, col:col+1])
    if (
        not bool(torch.isfinite(merged).all())
        or bool((merged < 0).any())
        or not bool(torch.allclose(
            merged.sum(-1), torch.ones_like(merged[..., 0]),
            atol=1e-6, rtol=0.,
        ))
    ):
        raise ValueError("RSS_MSTAR_SPARSE_TRANSPORT_SIMPLEX_DRIFT")
    return ReplayedMStarSparseSkinV1(
        indices=candidate_indices.detach(),
        weights=merged.detach(),
        mstar_topology_address_sha256=active_address,
        source_teacher_receipt_sha256=source.receipt_sha256(),
        source_positive_influences=int(active.sum().item()),
        max_positive_influences_per_vertex=int((merged > 0).sum(-1).max().item()),
        product_training_admitted=False,
    )


__all__ = [
    "SCHEMA", "RECEIPT_SCHEMA", "MAX_SOURCE_SPARSE_SLOTS",
    "NativeSparseSkinMStarTeacherV1", "ReplayedMStarSparseSkinV1",
    "replay_native_sparse_skin_on_mstar_v1",
]