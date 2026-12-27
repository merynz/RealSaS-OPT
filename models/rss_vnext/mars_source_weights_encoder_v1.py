"""Source-only W32 weight authority encoder for MARS.SourceCore.v1.

This is not a learned R encoder. The input is an independently verified,
already normalized FP32 source CSR in the original material-occurrence order.
Columns are source palette indices with explicit raw node IDs; remapping to A
is by exact raw node ID, never nearest joint or latent geometry. This version
covers an entirely skinned source scope. Rigid/unskinned material occurrences
need a different typed source path; they are not assigned fabricated weights.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mars_source_core_v1 import (
    MAX_JOINTS,
    MAX_PACKET_BYTES,
    MAX_VERTICES,
    ArticulationAddressPacket,
    MaterialAddressPacket,
    SourceWeights,
    _graph_order,
)

# Separate working-memory limit, not a learned or per-vertex influence cap.
MAX_W32_NNZ = 8_000_000
_MAX_SORT_BLOCK_NNZ = 65_536
_SIMPLEX_TOL = 2e-6


def _require(condition: bool, name: str) -> None:
    if not condition:
        raise ValueError("MARS_W32_ENCODER_" + name)


def _immutable(a: np.ndarray) -> np.ndarray:
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def _node_ids(a, length: int, label: str) -> np.ndarray:
    _require(isinstance(a, np.ndarray) and a.dtype.kind in "iu" and
             a.shape == (length,) and
             np.all((a >= 0) & (a <= np.iinfo(np.int64).max)) and
             len(np.unique(a)) == length, label)
    return a.astype(np.int64)


@dataclass(frozen=True)
class WeightChartDiagnostics:
    material_rows: int
    graph_rows: int
    positive_entries: int
    maximum_row_support: int
    source_simplex_max_error: float
    stored_simplex_max_error: float
    raw_normalization_max_abs: float
    changed_palette_positions: int


@dataclass(frozen=True)
class EncodedSourceWeightsW32:
    """Canonical W32 source wire packet and readout, not a source admission."""
    count: np.ndarray
    joint: np.ndarray
    weight: np.ndarray
    source_weights: SourceWeights
    diagnostics: WeightChartDiagnostics

    def npz_arrays(self) -> dict[str, np.ndarray]:
        return {"count": self.count, "joint": self.joint, "weight": self.weight}


def encode_source_weights_w32_v1(
    indptr: np.ndarray, columns: np.ndarray, weights: np.ndarray, *,
    source_palette_node_ids: np.ndarray, material: MaterialAddressPacket,
    articulation: ArticulationAddressPacket, skin_supported: np.ndarray,
) -> EncodedSourceWeightsW32:
    """Canonicalize source CSR into the existing R381 W32 packet ABI.

    Caller must independently bind input CSR rows to the same original
    material occurrences represented by M (and later pin the source vertex
    pack, M and A packet hashes in the sidecar manifest). This function does
    not infer row correspondence or source authorization from array shapes.

    All supplied material rows must be explicitly typed as skin-supported,
    with nonempty positive source CSR rows; mixed/rigid/unskinned scopes fail
    closed. The caller may use this on a separately verified skinned-only
    scope, but it does not produce or imply a full mixed-puppet sidecar.

    Source palette columns may be unsorted, but must be distinct within each
    canonical source CSR row. Raw repeated GLTF influence slots must have
    been consolidated by the source extractor before this call; duplicates,
    explicit zero entries, negative values, and malformed CSR fail closed.
    Every source palette node must exist in the supplied A graph by exact
    source node ID. Target A may contain true joint rows without influences.
    No nearest fallback, no cap at four influences, no top-k truncation.

    Preserve positive support. Normalize only small FP32 simplex rounding
    drift (<=2e-6) using float64, then store FP32 exactly. No mass floor, no
    normalization of corrupt non-simplex source rows. Canonical columns are
    ascending within original material occurrence rows, without changing row
    order. count is uint8 when possible, uint16 otherwise; joint is uint16.
    """
    _require(isinstance(material, MaterialAddressPacket) and
             material.coordinates.material is True and
             material.coordinates.cell.ndim == 2 and
             material.coordinates.cell.shape[1] == 3, "MATERIAL_SCOPE")
    N = len(material.coordinates.cell)
    _require(0 < N <= MAX_VERTICES, "MATERIAL_SCOPE")
    faces = material.faces
    _require(isinstance(faces, np.ndarray) and faces.dtype.kind in "iu" and
             faces.ndim == 2 and faces.shape[1] == 3 and
             np.all((faces >= 0) & (faces < N)), "MATERIAL_FACE_DOMAIN")
    _require(material.coordinates.decode().shape == (N,3), "MATERIAL_SCOPE")
    _require(isinstance(articulation, ArticulationAddressPacket) and
             articulation.coordinates.material is False and
             articulation.coordinates.cell.ndim == 2 and
             articulation.coordinates.cell.shape[1] == 3, "ARTICULATION_SCOPE")
    J = len(articulation.coordinates.cell)
    _require(0 < J <= MAX_JOINTS, "ARTICULATION_SCOPE")
    _require(articulation.coordinates.decode().shape == (J,3), "ARTICULATION_SCOPE")
    parent, _ = _graph_order(articulation.parent)
    _require(parent.shape == (J,), "ARTICULATION_PARENT_DOMAIN")
    roles = articulation.role_candidate
    _require(isinstance(roles, np.ndarray) and roles.dtype.kind in "iu" and
             roles.shape == (J,) and np.all((roles >= -1) & (roles < 19)),
             "ARTICULATION_ROLE_DOMAIN")
    target_nodes = _node_ids(articulation.source_node_ids, J, "TARGET_NODE_IDS")
    _require(isinstance(source_palette_node_ids, np.ndarray) and
             source_palette_node_ids.ndim == 1 and
             0 < len(source_palette_node_ids) <= MAX_JOINTS, "SOURCE_PALETTE")
    P = len(source_palette_node_ids)
    palette = _node_ids(source_palette_node_ids, P, "SOURCE_PALETTE")
    # Explicit dense mapping by raw IDs, not array order.
    lookup = {int(n): k for k, n in enumerate(target_nodes)}
    _require(all(int(n) in lookup for n in palette), "MISSING_PALETTE_NODE")
    mapping = np.array([lookup[int(n)] for n in palette], dtype=np.uint16)

    _require(isinstance(skin_supported, np.ndarray) and
             skin_supported.dtype == np.bool_ and skin_supported.shape == (N,),
             "SKIN_SUPPORT_MASK")
    _require(skin_supported.all(), "UNSKINNED_SCOPE_HOLD")
    _require(isinstance(indptr, np.ndarray) and indptr.dtype.kind in "iu" and
             indptr.shape == (N+1,), "CSR_POINTER_DOMAIN")
    _require(isinstance(weights, np.ndarray) and weights.dtype.kind == "f" and
             weights.dtype.itemsize == 4 and weights.ndim == 1,
             "CSR_WEIGHT_FP32_DOMAIN")
    K = len(weights)
    _require(0 < K <= MAX_W32_NNZ and 2*N+6*K <= MAX_PACKET_BYTES,
             "CSR_EXTENT")
    _require(np.all((indptr >= 0) & (indptr <= K)) and int(indptr[0]) == 0 and
             int(indptr[-1]) == K, "CSR_POINTER_DOMAIN")
    ptr = indptr.astype(np.int64)
    counts = np.diff(ptr)
    _require(np.all(counts >= 0), "CSR_POINTER_ORDER")
    _require(np.all(counts > 0), "ZERO_SKIN_ROW_HOLD")
    _require(np.all(counts <= P), "CSR_COUNT_DOMAIN")
    _require(isinstance(columns, np.ndarray) and columns.dtype.kind in "iu" and
             columns.shape == (K,) and np.all((columns >= 0) & (columns < P)),
             "CSR_COLUMN_DOMAIN")
    _require(np.isfinite(weights).all() and np.all(weights > 0.),
             "CSR_POSITIVE_DOMAIN")
    count_dtype = np.uint8 if counts.max() <= 255 else np.uint16
    count = counts.astype(count_dtype)
    joint = np.empty(K, dtype=np.uint16)
    stored = np.empty(K, dtype=np.float32)
    source_simplex_max = stored_simplex_max = norm_max = 0.

    # Bound sorting/staging by complete CSR rows. No dense N*J allocation and
    # no row crosses a block boundary. Column sorting is stable by explicit
    # source graph addresses; duplicates in an authority CSR are rejected.
    start = 0
    while start < N:
        target_end = ptr[start] + _MAX_SORT_BLOCK_NNZ
        stop = int(np.searchsorted(ptr, target_end, side="right") - 1)
        stop = max(start+1, min(N, stop))
        lo, hi = int(ptr[start]), int(ptr[stop])
        local_ptr = ptr[start:stop+1] - lo
        row = np.repeat(np.arange(stop-start, dtype=np.int32), counts[start:stop])
        graph_col = mapping[columns[lo:hi].astype(np.int64)]
        order = np.lexsort((graph_col, row))
        j = graph_col[order]
        _require(np.all((np.diff(row) != 0) |
                        (np.diff(j.astype(np.int64)) > 0)), "DUPLICATE_SOURCE_COLUMN")
        w = weights[lo:hi][order].astype(np.float64)
        total = np.add.reduceat(w, local_ptr[:-1])
        _require(np.all(np.isfinite(total) & (abs(total-1.) <= _SIMPLEX_TOL)),
                 "SOURCE_SIMPLEX")
        source_simplex_max = max(source_simplex_max, float(abs(total-1.).max()))
        wn = (w/total[row]).astype(np.float32)
        _require(np.isfinite(wn).all() and np.all(wn > 0.),
                 "NORMALIZATION_SUPPORT_LOSS")
        stored_total = np.add.reduceat(wn.astype(np.float64), local_ptr[:-1])
        stored_simplex_max = max(stored_simplex_max, float(abs(stored_total-1.).max()))
        norm_max = max(norm_max, float(abs(wn.astype(np.float64)-w).max()))
        joint[lo:hi] = j
        stored[lo:hi] = wn
        start = stop

    # Reuse the exact existing wire reader's source simplex and support guard.
    readout = SourceWeights.from_w32(count, joint, stored,
                                     vertex_count=N, joint_count=J)
    return EncodedSourceWeightsW32(
        count=_immutable(count), joint=_immutable(joint), weight=_immutable(stored),
        source_weights=readout,
        diagnostics=WeightChartDiagnostics(
            material_rows=N, graph_rows=J, positive_entries=K,
            maximum_row_support=int(counts.max()),
            source_simplex_max_error=source_simplex_max,
            stored_simplex_max_error=stored_simplex_max,
            raw_normalization_max_abs=norm_max,
            changed_palette_positions=int((mapping!=np.arange(P)).sum()),
        ),
    )
