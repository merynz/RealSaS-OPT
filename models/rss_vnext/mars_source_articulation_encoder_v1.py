"""Source-only articulation pivot chart for MARS.SourceCore.v1.

These are actor-local source graph rows, not canonical anatomical slots, legal
joint controls, or an image-inference output. The caller supplies the verified
FP32 source pivots, exact parent rows, exact raw node IDs, and explicit
historical role candidates (including -1 for withheld/unavailable).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .mars_source_core_v1 import (
    MAX_JOINTS,
    ArticulationAddressPacket,
    OccurrenceCoordinatePacket,
    _graph_order,  # share the existing source readout's rooted-forest validator
)


def _require(condition: bool, name: str) -> None:
    if not condition:
        raise ValueError("MARS_A_ENCODER_" + name)


def _immutable(a: np.ndarray) -> np.ndarray:
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


@dataclass(frozen=True)
class ArticulationChartDiagnostics:
    node_count: int
    unique_position_classes: int
    exact_coincident_extra_nodes: int
    source_zero_length_edges: int
    exterior_cell_nodes: int
    signed_cell_min: tuple[int, int, int]
    signed_cell_max: tuple[int, int, int]
    initial_false_coincident_nodes: int
    initial_false_coincident_pairs: int
    escape_classes: int
    escape_rows: int
    iterations: int
    pivot_max: float
    edge_vector_max: float


@dataclass(frozen=True)
class EncodedSourceArticulation:
    """A.npz packet plus geometric diagnostics, not a mechanical verdict."""
    articulation: ArticulationAddressPacket
    diagnostics: ArticulationChartDiagnostics

    @property
    def bits(self) -> int:
        return self.articulation.coordinates.bits

    def npz_arrays(self) -> dict[str, np.ndarray]:
        a = self.articulation
        c = a.coordinates
        return dict(bits=_immutable(np.array(c.bits, np.int16)),
                    cell=c.cell, offset=c.offset, escape_row=c.escape_row,
                    escape_xyz=c.escape_xyz, parent=a.parent,
                    role=a.role_candidate, source_node_ids=a.source_node_ids)


def _required_escape_indices(rows, J):
    if rows is None:
        return None
    _require(isinstance(rows, np.ndarray) and rows.dtype.kind in "iu" and
             rows.ndim == 1 and len(rows) <= J and
             np.all((rows >= 0) & (rows < J)) and
             len(np.unique(rows)) == len(rows), "REQUIRED_ESCAPE_ROWS")
    return np.sort(rows.astype(np.int64))


def encode_source_articulation_v1(
    pivots: np.ndarray, parent: np.ndarray, source_node_ids: np.ndarray,
    role_candidate: np.ndarray, *, bits: int = 8, required_escape_rows=None,
) -> EncodedSourceArticulation:
    """Encode verified source graph pivot coordinates without welding any rows.

    Pivot cells are signed, on the same 64-unit normalized spatial grid as M.
    Exterior pivots are legal; no projection to the mesh or clamping. Exact +.5
    is cell 64, not clipped to 63 (A is not the bounded material domain).
    Every interior/extended cell is lower-inclusive, upper-exclusive, with
    stored cells authoritative even if rounded offsets decode onto a boundary.
    The signed int32 decoder range is checked before integer conversion; cell
    storage is int16 when all values fit, otherwise int32.

    R360's entire source coincidence partition and zero-edge topology are
    preserved via exact FP32 escapes. Precision decisions use sorted coordinate
    classes, not a quadratic joint-pair matrix. Original node rows, signed
    parent rows, raw node IDs and candidate role labels are unchanged in value
    and order; no canonical role or motion-frame inference is performed.

    Pass the explicitly qualified bit depth. A precise coordinate roundtrip
    alone does not prove coupled learned R/skin or mechanical replay capacity.

    Optional required_escape_rows is a one-dimensional unique integer array
    of raw occurrence row addresses selected by a caller, not a motion or
    semantic claim. Default collision closure is always executed first.
    Nonempty requests promote entire exact source coordinate classes and
    close any new false coincidences. None or an empty integer array takes
    the unchanged default path. Escapes preserve caller FP32 values, not
    unobserved higher precision source or motion accuracy.
    """
    _require(type(bits) is int and bits in (8, 10), "OFFSET_BITS")
    _require(isinstance(pivots, np.ndarray) and pivots.dtype.kind == "f" and
             pivots.dtype.itemsize == 4 and pivots.ndim == 2 and
             pivots.shape[1] == 3 and 0 < len(pivots) <= MAX_JOINTS,
             "PIVOT_FP32_DOMAIN")
    _require(np.isfinite(pivots).all(), "PIVOT_RANGE")
    J = len(pivots)
    request = _required_escape_indices(required_escape_rows, J)

    _require(isinstance(parent, np.ndarray) and parent.dtype.kind in "iu" and
             parent.shape == (J,) and np.all((parent >= -1) & (parent < J)),
             "PARENT_DOMAIN")
    p, _ = _graph_order(parent)
    _require(isinstance(source_node_ids, np.ndarray) and
             source_node_ids.dtype.kind in "iu" and source_node_ids.shape == (J,) and
             np.all((source_node_ids >= 0) &
                    (source_node_ids <= np.iinfo(np.int64).max)) and
             len(np.unique(source_node_ids)) == J, "SOURCE_NODE_ID_DOMAIN")
    _require(isinstance(role_candidate, np.ndarray) and
             role_candidate.dtype.kind in "iu" and role_candidate.shape == (J,) and
             np.all((role_candidate >= -1) & (role_candidate < 19)),
             "ROLE_CANDIDATE_DOMAIN")

    x = pivots.astype(np.float64)
    X, inverse, occurrence_counts = np.unique(
        x, axis=0, return_inverse=True, return_counts=True
    )
    inverse = inverse.reshape(-1)
    # Scale by the exact power of two before moving the integer origin. This
    # avoids floating cancellation of tiny negative values at x=0.
    scaled = X * 64
    integral = np.floor(scaled)
    signed = integral + 32
    _require(np.all((signed >= -2**31) & (signed < 2**31)), "SIGNED_CELL_RANGE")
    cell_dtype = np.int16 if signed.min() >= -32768 and signed.max() <= 32767 else np.int32
    cell = signed.astype(cell_dtype)
    frac = scaled - integral
    _require(np.all((frac >= 0.) & (frac <= 1.)), "LOCAL_OFFSET_DOMAIN")
    levels = 2**bits - 1
    offset = np.rint(frac * levels).astype(np.uint8 if bits == 8 else np.uint16)
    Y = (cell.astype(np.float64) + offset.astype(np.float64)/levels) / 64 - .5

    keep = np.zeros(len(X), dtype=bool)
    first_nodes = first_pairs = 0
    # R360 exact equality closure: each iteration adds an entire raw class.
    # At most len(X) additions; actual source chart is tiny compared to this
    # maximum. No O(J²) stored pair matrix or ordinal-specific resolution.
    for it in range(len(X) + 1):
        Y[keep] = X[keep]
        _, ic, counts = np.unique(Y, axis=0, return_inverse=True, return_counts=True)
        ic = ic.reshape(-1)
        collision = counts[ic] > 1
        if it == 0:
            n = occurrence_counts.astype(np.int64)
            totals = np.zeros(len(counts), dtype=np.int64)
            within = np.zeros(len(counts), dtype=np.int64)
            np.add.at(totals, ic, n)
            np.add.at(within, ic, n*n)
            first_nodes = int(n[collision].sum())
            # False coincident pairs only, not genuine duplicate source rows.
            first_pairs = int(((totals*totals-within)//2).sum())
        if not collision.any():
            break
        prev = int(keep.sum())
        keep[collision] = True
        _require(int(keep.sum()) > prev, "PRECISION_CLOSURE_STALLED")
    else:
        raise ValueError("MARS_A_ENCODER_PRECISION_CLOSURE_LIMIT")

    iteration_count = it + 1
    if request is not None and len(request):
        mandatory = keep.copy()
        keep[inverse[request]] = True
        # All previously kept rows already equal X and all others retain the
        # original quantization, so additional exact classes can be imposed
        # without re-flooring or changing any cell or offset.
        for extra_it in range(len(X) + 1):
            Y[keep] = X[keep]
            _, ic, counts = np.unique(Y, axis=0, return_inverse=True, return_counts=True)
            collision = counts[ic.reshape(-1)] > 1
            if not collision.any():
                break
            prev = int(keep.sum())
            keep[collision] = True
            _require(int(keep.sum()) > prev, "PRECISION_CLOSURE_STALLED")
        else:
            raise ValueError("MARS_A_ENCODER_PRECISION_CLOSURE_LIMIT")
        iteration_count += extra_it + 1
        _require(np.all(keep[mandatory]) and np.all(keep[inverse[request]]),
                 "REQUIRED_ESCAPE_CLOSURE")

    occ_keep = keep[inverse]
    escape_row = np.flatnonzero(occ_keep).astype(np.uint16)
    packet = OccurrenceCoordinatePacket(
        cell=_immutable(cell[inverse]),
        offset=_immutable(offset[inverse]),
        bits=bits,
        escape_row=_immutable(escape_row),
        escape_xyz=_immutable(pivots[escape_row].astype(np.float32)),
        material=False,
    )
    decoded = packet.decode()
    expected = Y[inverse]
    valid = p >= 0
    source_zero = (x[valid] == x[p[valid]]).all(axis=1)
    decoded_zero = (decoded[valid] == decoded[p[valid]]).all(axis=1)
    _require(np.array_equal(decoded, expected) and
             len(np.unique(decoded, axis=0)) == len(X) and
             np.array_equal(decoded[occ_keep], x[occ_keep]) and
             np.array_equal(source_zero, decoded_zero), "PRECISION_GUARD")
    ed = (decoded[valid] - decoded[p[valid]]) - (x[valid] - x[p[valid]])
    chart = ArticulationAddressPacket(
        coordinates=packet,
        parent=_immutable(p.astype(np.int32)),
        source_node_ids=_immutable(source_node_ids.astype(np.int64)),
        role_candidate=_immutable(role_candidate.astype(np.int8)),
    )
    diagnostics = ArticulationChartDiagnostics(
        node_count=J, unique_position_classes=len(X),
        exact_coincident_extra_nodes=J-len(X),
        source_zero_length_edges=int(source_zero.sum()),
        exterior_cell_nodes=int(np.any((packet.cell < 0) | (packet.cell >= 64), axis=1).sum()),
        signed_cell_min=tuple(int(i) for i in cell.min(axis=0)),
        signed_cell_max=tuple(int(i) for i in cell.max(axis=0)),
        initial_false_coincident_nodes=first_nodes,
        initial_false_coincident_pairs=first_pairs,
        escape_classes=int(keep.sum()),
        escape_rows=len(escape_row), iterations=iteration_count,
        pivot_max=float(np.linalg.norm(decoded-x, axis=1).max()),
        edge_vector_max=float(np.linalg.norm(ed, axis=1).max(initial=0.)),
    )
    return EncodedSourceArticulation(chart, diagnostics)


def select_source_articulation_precision_v1(
    pivots: np.ndarray, parent: np.ndarray, source_node_ids: np.ndarray,
    role_candidate: np.ndarray, *,
    qualify: Callable[[EncodedSourceArticulation], bool], required_escape_rows=None,
) -> EncodedSourceArticulation:
    """Try Q8 then Q10, only accepting an external source-mechanics court.

    The callback must independently evaluate the candidate against the
    caller's pinned source truth and unchanged relevant R/W, M, and pose
    contract. No built-in loss/pivot-only threshold sets that policy. Return
    values must be actual bool; a failure at Q10 fails closed. This does not
    record or confer Factory/teacher/production admission and does not persist
    the external court receipt. The caller must retain that receipt separately.
    An optional explicit escape request is forwarded unchanged in meaning to
    both bit-depth candidates; it cannot replace the external court.
    """
    _require(callable(qualify), "MECHANICAL_COURT_REQUIRED")
    # Validate/bound the explicit request and snapshot it before an external
    # court callback can modify the caller's request between bit depths.
    request = None
    if required_escape_rows is not None:
        _require(isinstance(pivots, np.ndarray) and pivots.ndim == 2 and
                 0 < len(pivots) <= MAX_JOINTS, "PIVOT_FP32_DOMAIN")
        request = _required_escape_indices(required_escape_rows, len(pivots))
    for bits in (8, 10):
        a = encode_source_articulation_v1(
            pivots, parent, source_node_ids, role_candidate, bits=bits, required_escape_rows=request
        )
        accepted = qualify(a)
        _require(type(accepted) is bool, "MECHANICAL_COURT_RESULT")
        if accepted:
            return a
    raise ValueError("MARS_A_ENCODER_MECHANICAL_COURT_HOLD")
