"""Source-only encoder of ordered material occurrences for MARS.SourceCore.v1.

This module neither extracts a mesh from a shape latent nor creates source
authority. The caller supplies the already verified FP32 source coordinates in
the canonical material frame and their ordered indexed face corners. Equal XYZ
may represent separate occurrences with different mechanical behavior; all
original occurrence rows and face corners survive encoding.

The Q8/Q10 chart is an approximate geometry codec with exact FP32 precision
escapes. It is not an all-coordinate lossless compression, not a W/A/G/motion
encoder, and not an admission or learned inference path.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mars_source_core_v1 import (
    MAX_PACKET_BYTES,
    MAX_VERTICES,
    MaterialAddressPacket,
    OccurrenceCoordinatePacket,
)

_GRID = 64
_DEGENERATE_AREA2 = 1e-14  # doubled triangle area, normalized source units
_MAX_NORMAL_ANGLE_DEG = 5.0
_MAX_RELATIVE_AREA2 = .1
_MAX_PRECISION_ITERATIONS = 32
_MAX_FACE_BLOCK = 65_536
# Explicit bound on CPU face traversal, separate from the wire packet limit.
MAX_MATERIAL_FACES = 4_000_000


def _require(condition: bool, name: str) -> None:
    if not condition:
        raise ValueError("MARS_M_ENCODER_" + name)


def _immutable(array: np.ndarray) -> np.ndarray:
    return np.frombuffer(array.tobytes(order="C"), dtype=array.dtype).reshape(array.shape)


@dataclass(frozen=True)
class MaterialChartDiagnostics:
    unique_position_classes: int
    escape_classes: int
    escape_rows: int
    initial_new_collision_classes: int
    initial_bad_faces: int
    source_degenerate: int
    new_degenerate: int
    iterations: int
    max_normal_angle: float
    max_relative_area: float
    max_position_error: float


@dataclass(frozen=True)
class EncodedMaterialOccurrences:
    """Codec result; compatible with M.npz of the existing source readout.

    The bit depth is carried separately in the source core manifest. The five
    arrays from `npz_arrays()` are the existing packet ABI. Their bytes are
    immutable and preserve original occurrence address order.
    """

    material: MaterialAddressPacket
    diagnostics: MaterialChartDiagnostics

    @property
    def bits(self) -> int:
        return self.material.coordinates.bits

    def npz_arrays(self) -> dict[str, np.ndarray]:
        c = self.material.coordinates
        return dict(cell=c.cell, offset=c.offset, escape_row=c.escape_row,
                    escape_xyz=c.escape_xyz, faces=self.material.faces)


def encode_material_occurrences_v1(
    vertices: np.ndarray, faces: np.ndarray, *, bits: int = 8, required_escape_rows=None,
) -> EncodedMaterialOccurrences:
    """Build the deterministic, precision-guarded material occurrence chart.

    `vertices` is exactly a finite FP32 [N,3] array in [-.5,.5]. No dtype
    narrowing, normalization, centering, vertex welding or topology repair is
    performed. `faces` is an integer [F,3] array of original corner indices,
    including repeated or degenerate faces if present in the source.

    Cell policy: [lower,upper) for each interior cell, with the domain's exact
    +.5 boundary represented in cell 63 with its maximum local offset. Values
    strictly beyond the box fail closed; they are never clipped. Stored cell
    addresses remain authoritative when the decoded point lies on a cell edge.
    Mathematical floor is evaluated on x*64 before adding the integer origin to
    avoid cancellation across zero at very small negative FP32 coordinates.

    Q-rounding may merge distinct position classes or distort small faces. The
    precision escape closure restores *all occurrence rows* of each affected
    coordinate class to their exact FP32 source values. It repeats until no new
    collision, unexpected degeneracy, >5-degree normal change or >10% doubled
    area change remains. A non-convergent input fails closed.

    Optional required_escape_rows is a unique 1D integer NumPy array of
    original material occurrence row addresses, explicitly selected by the
    caller. First run the unchanged default closure; then promote each
    requested whole exact coordinate class and re-run the same global
    collision/face guards. None or empty integer array preserves default
    packet and diagnostics. All original face rows/corners and stored cell
    and offset addresses remain unchanged. Exact escapes are only FP32 source
    values, not higher precision source truth or motion qualification.

    Caller chooses Q8/Q10. The chart's geometric guards do not by themselves
    certify combined mechanical replay or global generalization.
    """
    _require(type(bits) is int and bits in (8, 10), "OFFSET_BITS")
    _require(
        isinstance(vertices, np.ndarray) and vertices.dtype.kind == "f" and
        vertices.dtype.itemsize == 4 and vertices.ndim == 2 and
        vertices.shape[1] == 3 and 0 < len(vertices) <= MAX_VERTICES,
        "VERTEX_FP32_DOMAIN",
    )
    request = None
    if required_escape_rows is not None:
        rows = required_escape_rows
        _require(isinstance(rows, np.ndarray) and rows.dtype.kind in "iu" and
                 rows.ndim == 1 and len(rows) <= len(vertices) and
                 np.all((rows >= 0) & (rows < len(vertices))) and
                 len(np.unique(rows)) == len(rows), "REQUIRED_ESCAPE_ROWS")
        request = np.sort(rows.astype(np.int64))
    _require(np.isfinite(vertices).all() and
             np.all((vertices >= -.5) & (vertices <= .5)), "VERTEX_RANGE")
    _require(isinstance(faces, np.ndarray) and faces.dtype.kind in "iu" and
             faces.ndim == 2 and faces.shape[1] == 3 and
             len(faces) <= MAX_MATERIAL_FACES, "FACE_DOMAIN")
    # Bound output packet and working index expansion before lossy casts.
    face_dtype = np.uint16 if len(vertices) < 65536 else np.uint32
    offset_dtype = np.uint8 if bits == 8 else np.uint16
    worst_encoded = len(vertices) * (3 + 3 * np.dtype(offset_dtype).itemsize + 4 + 12)
    worst_encoded += faces.size * np.dtype(face_dtype).itemsize
    _require(worst_encoded <= MAX_PACKET_BYTES, "PACKET_EXTENT")
    _require(np.all((faces >= 0) & (faces < len(vertices))), "FACE_INDEX")
    f = faces.astype(face_dtype, copy=True)
    x = vertices.astype(np.float64)

    # The transient unique chart only groups numerically equal positions to
    # make precision decisions. It is never the output material index domain.
    X, inverse = np.unique(x, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    scaled = X * _GRID
    integral = np.floor(scaled)
    cell = (integral + _GRID // 2).astype(np.int16)
    local = scaled - integral
    upper = X == .5
    cell[upper] = _GRID - 1
    local[upper] = 1.
    _require(np.all((cell >= 0) & (cell < _GRID)) and
             np.all((local >= 0.) & (local <= 1.)), "INTERNAL_CELL_DOMAIN")
    levels = 2**bits - 1
    offset = np.rint(local * levels).astype(offset_dtype)
    Y = (cell.astype(np.float64) + offset.astype(np.float64) / levels) / _GRID - .5

    keep = np.zeros(len(X), dtype=bool)
    deg = np.zeros(len(f), dtype=bool)

    def face_blocks():
        for start in range(0, len(f), _MAX_FACE_BLOCK):
            rows = slice(start, start + _MAX_FACE_BLOCK)
            corners = f[rows]
            xf = x[corners]
            cross = np.cross(xf[:, 1] - xf[:, 0], xf[:, 2] - xf[:, 0])
            area = np.linalg.norm(cross, axis=1)
            yield rows, corners, cross, area

    # Work in bounded face blocks; the precision decisions themselves remain
    # global. In particular, each closure iteration uses one fixed Y snapshot.
    for rows, corners, cross, area in face_blocks():
        d = area <= _DEGENERATE_AREA2
        deg[rows] = d
        keep[inverse[corners[d].ravel()]] = True
    first_collisions = first_bad = 0
    normal_min_cos = np.cos(np.deg2rad(_MAX_NORMAL_ANGLE_DEG))

    # Default phase first, unchanged even if a caller later requests escapes.
    # Both phases are monotone, bounded by the existing per-phase closure cap.
    # Retaining the first snapshot diagnostics avoids hiding default errors
    # behind caller precision requests.
    phases = (None, request) if request is not None and len(request) else (None,)
    iteration_count = 0
    for phase in phases:
        if phase is not None:
            mandatory = keep.copy()
            keep[inverse[phase]] = True
        for it in range(_MAX_PRECISION_ITERATIONS):
            Y[keep] = X[keep]
            _, ic, counts = np.unique(Y, axis=0, return_inverse=True, return_counts=True)
            collision = counts[ic.reshape(-1)] > 1
            prev = int(keep.sum())
            keep[collision] = True
            bad_count = new_degenerate = 0
            max_relative_area = max_normal_angle = 0.
            degenerate_exact = True
            for rows, corners, cross, area in face_blocks():
                d = deg[rows]
                ff = Y[inverse[corners]]
                cr = np.cross(ff[:, 1] - ff[:, 0], ff[:, 2] - ff[:, 0])
                ar = np.linalg.norm(cr, axis=1)
                cos = (cr * cross).sum(axis=1) / np.maximum(ar * area, 1e-60)
                bad = (~d) & ((ar <= _DEGENERATE_AREA2) | (cos < normal_min_cos) |
                               (abs(ar - area) > _MAX_RELATIVE_AREA2 * area))
                bad |= d & (ar > _DEGENERATE_AREA2)
                bad_count += int(bad.sum())
                new_degenerate += int(((ar <= _DEGENERATE_AREA2) & ~d).sum())
                keep[inverse[corners[bad].ravel()]] = True
                degenerate_exact &= np.array_equal(ff[d], x[corners[d]])
                if (~d).any():
                    rel_area = abs(ar[~d] - area[~d]) / area[~d]
                    angles = np.degrees(np.arccos(np.clip(cos[~d], -1., 1.)))
                    max_relative_area = max(max_relative_area, float(rel_area.max()))
                    max_normal_angle = max(max_normal_angle, float(angles.max()))
            if it == 0 and phase is None:
                first_collisions = int(collision.sum())
                first_bad = bad_count
            if not collision.any() and bad_count == 0:
                break
            _require(int(keep.sum()) > prev, "PRECISION_CLOSURE_STALLED")
        else:
            raise ValueError("MARS_M_ENCODER_PRECISION_CLOSURE_LIMIT")

        iteration_count += it + 1
        if phase is not None:
            _require(np.all(keep[mandatory]) and np.all(keep[inverse[phase]]),
                     "REQUIRED_ESCAPE_CLOSURE")

    occurrence_keep = keep[inverse]
    escape_rows = np.flatnonzero(occurrence_keep).astype(np.uint32)
    Q = Y[inverse]
    _require(len(np.unique(Q, axis=0)) == len(X) and
             np.array_equal(Q[occurrence_keep], x[occurrence_keep]) and
             degenerate_exact and new_degenerate == 0,
             "PRECISION_GUARD")
    packet = OccurrenceCoordinatePacket(
        cell=_immutable(cell[inverse].astype(np.uint8)),
        offset=_immutable(offset[inverse]),
        bits=bits,
        escape_row=_immutable(escape_rows),
        escape_xyz=_immutable(vertices[escape_rows].astype(np.float32)),
        material=True,
    )
    # Verify the public decoder rather than assuming a private inverse.
    decoded = packet.decode()
    _require(np.array_equal(decoded, Q), "SOURCE_DECODER_PARITY")
    diagnostics = MaterialChartDiagnostics(
        unique_position_classes=len(X), escape_classes=int(keep.sum()),
        escape_rows=len(escape_rows), initial_new_collision_classes=first_collisions,
        initial_bad_faces=first_bad, source_degenerate=int(deg.sum()),
        new_degenerate=new_degenerate,
        iterations=iteration_count,
        max_normal_angle=max_normal_angle,
        max_relative_area=max_relative_area,
        max_position_error=float(np.linalg.norm(decoded - x, axis=1).max()),
    )
    return EncodedMaterialOccurrences(
        material=MaterialAddressPacket(packet, _immutable(f)),
        diagnostics=diagnostics,
    )
