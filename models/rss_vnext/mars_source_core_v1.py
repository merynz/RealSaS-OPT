"""Material-Addressed Rig Space: explicit, source-only mechanical readout.

This is an opt-in, deterministic source evaluation interface, not a learned
producer, TRELLIS shape decoder, V181 adapter, or Factory admission. Source
artifacts and trust roots are supplied by the caller; none are bundled here.

Material vertex rows are independent occurrences (including equal XYZ), faces
are ordered corner pointers, and graph rows are actor-local. Sparse shape G
is conditioning geometry; it does not identify a material occurrence. W32
is a distinct source authority, not an approximation decoded from a learned
R chart. No source ID, W, local motion or label enters image inference here.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
from io import BytesIO
import json
import math
import zipfile
from pathlib import Path

import numpy as np

SOURCE_SCHEMA = "MARS_SOURCE_CORE_V1"
WEIGHT_SCHEMA = "MARS_R381_WEIGHT_AUTHORITY_SIDECAR_V1"
SOURCE_PURPOSE = "SOURCE_REPLAY_ONLY"
# Explicit source readout resource ceilings, not learned capacity claims.
MAX_PACKET_BYTES = 256 * 1024**2
MAX_MANIFEST_BYTES = 16 * 1024**2
MAX_VERTICES = 2_000_000
MAX_JOINTS = 65535
MAX_MOTION_JOINT_STATES = 1_000_000
MAX_DENSE_WEIGHTS = 32_000_000


class EvidenceState(str, Enum):
    """Evidence availability, never a target semantic class."""
    VERIFIED_POSITIVE = "VERIFIED_POSITIVE"
    VERIFIED_NEGATIVE = "VERIFIED_NEGATIVE"
    WITHHELD_AMBIGUOUS = "WITHHELD_AMBIGUOUS"
    NO_SOURCE_SUPERVISION = "NO_SOURCE_SUPERVISION"
    NOT_APPLICABLE = "NOT_APPLICABLE"


def _require(condition, message):
    if not condition:
        raise ValueError("MARS_SOURCE_" + message)


def _digest(data):
    return sha256(data).hexdigest()


def _hex(value):
    return isinstance(value, str) and len(value) == 64 and all(
        c in "0123456789abcdef" for c in value
    )


def _read(root: Path, rel: str, pin: str, size=None, *, limit=MAX_PACKET_BYTES):
    """Validate a caller-pinned relative file, not arbitrary archive code."""
    _require(_hex(pin), "MISSING_SHA256")
    p = Path(rel)
    _require(not p.is_absolute() and ".." not in p.parts, "UNSAFE_PATH")
    f = (root / p).resolve()
    _require(f.is_relative_to(root.resolve()), "UNSAFE_PATH")
    _require(f.is_file(), "PACKET_FILE")
    actual_size = f.stat().st_size
    _require(actual_size <= limit and (size is None or actual_size == size),
             "PACKET_SIZE")
    with f.open("rb") as stream:
        data = stream.read(actual_size + 1)
    _require(len(data) == actual_size and _digest(data) == pin, "CHECKSUM_MISMATCH")
    return data


def _manifest(root, pin):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            _require(key not in result, "MANIFEST_DUPLICATE_KEY")
            result[key] = value
        return result

    def finite_float(raw):
        value = float(raw)
        _require(math.isfinite(value), "MANIFEST_NONFINITE")
        return value

    def reject_constant(raw):
        raise ValueError("MARS_SOURCE_MANIFEST_NONFINITE")

    result = json.loads(
        _read(Path(root), "MANIFEST.json", pin, limit=MAX_MANIFEST_BYTES),
        object_pairs_hook=object_pairs, parse_float=finite_float,
        parse_constant=reject_constant,
    )
    _require(isinstance(result, dict), "MANIFEST_DOMAIN")
    return result


def _packet(root, rel, record):
    return _read(root, rel, record["sha256"], record["bytes"])


def _npz(data, fields):
    # Check member names and declared sizes before NumPy allocates any array.
    # NPZ members are NPY; validate header size, shape, dtype and exact extent.
    with zipfile.ZipFile(BytesIO(data)) as archive:
        members = archive.infolist()
        expected = {name + ".npy" for name in fields}
        _require(len(members) <= 32 and len(members) == len(expected) and
                 {m.filename for m in members} == expected and
                 sum(m.file_size for m in members) <= MAX_PACKET_BYTES, "NPZ_MEMBERS")
        for member in members:
            with archive.open(member) as f:
                version = np.lib.format.read_magic(f)
                _require(version in ((1, 0), (2, 0)), "NPY_VERSION")
                reader = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                          else np.lib.format.read_array_header_2_0)
                shape, _, dtype = reader(f)
                _require(not dtype.hasobject and dtype.fields is None and
                         dtype.itemsize > 0 and len(shape) <= 4 and
                         all(0 <= i <= MAX_PACKET_BYTES for i in shape) and
                         math.prod(shape) * dtype.itemsize == member.file_size - f.tell(),
                         "NPY_HEADER_EXTENT")
    # No pickled objects and no execution/import of code from the source pack.
    with np.load(BytesIO(data), allow_pickle=False) as z:
        _require(set(z.files) == set(fields) and len(z.files) == len(fields),
                 "PACKET_FIELDS")
        return {name: z[name] for name in fields}


def _int_array(a):
    return isinstance(a, np.ndarray) and a.dtype.kind in "iu"


def _float_array(a):
    return isinstance(a, np.ndarray) and a.dtype.kind == "f" and np.isfinite(a).all()


def _indices(a, extent, *, unique=False):
    _require(_int_array(a) and a.ndim == 1 and
             np.all((a >= 0) & (a < extent)), "INDEX_DOMAIN")
    if unique:
        _require(len(np.unique(a)) == len(a), "DUPLICATE_INDEX")
    return a.astype(np.int64)


def _readonly(a):
    a.setflags(write=False)
    return a


def _immutable_array(a):
    """A byte-backed array view whose writeability cannot be re-enabled.

    Keep raw packet dtype and shape, including scalar and empty arrays.
    Each new view has its own immutable backing bytes rather than a mutable
    alias to the loader's transient NPZ arrays.
    """
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def _scope_digest(tag, **fields):
    """Versioned domain separation for exact external packet addresses."""
    return _digest(json.dumps({"domain": tag, **fields}, sort_keys=True,
                              separators=(",", ":"), ensure_ascii=True).encode("utf-8"))


@dataclass(frozen=True)
class OccurrenceCoordinatePacket:
    """Original stored cell / quantized offset / exact escape rows.

    `cell` is authoritative even when the decoded coordinate falls on its
    upper boundary. Do not regenerate `cell` from the decoded XYZ.
    """
    cell: np.ndarray
    offset: np.ndarray
    bits: int
    escape_row: np.ndarray
    escape_xyz: np.ndarray
    material: bool

    @classmethod
    def from_verified(cls, packet, bits, *, material):
        return cls(*map(_immutable_array, (packet["cell"], packet["offset"])),
                   bits, *map(_immutable_array, (packet["escape_row"],
                                                 packet["escape_xyz"])),
                   material)

    def decode(self):
        return decode_occurrence_coordinates(
            self.cell, self.offset, self.bits, self.escape_row, self.escape_xyz,
            material=self.material)


@dataclass(frozen=True)
class MaterialAddressPacket:
    """Ordered material occurrence rows and ordered indexed face corners."""
    coordinates: OccurrenceCoordinatePacket
    faces: np.ndarray


@dataclass(frozen=True)
class ArticulationAddressPacket:
    """Actor-local raw graph: no ID or row remapping."""
    coordinates: OccurrenceCoordinatePacket
    parent: np.ndarray
    source_node_ids: np.ndarray
    role_candidate: np.ndarray


@dataclass(frozen=True)
class GAddressProvenance:
    """Independent shape-G addresses for M rows, including repairs.

    Original exact G lookup remains available even when a verified patch
    overrides it. Exactly one of exact_mask / patch_mask / missing_mask is
    true for every material row. Neither G features nor nearby G cells define
    the material address.
    """
    original_link: np.ndarray
    effective_link: np.ndarray
    patch_index: np.ndarray
    patch_cell: np.ndarray
    exact_mask: np.ndarray
    patch_mask: np.ndarray
    missing_mask: np.ndarray


@dataclass(frozen=True)
class LocalMotionPacket:
    """Original raw local affine deltas and exact source sampled scope.

    Reconstructing local deltas from global skin matrices is not generally
    possible (a finite singular parent affine may be valid here).
    """
    delta_local: np.ndarray
    reference_index: np.ndarray
    pose_ids: np.ndarray
    train_pose: np.ndarray
    held_pose: np.ndarray


@dataclass(frozen=True)
class SourceAddressBinding:
    """Exact hash-bound source address scope, not invented source face IDs.

    Hashes bind original packet bytes and manifest authority. Ordered face
    rows and corners are actor-local; raw vertex/face IDs are not embedded in
    M.npz and are not fabricated here.
    """
    source_vertex_pack_sha256: str
    material_packet_sha256: str
    articulation_packet_sha256: str
    G_packet_sha256: str
    G_patch_packet_sha256: str
    motion_packet_sha256: str
    W32_packet_sha256: str
    source_scope_sha256: str
    face_corner_scope_sha256: str
    pose_scope_sha256: str

    @classmethod
    def from_verified(cls, actor, rec, weight_rec, source_sha, weight_sha):
        packet = rec["files"]
        vertex = rec["vertex_pack_sha256"]
        m = packet["M.npz"]["sha256"]
        a = packet["A.npz"]["sha256"]
        g = packet["G_FLOAT.npz"]["sha256"]
        patch = packet["G_ADDRESS_PATCH.npz"]["sha256"]
        motion = packet["LOCAL_MOTION_QUALIFICATION.npz"]["sha256"]
        w = weight_rec["sha256"]
        common = dict(actor=actor, vertex=vertex, core_manifest=source_sha)
        face_scope = _scope_digest("MARS_FACE_CORNER_SCOPE_V1", **common, material=m)
        pose_scope = _scope_digest("MARS_POSE_SCOPE_V1", **common,
                                   graph=a, motion=motion)
        source_scope = _scope_digest("MARS_SOURCE_ADDRESS_SCOPE_V1", **common,
                                     weight_manifest=weight_sha, material=m,
                                     graph=a, G=g, G_patch=patch, motion=motion, W32=w)
        return cls(vertex, m, a, g, patch, motion, w, source_scope,
                   face_scope, pose_scope)


def decode_occurrence_coordinates(cell, offset, bits, escape_row, escape_xyz,
                                  *, material):
    """Decode cell-local offsets, keeping the stored *cell address* unchanged.

    Offset at the upper boundary may decode to its adjacent cell's edge.
    Do not re-floor the result to obtain an address. Articulation pivots may
    lie outside the normalized geometry box. Escapes are exact row overrides.
    """
    _require(type(bits) is int and bits in (8, 10), "OFFSET_BITS")
    _require(_int_array(cell) and cell.ndim == 2 and cell.shape[1] == 3 and
             _int_array(offset) and offset.shape == cell.shape and
             np.all((offset >= 0) & (offset <= 2**bits - 1)), "COORDINATE_PACKET")
    if material:
        _require(np.all((cell >= 0) & (cell < 64)), "MATERIAL_CELL_DOMAIN")
    else:
        # Signed, potentially exterior pivot coordinates. No clamp to G.
        _require(np.all((cell >= -2**31) & (cell < 2**31)), "GRAPH_CELL_DOMAIN")
    rows = _indices(escape_row, len(cell), unique=True)
    _require(_float_array(escape_xyz) and escape_xyz.shape == (len(rows), 3),
             "ESCAPE_DOMAIN")
    lo, hi = (-.5, .5) if material else (-2**31 / 64 - .5, 2**31 / 64 - .5)
    _require(np.all((escape_xyz >= lo) & (escape_xyz <= hi)),
             "MATERIAL_ESCAPE_RANGE" if material else "GRAPH_ESCAPE_RANGE")
    relative = (escape_xyz.astype(np.float64) + .5) * 64 - cell[rows].astype(np.float64)
    _require(np.all((relative >= -1e-6) & (relative <= 1 + 1e-6)),
             "ESCAPE_CELL_BINDING")
    xyz = (cell.astype(np.float64) +
           offset.astype(np.float64) / (2**bits - 1)) / 64 - .5
    xyz[rows] = escape_xyz
    return xyz


def _graph_order(parent):
    """Validate a rooted forest, independent of graph storage order."""
    _require(_int_array(parent) and parent.ndim == 1 and len(parent) > 0,
             "GRAPH_PARENT_DOMAIN")
    _require(np.all((parent >= -1) & (parent < len(parent))) and np.any(parent == -1),
             "GRAPH_PARENT_DOMAIN")
    p = parent.astype(np.int64)
    mark = np.zeros(len(p), dtype=np.uint8)
    order = []
    for row in range(len(p)):
        j = row
        path = []
        while j != -1 and mark[j] == 0:
            mark[j] = 1
            path.append(j)
            j = p[j]
        _require(j == -1 or mark[j] == 2, "GRAPH_PARENT_CYCLE")
        for k in reversed(path):
            mark[k] = 2
            order.append(k)
    return p, order


def decode_local_motion(delta_local, joints, parent):
    """Reconstruct sampled affine skin transforms in the source replay gauge.

    H_j=[I,p_j] is a replay reference, not the authored joint's frame. The
    local delta is L0^-1 L(t). Retain full affine scale/shear; do not force
    rotation matrices, infer legal DOF or claim arbitrary motion validity.
    """
    p, order = _graph_order(parent)
    j = len(p)
    _require(_float_array(joints) and joints.shape == (j, 3) and
             _float_array(delta_local) and delta_local.ndim == 4 and
             delta_local.shape[1:] == (j, 3, 4) and len(delta_local) > 0,
             "MOTION_DOMAIN")
    _require(len(delta_local) * j <= MAX_MOTION_JOINT_STATES, "MOTION_BUDGET")
    h = np.broadcast_to(np.eye(4), (j, 4, 4)).copy()
    h[:, :3, 3] = joints
    hi = h.copy()
    hi[:, :3, 3] *= -1
    local_ref = h.copy()
    children = np.flatnonzero(p >= 0)
    with np.errstate(over="ignore", invalid="ignore"):
        local_ref[children] = hi[p[children]] @ h[children]
    _require(np.isfinite(local_ref).all(), "NONFINITE_LOCAL_REFERENCE")
    d = np.broadcast_to(np.eye(4), (*delta_local.shape[:2], 4, 4)).copy()
    d[..., :3, :] = delta_local
    with np.errstate(over="ignore", invalid="ignore"):
        local = local_ref @ d
    _require(np.isfinite(local).all(), "NONFINITE_LOCAL_MOTION")
    global_pose = np.empty_like(local)
    with np.errstate(over="ignore", invalid="ignore"):
        for i in order:
            global_pose[:, i] = (local[:, i] if p[i] == -1
                                 else global_pose[:, p[i]] @ local[:, i])
            _require(np.isfinite(global_pose[:, i]).all(), "NONFINITE_GLOBAL_MOTION")
        skin = (global_pose @ hi)[..., :3, :]
    _require(np.isfinite(skin).all(), "NONFINITE_SKIN_MOTION")
    return skin


@dataclass(frozen=True)
class SourceWeights:
    """Exact source W32 CSR with graph-row pointers, normalized in float64."""
    ptr: np.ndarray
    joint: np.ndarray
    weight: np.ndarray
    raw_weight: np.ndarray  # verified original FP32 packet values
    joint_count: int

    @classmethod
    def from_w32(cls, count, joint, weight, *, vertex_count, joint_count):
        _require(type(vertex_count) is int and 0 < vertex_count <= MAX_VERTICES and
                 type(joint_count) is int and 0 < joint_count <= MAX_JOINTS, "WEIGHT_EXTENT")
        _require(_int_array(count) and count.shape == (vertex_count,) and
                 np.all((count >= 1) & (count <= joint_count)), "WEIGHT_COUNT_DOMAIN")
        ptr = np.r_[0, np.cumsum(count, dtype=np.int64)]
        j = _indices(joint, joint_count)
        _require(j.shape == (ptr[-1],) and weight.shape == j.shape and
                 weight.dtype == np.float32 and np.isfinite(weight).all() and
                 np.all(weight > 0), "WEIGHT_PACKET_DOMAIN")
        # Per-row sorted unique column pointers. No globally assumed K=4.
        repeated_row = np.repeat(np.arange(vertex_count), count.astype(np.int64))
        _require(np.all((np.diff(repeated_row) != 0) | (np.diff(j) > 0)),
                 "WEIGHT_DUPLICATE_OR_ORDER")
        w = weight.astype(np.float64)
        totals = np.add.reduceat(w, ptr[:-1])
        _require(np.all(np.isfinite(totals) & (np.abs(totals - 1.) <= 2e-6)),
                 "WEIGHT_SIMPLEX")
        w /= np.repeat(totals, count.astype(np.int64))
        return cls(_immutable_array(ptr), _immutable_array(j), _immutable_array(w),
                   _immutable_array(weight), joint_count)

    def dense(self):
        n = len(self.ptr) - 1
        _require(n * self.joint_count <= MAX_DENSE_WEIGHTS, "DENSE_WEIGHT_BUDGET")
        out = np.zeros((n, self.joint_count), dtype=np.float64)
        out[np.repeat(np.arange(n), np.diff(self.ptr)), self.joint] = self.weight
        return out

    def deform(self, xyz, transforms):
        n = len(self.ptr) - 1
        _require(_float_array(xyz) and xyz.shape == (n, 3) and
                 _float_array(transforms) and transforms.shape == (self.joint_count, 3, 4),
                 "SKIN_DOMAIN")
        # Chunk positive influence rows; no dense N×J staging.
        out = np.zeros((n, 3), dtype=np.float64)
        rows = np.repeat(np.arange(n), np.diff(self.ptr))
        for start in range(0, len(rows), 65536):
            stop = min(start + 65536, len(rows))
            sl = slice(start, stop)
            x = xyz[rows[sl]]
            t = transforms[self.joint[sl]]
            with np.errstate(over="ignore", invalid="ignore"):
                posed = np.einsum("nij,nj->ni", t[:, :, :3], x) + t[:, :, 3]
                _require(np.isfinite(posed).all(), "NONFINITE_SKIN_INFLUENCE")
                np.add.at(out, rows[sl], self.weight[sl, None] * posed)
        _require(np.isfinite(out).all(), "NONFINITE_DEFORMATION")
        return out


def _g_address_provenance(coords, material_cell, patch_index, patch_cell):
    _require(_int_array(coords) and coords.ndim == 2 and coords.shape[1] == 4 and
             np.all(coords[:, 0] == 0) and np.all((coords[:, 1:] >= 0) &
                                                (coords[:, 1:] < 64)), "G_COORDS")
    keys = coords[:, 1:].astype(np.int64) @ np.array([4096, 64, 1])
    _require(len(np.unique(keys)) == len(keys), "G_DUPLICATE_CELL")
    lookup = {int(k): i for i, k in enumerate(keys)}
    cell = material_cell.astype(np.int64) @ np.array([4096, 64, 1])
    result = np.array([lookup.get(int(k), -1) for k in cell], dtype=np.int64)
    ids = _indices(patch_index, len(cell), unique=True)
    _require(_int_array(patch_cell) and patch_cell.shape == ids.shape and
             np.all((patch_cell >= 0) & (patch_cell < 64**3)), "G_PATCH_DOMAIN")
    _require(all(int(k) in lookup for k in patch_cell), "G_PATCH_MISSING_TARGET")
    original = result.copy()
    patched = np.zeros(len(result), dtype=bool)
    patched[ids] = True
    result[ids] = [lookup[int(k)] for k in patch_cell]
    exact = (original >= 0) & ~patched
    missing = result < 0
    return GAddressProvenance(*map(_immutable_array, (
        original, result, patch_index, patch_cell, exact, patched, missing)))


def _g_links(coords, material_cell, patch_index, patch_cell):
    """Legacy effective-link helper; provenance is retained by the new loader."""
    return _g_address_provenance(coords, material_cell, patch_index,
                                 patch_cell).effective_link.copy()


def _face_points(xyz, faces, face_ids, barycentric):
    _require(_int_array(face_ids) and face_ids.ndim == 1 and
             np.all((face_ids >= 0) & (face_ids < len(faces))) and
             _float_array(barycentric) and barycentric.shape == (len(face_ids), 3) and
             np.all(barycentric >= 0) and
             np.allclose(barycentric.sum(1), 1., atol=1e-6, rtol=0),
             "P1_QUERY_DOMAIN")
    with np.errstate(over="ignore", invalid="ignore"):
        out = np.einsum("ni,nij->nj", barycentric, xyz[faces[face_ids]])
    _require(np.isfinite(out).all(), "NONFINITE_P1")
    return out


@dataclass(frozen=True)
class MarsSourceCoreV1:
    """Material occurrences + raw graph + pinned exact W; source use only.

    M occurrence/face addresses are actor-local ordered rows bound by the
    source vertex-pack hash. No unavailable raw material IDs are invented.
    """
    vertices: np.ndarray
    faces: np.ndarray
    joints: np.ndarray
    parent: np.ndarray
    source_node_ids: np.ndarray
    source_role_candidate: np.ndarray  # historical source role candidate, not verified A19
    W: SourceWeights
    G_coords: np.ndarray
    G_features: np.ndarray
    G_link: np.ndarray
    pose_transforms: np.ndarray
    pose_ids: np.ndarray
    reference_index: int
    train_pose: np.ndarray
    held_pose: np.ndarray
    source_actor_key: str
    source_manifest_sha256: str
    weight_manifest_sha256: str
    purpose: str = SOURCE_PURPOSE
    # Additive defaults preserve the historical dataclass constructor, but
    # verified loader results always populate these immutable packet views.
    M_packet: MaterialAddressPacket | None = None
    A_packet: ArticulationAddressPacket | None = None
    G_address: GAddressProvenance | None = None
    local_motion_packet: LocalMotionPacket | None = None
    source_binding: SourceAddressBinding | None = None

    @property
    def anatomical_role_candidate_mask(self):
        """Candidate coverage, not a verified sparse-anchor admission."""
        return self.source_role_candidate >= 0

    @property
    def G_link_mask(self):
        return self.G_link >= 0

    def require_source_scope(self, expected_sha256):
        _require(self.source_binding is not None and _hex(expected_sha256) and
                 self.source_binding.source_scope_sha256 == expected_sha256,
                 "SOURCE_SCOPE_BINDING")

    def require_face_corner_scope(self, expected_sha256):
        _require(self.source_binding is not None and _hex(expected_sha256) and
                 self.source_binding.face_corner_scope_sha256 == expected_sha256,
                 "FACE_CORNER_SCOPE_BINDING")

    def require_pose_scope(self, expected_sha256):
        _require(self.source_binding is not None and _hex(expected_sha256) and
                 self.source_binding.pose_scope_sha256 == expected_sha256,
                 "POSE_SCOPE_BINDING")

    def posed_vertices(self, pose_index, *, pose_scope_sha256=None):
        if pose_scope_sha256 is not None:
            self.require_pose_scope(pose_scope_sha256)
        _require(isinstance(pose_index, (int, np.integer)) and
                 0 <= pose_index < len(self.pose_ids), "POSE_INDEX")
        return self.W.deform(self.vertices, self.pose_transforms[pose_index])

    def surface_points(self, face_ids, barycentric, *, pose_index=None,
                       face_corner_scope_sha256=None, pose_scope_sha256=None):
        """P1 rest or posed query: deform each corner, then interpolate.

        Callers carrying source observation/control addresses may explicitly
        require their exact face/corner and pose scope. Historical queries
        without supplied scope keep their existing behavior.
        """
        if face_corner_scope_sha256 is not None:
            self.require_face_corner_scope(face_corner_scope_sha256)
        if pose_scope_sha256 is not None:
            self.require_pose_scope(pose_scope_sha256)
        x = self.vertices if pose_index is None else self.posed_vertices(pose_index)
        return _face_points(x, self.faces, face_ids, barycentric)


def load_mars_source_core_v1(core_root, weight_root, actor, *,
                             source_manifest_sha256, weight_manifest_sha256,
                             purpose):
    """Read an explicitly requested source replay; no training admission.

    Both manifest SHA256 trust anchors are externally supplied. W32 bytes
    must be bound to this exact M/A packet AND core manifest. Extra legacy
    files (including approximate R and fitted codec) are not consumed.
    """
    _require(purpose == SOURCE_PURPOSE, "PURPOSE_HOLD")
    _require(isinstance(actor, str) and actor not in ("", ".", "..") and
             Path(actor).name == actor and "/" not in actor and "\\" not in actor,
             "ACTOR_ADDRESS")
    root, wr = Path(core_root), Path(weight_root)
    cm = _manifest(root, source_manifest_sha256)
    wm = _manifest(wr, weight_manifest_sha256)
    _require(cm.get("representation") == SOURCE_SCHEMA and cm.get("source_only") is True
             and cm.get("admission") is False and cm.get("legal_control_claim") is False,
             "CORE_SCHEMA")
    _require(wm.get("schema") == WEIGHT_SCHEMA and
             wm.get("core_manifest_sha256") == source_manifest_sha256 and
             wm.get("training_admission") is False and wm.get("teacher_admission") is False,
             "WEIGHT_MANIFEST_BINDING")
    _require(actor in cm["actors"] and actor in wm["actors"], "UNKNOWN_ACTOR")
    rec, wrec = cm["actors"][actor], wm["actors"][actor]
    n, j = rec["native"], rec["joints"]
    _require(type(n) is int and 0 < n <= MAX_VERTICES and
             type(j) is int and 0 < j <= MAX_JOINTS and
             wrec["N"] == n and wrec["J"] == j and
             rec["vertex_pack_sha256"] == wrec["source_vertex_sha256"] and
             _hex(rec["vertex_pack_sha256"]), "SOURCE_DOMAIN_BINDING")
    path = "actors/" + actor + "/"
    def read_packet(name, fields):
        return _npz(_packet(root, path + name, rec["files"][name]), fields)
    for name in ("M.npz", "A.npz"):
        _require(wrec["core_binding"].get(name) == rec["files"][name]["sha256"],
                 "WEIGHT_DOMAIN_BINDING")
    m = read_packet("M.npz", ("cell","offset","escape_row","escape_xyz","faces"))
    a = read_packet("A.npz", ("bits","cell","offset","escape_row","escape_xyz",
                              "parent","role","source_node_ids"))
    x = decode_occurrence_coordinates(m["cell"], m["offset"], rec["M_bits"],
                                      m["escape_row"], m["escape_xyz"], material=True)
    _require(a["bits"].shape == () and _int_array(a["bits"]) and
             int(a["bits"]) == rec["A_bits"], "GRAPH_BITS")
    joints = decode_occurrence_coordinates(a["cell"], a["offset"], int(a["bits"]),
                                           a["escape_row"], a["escape_xyz"], material=False)
    _require(x.shape == (n, 3) and joints.shape == (j, 3), "SOURCE_EXTENT")
    faces = m["faces"]
    _require(_int_array(faces) and faces.ndim == 2 and faces.shape[1] == 3 and
             np.all((faces >= 0) & (faces < n)), "FACE_DOMAIN")
    # Keep ordered triangles, including legitimate coincident/duplicate XYZ.
    faces = faces.astype(np.int64)
    parent, _ = _graph_order(a["parent"])
    node_ids = a["source_node_ids"]
    roles = a["role"]
    _require(parent.shape == (j,) and _int_array(node_ids) and node_ids.shape == (j,) and
             np.all(node_ids >= 0) and len(np.unique(node_ids)) == j and
             _int_array(roles) and roles.shape == (j,) and
             np.all((roles >= -1) & (roles < 19)), "GRAPH_METADATA_DOMAIN")
    g = read_packet("G_FLOAT.npz", ("coords","feats"))
    coords, feats = g["coords"], g["feats"]
    _require(coords.shape == (rec["G_count"], 4) and _float_array(feats) and
             feats.shape == (rec["G_count"], 32), "G_EXTENT")
    patch = read_packet("G_ADDRESS_PATCH.npz", ("index","G_cell"))
    g_address = _g_address_provenance(coords, m["cell"], patch["index"],
                                     patch["G_cell"])
    links = g_address.effective_link
    weight_rec = wrec["variants"]["W32"]
    w = _npz(_packet(wr, weight_rec["file"], weight_rec), ("count","joint","weight"))
    W = SourceWeights.from_w32(w["count"], w["joint"], w["weight"],
                               vertex_count=n, joint_count=j)
    l = read_packet("LOCAL_MOTION_QUALIFICATION.npz",
                    ("delta_local","reference_index","pose_ids","train_pose","held_pose"))
    poses = l["pose_ids"]
    count = rec["motion_states"]
    _require(poses.shape == (count,) and poses.dtype.kind == "U" and
             len(np.unique(poses)) == count and l["delta_local"].dtype == np.float32 and
             l["delta_local"].shape[0] == count and l["reference_index"].shape == () and
             _int_array(l["reference_index"]), "POSE_METADATA_DOMAIN")
    ref = int(l["reference_index"])
    train = _indices(l["train_pose"], count, unique=True)
    held = _indices(l["held_pose"], count, unique=True)
    _require(0 <= ref < count and not np.intersect1d(train, held).size,
             "POSE_SPLIT_DOMAIN")
    motion = decode_local_motion(l["delta_local"], joints, parent)
    _require(np.max(np.abs(motion[ref] - np.eye(4)[:3])) < 1e-12, "REFERENCE_MOTION")
    return MarsSourceCoreV1(
        *map(_immutable_array, (x, faces, joints, parent, node_ids, roles)),
        W, _immutable_array(coords), _immutable_array(feats), links,
        _immutable_array(motion), _immutable_array(poses), ref,
        _immutable_array(train), _immutable_array(held), actor,
        source_manifest_sha256, weight_manifest_sha256,
        M_packet=MaterialAddressPacket(
            OccurrenceCoordinatePacket.from_verified(m, rec["M_bits"], material=True),
            _immutable_array(m["faces"])),
        A_packet=ArticulationAddressPacket(
            OccurrenceCoordinatePacket.from_verified(a, int(a["bits"]), material=False),
            *map(_immutable_array, (a["parent"], a["source_node_ids"], a["role"]))),
        G_address=g_address,
        local_motion_packet=LocalMotionPacket(*map(_immutable_array, (
            l["delta_local"], l["reference_index"], l["pose_ids"],
            l["train_pose"], l["held_pose"]))),
        source_binding=SourceAddressBinding.from_verified(
            actor, rec, weight_rec, source_manifest_sha256, weight_manifest_sha256),
    )


@dataclass(frozen=True)
class SourceSLRCandidate:
    """Optional reviewed occurrence-role candidates, not removal/hidden-body truth."""
    face_index: np.ndarray
    surface_role: np.ndarray
    source_face_id: np.ndarray
    face_count: int

    def at_faces(self, face_ids):
        q = _indices(face_ids, self.face_count)
        idx = np.searchsorted(self.face_index, q)
        valid = idx < len(self.face_index)
        pos = np.flatnonzero(valid)
        valid[pos] = self.face_index[idx[pos]] == q[pos]
        roles = np.zeros(q.shape, dtype=np.uint8)
        roles[valid] = self.surface_role[idx[valid]]
        # A masked-out zero is not anatomy, absence or an unknown class.
        return roles, valid


def load_optional_slr_candidate_v1(core_root, actor, source, *, evidence_manifest_sha256):
    """Independent source evidence pin; not mandatory to decode M/A/G/W."""
    _require(isinstance(source, MarsSourceCoreV1) and source.purpose == SOURCE_PURPOSE and
             isinstance(actor, str) and Path(actor).name == actor and actor not in ("", ".", "..")
             and "/" not in actor and "\\" not in actor, "SLR_SOURCE_DOMAIN")
    root = Path(core_root) / "evidence"
    manifest = _manifest(root, evidence_manifest_sha256)
    _require(actor == source.source_actor_key and
             manifest["core_manifest_sha"] == source.source_manifest_sha256 and
             manifest["semantic_role_names"] == ["anatomy","garment","hair","accessory"],
             "EVIDENCE_MANIFEST_BINDING")
    record = manifest["actors"][actor]
    b = _read(root, actor + "/SLR_CANDIDATE.npz", record["files"]["SLR_CANDIDATE.npz"])
    z = _npz(b, ("face_index","surface_role","source_face_id"))
    rows = _indices(z["face_index"], len(source.faces), unique=True)
    _require(_int_array(z["source_face_id"]) and z["source_face_id"].shape == rows.shape and
             np.all(z["source_face_id"] >= 0) and
             _int_array(z["surface_role"]) and z["surface_role"].shape == rows.shape and
             np.all((z["surface_role"] >= 0) & (z["surface_role"] < 4)) and
             np.all(np.diff(rows) > 0), "SLR_CANDIDATE_DOMAIN")
    return SourceSLRCandidate(_readonly(rows), _readonly(z["surface_role"]),
                              _readonly(z["source_face_id"]), len(source.faces))
