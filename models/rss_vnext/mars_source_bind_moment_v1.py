"""Opt-in source-only first-moment extension of MARS reference-relative replay.

The legacy MARS H gauge shares one reference point m across all W carriers.
Authored source IBM slots can instead have distinct reference points q_j:
u_j = sum_slots_at_j w_s (q_s-m); sum_j u_j=0.
Then add sum_{j != anchor}(D_j.linear-D_anchor.linear) @ u_j to legacy LBS.

Raw source occurrence, graph, W32, pose and frame authority are never changed.
Moments are already weighted; do not multiply by W again. This sidecar does
not decode a raw asset, infer skin, define controls, or grant any admission.
Authored-bind direct is the existing separate typed source operator; do not
apply this extension to that operator (double correction).
"""
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
import numpy as np

from .mars_source_core_v1 import (
    MarsSourceCoreV1, SOURCE_PURPOSE, _hex, _manifest, _read, _npz,
    _immutable_array, _scope_digest, _face_points, MAX_PACKET_BYTES,
)
from .mars_authored_frame_evidence_v1 import (
    SourceAuthoredFrameEvidenceV1, PURPOSE as FRAME_PURPOSE,
)
from .mars_typed_source_operator_v1 import MarsTypedSourceOperatorV1

SCHEMA = "MARS_SOURCE_BIND_MOMENT_V1"
PURPOSE = "SOURCE_BIND_MOMENT_READBACK_ONLY"
SKINNED, RIGID_NODE = 1, 2
MAX_MOMENT_SLOTS = 8_000_000
_CONSTRUCTION_TOKEN = object()
_FIELDS = ("material_mode", "rigid_owner_graph_row", "anchor_slot",
           "nonanchor_slot", "moment_code", "moment_scale")
_BINDING_KEYS = (
    "source_manifest_sha256", "weight_manifest_sha256",
    "source_scope_sha256", "face_corner_scope_sha256", "pose_scope_sha256",
    "material_packet_sha256", "articulation_packet_sha256", "W32_packet_sha256",
    "motion_packet_sha256", "authored_evidence_manifest_sha256",
    "authored_frame_sidecar_sha256", "authored_channel_sidecar_sha256",
    "raw_source_pins_sha256",
)

class BindReplayMode(str, Enum):
    MARS_REFERENCE_RELATIVE_PLUS_MOMENT = "MARS_REFERENCE_RELATIVE_PLUS_MOMENT"
    AUTHORED_BIND_DIRECT = "AUTHORED_BIND_DIRECT"

def _need(ok, reason):
    if not ok:
        raise ValueError("MARS_BIND_MOMENT_" + reason)

def _scope(expected, actual, reason):
    _need(_hex(expected) and expected == actual, reason)

def _sint(x, shape):
    return isinstance(x, np.ndarray) and x.dtype.kind == "i" and x.shape == shape

def _raw_source_pin_scope(frame):
    # Canonical immutable pin list from the validated authored frame owner.
    return _scope_digest("MARS_BIND_MOMENT_RAW_SOURCE_PINS_V1",
                         pins=[list(p) for p in frame.raw_source_pins])

def source_bind_moment_binding_v1(source, authored_frame):
    """Exact existing source and authored-evidence scopes, no inferred identity."""
    _need(isinstance(source, MarsSourceCoreV1) and source.purpose == SOURCE_PURPOSE
          and source.source_binding is not None and source.M_packet is not None
          and source.A_packet is not None and source.local_motion_packet is not None,
          "SOURCE_HOLD")
    _need(isinstance(authored_frame, SourceAuthoredFrameEvidenceV1) and
          authored_frame.purpose == FRAME_PURPOSE, "AUTHORED_FRAME_HOLD")
    b = source.source_binding
    authored_frame.require_source_scope(b.source_scope_sha256, b.pose_scope_sha256)
    _scope(authored_frame.source_manifest_sha256, source.source_manifest_sha256,
           "AUTHORED_SOURCE_MANIFEST")
    d = dict(source_manifest_sha256=source.source_manifest_sha256,
             weight_manifest_sha256=source.weight_manifest_sha256,
             source_scope_sha256=b.source_scope_sha256,
             face_corner_scope_sha256=b.face_corner_scope_sha256,
             pose_scope_sha256=b.pose_scope_sha256,
             material_packet_sha256=b.material_packet_sha256,
             articulation_packet_sha256=b.articulation_packet_sha256,
             W32_packet_sha256=b.W32_packet_sha256,
             motion_packet_sha256=b.motion_packet_sha256,
             authored_evidence_manifest_sha256=authored_frame.evidence_manifest_sha256,
             authored_frame_sidecar_sha256=authored_frame.frame_sidecar_sha256,
             authored_channel_sidecar_sha256=authored_frame.channel_sidecar_sha256,
             raw_source_pins_sha256=_raw_source_pin_scope(authored_frame))
    _need(all(_hex(x) for x in d.values()), "BINDING_DOMAIN")
    return d

def source_bind_moment_addresses_v1(source, material_mode, rigid_owner_graph_row):
    """Canonical W-CSR slot addresses; rigid validity is checked, never invented.

    The anchor is the largest *existing* W32 weight, ties by minimum actual
    source native node ID. Nonanchor slots are all remaining positive source
    W32 columns of skinned occurrences, in original CSR order. This includes
    exact-zero moment entries, not missing supervision. A typed rigid row can
    use this V1 extension only if its historical W32 row is already exactly
    one-hot on the verified owner. W-absent mixed sources use the typed direct
    source operator instead.
    """
    _need(isinstance(source, MarsSourceCoreV1) and source.purpose == SOURCE_PURPOSE
          and source.source_binding is not None, "SOURCE_HOLD")
    n, j = len(source.vertices), len(source.joints)
    w = source.W
    _need(isinstance(material_mode, np.ndarray) and material_mode.dtype == np.uint8
          and material_mode.shape == (n,)
          and np.all((material_mode == SKINNED) | (material_mode == RIGID_NODE)),
          "MATERIAL_MODE_HOLD")
    _need(_sint(rigid_owner_graph_row, (n,)), "RIGID_OWNER_DOMAIN")
    skin = material_mode == SKINNED
    rigid = ~skin
    _need(np.all(rigid_owner_graph_row[skin] == -1) and
          np.all((rigid_owner_graph_row[rigid] >= 0) &
                 (rigid_owner_graph_row[rigid] < j)), "RIGID_OWNER_DOMAIN")
    count = np.diff(w.ptr)
    _need(w.ptr.shape == (n+1,) and w.ptr[0] == 0 and np.all(count > 0) and
          int(w.ptr[-1]) == len(w.joint) == len(w.weight) == len(w.raw_weight),
          "W32_HOLD")
    _need(len(w.joint) <= MAX_MOMENT_SLOTS, "SLOT_BUDGET")
    _need(len(np.unique(source.source_node_ids)) == j, "NATIVE_GRAPH_ADDRESS")
    rid = np.flatnonzero(rigid)
    rid_slot = w.ptr[rid]
    _need(np.all(count[rid] == 1) and np.all(w.joint[rid_slot] == rigid_owner_graph_row[rid])
          and np.all(w.weight[rid_slot] == 1.) and np.all(w.raw_weight[rid_slot] == 1.),
          "RIGID_NOT_EXACT_LEGACY_OWNER_HOLD")
    anchor = np.full(n, -1, dtype=np.int64)
    # One slot per row (size N), no dense [N,J] allocation. Deterministically
    # resolve ties from verified actor-local raw native node identity.
    for row in np.flatnonzero(skin):
        lo, hi = map(int, w.ptr[row:row+2])
        v = w.raw_weight[lo:hi]
        ties = np.flatnonzero(v == v.max()) + lo
        anchor[row] = ties[np.argmin(source.source_node_ids[w.joint[ties]])]
    rows = np.repeat(np.arange(n, dtype=np.int64), count)
    keep = skin[rows]
    keep[anchor[skin]] = False
    slots = np.flatnonzero(keep).astype(np.int64)
    return _immutable_array(anchor), _immutable_array(slots)

@dataclass(frozen=True)
class SourceBindMomentBindingV1:
    source_scope_sha256: str
    face_corner_scope_sha256: str
    pose_scope_sha256: str
    moment_manifest_sha256: str
    moment_packet_sha256: str
    source_qualification_receipt_sha256: str
    moment_scope_sha256: str

class SourceBindMomentV1:
    """Immutable authenticated reference-relative owner, source only.

    The declared quantized MARS reference geometry and approximate local
    pose reconstruction remain the existing source core. The correction is
    additive in that gauge; it is not a promise of raw exactness beyond the
    independent verified source receipt / codec precision.
    """
    __slots__ = ("_source", "_mode", "_owner", "_anchor", "_slots", "_code",
                 "_scale", "_moment", "_rows", "_carrier", "_anchor_carrier",
                 "_binding", "_encoding", "_locked")
    def __setattr__(self, name, value):
        if getattr(self, "_locked", False):
            raise AttributeError("MARS_BIND_MOMENT_IMMUTABLE")
        object.__setattr__(self, name, value)

    def __init__(self, source, q, decoded, rows, binding, encoding, *, token=None):
        _need(token is _CONSTRUCTION_TOKEN, "UNVERIFIED_CONSTRUCTION")
        self._source = source
        self._mode, self._owner, self._anchor, self._slots = map(_immutable_array,
            (q["material_mode"], q["rigid_owner_graph_row"], q["anchor_slot"], q["nonanchor_slot"]))
        self._code = _immutable_array(q["moment_code"])
        self._scale = _immutable_array(q["moment_scale"])
        self._moment = _immutable_array(decoded)
        self._rows = _immutable_array(rows)
        self._carrier = _immutable_array(source.W.joint[self._slots])
        self._anchor_carrier = _immutable_array(source.W.joint[self._anchor[self._rows]])
        self._binding, self._encoding = binding, encoding
        self._locked = True

    @property
    def source_binding(self): return self._binding
    @property
    def purpose(self): return PURPOSE
    @property
    def encoding(self): return self._encoding
    @property
    def pose_count(self): return len(self._source.pose_ids)
    @property
    def material_mode(self): return self._mode
    @property
    def rigid_owner_graph_row(self): return self._owner
    @property
    def anchor_slot(self): return self._anchor
    @property
    def nonanchor_slot(self): return self._slots
    @property
    def moment_code(self): return self._code
    @property
    def moment_scale(self): return self._scale
    @property
    def material_rows(self): return self._rows
    @property
    def carrier_graph_rows(self): return self._carrier
    @property
    def anchor_graph_rows(self): return self._anchor_carrier
    @property
    def nonanchor_moment(self): return self._moment
    @property
    def teacher_admission(self): return False
    @property
    def training_admission(self): return False
    @property
    def production_admission(self): return False
    @property
    def image_inference_admission(self): return False

    def require_scope(self, *, moment_scope_sha256, pose_scope_sha256):
        _scope(moment_scope_sha256, self._binding.moment_scope_sha256, "MOMENT_SCOPE")
        _scope(pose_scope_sha256, self._binding.pose_scope_sha256, "POSE_SCOPE")

    def posed_vertices(self, pose_index, *, moment_scope_sha256, pose_scope_sha256):
        self.require_scope(moment_scope_sha256=moment_scope_sha256,
                           pose_scope_sha256=pose_scope_sha256)
        s = self._source
        _need(isinstance(pose_index, (int, np.integer)) and
              not isinstance(pose_index, (bool, np.bool_)) and
              0 <= pose_index < len(s.pose_ids), "POSE_INDEX")
        # The base retains historical W32. Rigid rows are explicitly owner
        # transport after validating exact historical onehot equality.
        D = s.pose_transforms[pose_index]
        out = s.W.deform(s.vertices, D)
        rigid = np.flatnonzero(self._mode == RIGID_NODE)
        for lo in range(0, len(rigid), 65536):
            rr = rigid[lo:lo+65536]
            t = D[self._owner[rr]]
            with np.errstate(over="ignore", invalid="ignore"):
                y = np.einsum("nij,nj->ni", t[:, :, :3], s.vertices[rr]) + t[:, :, 3]
            _need(np.isfinite(y).all(), "NONFINITE_RIGID")
            out[rr] = y
        for lo in range(0, len(self._rows), 65536):
            sl = slice(lo, lo+65536)
            with np.errstate(over="ignore", invalid="ignore"):
                delta = D[self._carrier[sl], :, :3] - D[self._anchor_carrier[sl], :, :3]
                v = np.einsum("nij,nj->ni", delta, self._moment[sl])
                _need(np.isfinite(v).all(), "NONFINITE_MOMENT_DEFORMATION")
                np.add.at(out, self._rows[sl], v)
        _need(np.isfinite(out).all(), "NONFINITE_DEFORMATION")
        return out

    def surface_points(self, face_ids, barycentric, *, pose_index,
                       moment_scope_sha256, pose_scope_sha256, face_corner_scope_sha256):
        _scope(face_corner_scope_sha256, self._binding.face_corner_scope_sha256,
               "FACE_CORNER_SCOPE")
        x = self.posed_vertices(pose_index, moment_scope_sha256=moment_scope_sha256,
                                pose_scope_sha256=pose_scope_sha256)
        return _face_points(x, self._source.faces, face_ids, barycentric)

def load_source_bind_moment_v1(root, source, authored_frame, *,
                               moment_manifest_sha256, purpose):
    """Load separately pinned sidecar; no automatic fallback or scope repair.

    The caller trusts a source qualification receipt that derived moments from
    actual raw slots. The loader validates addresses, encoding and binding,
    not raw asset acquisition or empirical qualification.
    """
    _need(purpose == PURPOSE, "PURPOSE_HOLD")
    expected = source_bind_moment_binding_v1(source, authored_frame)
    actor = source.source_actor_key
    _need(type(actor) is str and 0 < len(actor) <= 256 and Path(actor).name == actor
          and actor not in (".", "..") and "/" not in actor and "\\" not in actor,
          "ACTOR_KEY")
    m = _manifest(Path(root), moment_manifest_sha256)
    _need(set(m) == {"schema", "purpose", "actors"} and m["schema"] == SCHEMA
          and m["purpose"] == PURPOSE and isinstance(m["actors"], dict)
          and actor in m["actors"], "MANIFEST_DOMAIN")
    r = m["actors"][actor]
    _need(isinstance(r, dict) and set(r) == {"binding", "encoding",
          "source_qualification_receipt_sha256", "packet"}, "RECORD_DOMAIN")
    _need(isinstance(r["binding"], dict) and set(r["binding"]) == set(_BINDING_KEYS)
          and r["binding"] == expected, "SOURCE_BINDING")
    receipt = r["source_qualification_receipt_sha256"]
    _need(_hex(receipt), "SOURCE_QUALIFICATION_RECEIPT")
    enc = r["encoding"]
    _need(enc in ("F64", "INT16", "INT8"), "ENCODING")
    p = r["packet"]
    _need(isinstance(p, dict) and set(p) == {"sha256", "bytes"} and
          _hex(p["sha256"]) and type(p["bytes"]) is int and 0 < p["bytes"] <= MAX_PACKET_BYTES,
          "PACKET_RECORD")
    data = _read(Path(root), actor + "/BIND_MOMENT.npz", p["sha256"], p["bytes"])
    q = _npz(data, _FIELDS)
    n = len(source.vertices)
    anchor, slots = source_bind_moment_addresses_v1(
        source, q["material_mode"], q["rigid_owner_graph_row"])
    _need(_sint(q["anchor_slot"], (n,)) and np.array_equal(q["anchor_slot"], anchor)
          and _sint(q["nonanchor_slot"], (len(slots),))
          and np.array_equal(q["nonanchor_slot"], slots), "CSR_ADDRESS")
    code, scale = q["moment_code"], q["moment_scale"]
    dtypes = {"F64": np.dtype("float64"), "INT16": np.dtype("int16"), "INT8": np.dtype("int8")}
    _need(code.dtype == dtypes[enc] and code.shape == (len(slots), 3)
          and scale.dtype == np.float64 and scale.shape == ()
          and np.isfinite(scale) and scale > 0, "MOMENT_ENCODING")
    if enc == "F64":
        _need(float(scale) == 1. and np.isfinite(code).all(), "F64_DOMAIN")
        decoded = code
    else:
        top = 32767 if enc == "INT16" else 127
        _need(np.all(code >= -top) and np.all(code <= top), "QUANTIZED_DOMAIN")
        with np.errstate(over="ignore", invalid="ignore"):
            decoded = code.astype(np.float64) / top * float(scale)
    _need(np.isfinite(decoded).all(), "MOMENT_NONFINITE")
    rows = np.searchsorted(source.W.ptr[1:], slots, side="right")
    # Explicit finite zero-sum reconstruction: the omitted anchor is exactly
    # the negative sum of this row's nonanchor moments. Not a hard K.
    accum = np.zeros((n, 3), np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(accum, rows, decoded)
    _need(np.isfinite(accum).all(), "ANCHOR_NONFINITE")
    b = source.source_binding
    moment_scope = _scope_digest("MARS_SOURCE_BIND_MOMENT_SCOPE_V1", actor=actor,
        source=b.source_scope_sha256, pose=b.pose_scope_sha256, face=b.face_corner_scope_sha256,
        frame=authored_frame.frame_sidecar_sha256, manifest=moment_manifest_sha256,
        packet=p["sha256"], qualification=receipt, encoding=enc)
    binding = SourceBindMomentBindingV1(b.source_scope_sha256, b.face_corner_scope_sha256,
        b.pose_scope_sha256, moment_manifest_sha256, p["sha256"], receipt, moment_scope)
    return SourceBindMomentV1(source, q, decoded, rows, binding, enc, token=_CONSTRUCTION_TOKEN)

def _select_operator(mode, moment, authored_direct):
    _need(mode in (BindReplayMode.MARS_REFERENCE_RELATIVE_PLUS_MOMENT,
                  BindReplayMode.AUTHORED_BIND_DIRECT), "REPLAY_MODE")
    if mode == BindReplayMode.MARS_REFERENCE_RELATIVE_PLUS_MOMENT:
        _need(isinstance(moment, SourceBindMomentV1) and authored_direct is None,
              "EXACTLY_ONE_REFERENCE_MOMENT_OWNER")
        return moment
    _need(moment is None and isinstance(authored_direct, MarsTypedSourceOperatorV1),
          "EXACTLY_ONE_AUTHORED_DIRECT_OWNER")
    return authored_direct

def source_bind_pose_v1(*, mode, pose_index, pose_scope_sha256, moment=None,
                        authored_direct=None, moment_scope_sha256=None,
                        frame=None, frame_scope_sha256=None):
    """Explicit disjoint operators; no double application or frame inference."""
    owner = _select_operator(mode, moment, authored_direct)
    if mode == BindReplayMode.MARS_REFERENCE_RELATIVE_PLUS_MOMENT:
        _need(frame is None and frame_scope_sha256 is None, "REFERENCE_FRAME_OVERRIDE_HOLD")
        return owner.posed_vertices(pose_index, moment_scope_sha256=moment_scope_sha256,
                                     pose_scope_sha256=pose_scope_sha256)
    _need(moment_scope_sha256 is None and frame in ("source", "historical", "mars") and
          _hex(frame_scope_sha256) and _hex(pose_scope_sha256), "DIRECT_SCOPE_HOLD")
    return owner.posed_vertices(pose_index, frame=frame, pose_scope_sha256=pose_scope_sha256,
                                 frame_scope_sha256=frame_scope_sha256)

def source_bind_surface_v1(face_ids, barycentric, *, mode, pose_index,
                           face_corner_scope_sha256, pose_scope_sha256, moment=None,
                           authored_direct=None, moment_scope_sha256=None,
                           frame=None, frame_scope_sha256=None):
    """P1 dispatch preserves each owner’s exact ordered corner scope."""
    owner = _select_operator(mode, moment, authored_direct)
    if mode == BindReplayMode.MARS_REFERENCE_RELATIVE_PLUS_MOMENT:
        _need(frame is None and frame_scope_sha256 is None, "REFERENCE_FRAME_OVERRIDE_HOLD")
        return owner.surface_points(face_ids, barycentric, pose_index=pose_index,
            moment_scope_sha256=moment_scope_sha256, pose_scope_sha256=pose_scope_sha256,
            face_corner_scope_sha256=face_corner_scope_sha256)
    _need(moment_scope_sha256 is None and frame in ("source", "historical", "mars") and
          _hex(frame_scope_sha256) and _hex(pose_scope_sha256) and
          _hex(face_corner_scope_sha256), "DIRECT_SCOPE_HOLD")
    return owner.surface_points(face_ids, barycentric, pose_index=pose_index, frame=frame,
        pose_scope_sha256=pose_scope_sha256, face_corner_scope_sha256=face_corner_scope_sha256,
        frame_scope_sha256=frame_scope_sha256)
