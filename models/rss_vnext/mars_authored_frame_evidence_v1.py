"""Opt-in authenticated historical authored frame evidence, not a control API.

Exact source-native default/selected affine frames, full node forest, original
skin-scoped inverse bind palettes and observed channel/accessor inventory.
The historical source-to-MARS similarity is evidence, not a new coordinate
view or a replacement for A or the replay gauge H. Actual animation key values
and independent legal control semantics are absent from these sidecars.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from io import BytesIO
import zipfile
from types import MappingProxyType
import numpy as np

from .mars_source_core_v1 import (
    MarsSourceCoreV1, SOURCE_PURPOSE, _hex, _manifest, _read, _npz,
    _graph_order, _immutable_array,
)
from .mars_source_bundle_writer_v1 import _strict_json

PURPOSE = "SOURCE_AUTHORED_FRAME_EVIDENCE_READBACK_ONLY"
MAX_NATIVE_NODES = 32768
MAX_CHANNELS = 65536
MAX_FRAME_BYTES = 32 * 1024**2
MAX_FRAME_DECOMPRESSED_BYTES = 64 * 1024**2
MAX_CHANNEL_BYTES = 8 * 1024**2
_TOL = 1e-8
_FRAME_KIND = "ACTUAL_SOURCE_AUTHORED_REFERENCE_AFFINE"
_AUTHORITY = "SOURCE_ANIMATION_CHANNELS_ONLY_NO_LIMIT_OR_IK_INFERENCE"
_ARRAY_FIELDS = (
    "native_node_ids", "native_node_names", "native_parent_ids",
    "source_joint_node_ids", "retained_joint_parent", "native_default_local",
    "native_default_world", "native_reference_local", "native_reference_world",
    "native_default_param_present", "native_default_rotation_xyzw",
    "native_default_translation", "native_default_scale", "source_to_mars_similarity",
    "canonical_reference_world_frames_all_nodes", "canonical_reference_world_frames_retained",
    "canonical_reference_graph_local_frames", "native_intermediate_path_ptr",
    "native_intermediate_path_nodes", "original_ibm_skin_ptr", "original_ibm_palette_node_ids",
    "original_ibm_matrices", "original_ibm_explicit", "reference_index", "pose_ids",
    "train_pose", "held_pose", "source_sample_clips", "source_sample_time_mask", "source_sample_times",
)
_RECORD_FIELDS = {
    "actor", "raw_source_pins", "frame_kind", "canonical_transform",
    "both_glTF_default_and_selected_reference_saved", "exact_semantic_control_provenance",
    "ref_index", "ref_id", "ref_clip", "ref_time", "sample_states", "validated_joint_nodes",
    "total_native_nodes", "intermediate_joint_edges", "intermediate_native_node_addresses",
    "native_nonjoint_animated_nodes", "channel_counts", "nonjoint_target_channel_counts",
    "cfx", "validation", "channel_records", "sidecar_sha256",
}
_CHANNEL_FIELDS = {
    "clip", "clip_name", "native_target_node", "retained_joint_row", "path",
    "sampler", "time_accessor", "value_accessor", "interpolation", "keys", "span",
}


def _need(ok, reason):
    if not ok:
        raise ValueError("MARS_AUTHORED_FRAME_" + reason)


def _integer(a, shape, lo=-1, hi=2**63-1):
    _need(a.shape == shape and a.dtype.kind in "iu" and
          np.all(a >= lo) and np.all(a <= hi), "INTEGER_DOMAIN")
    return a.astype(np.int64, copy=False)


def _float(a, shape):
    _need(a.shape == shape and a.dtype.kind == "f" and np.isfinite(a).all(), "FLOAT_DOMAIN")
    with np.errstate(over="ignore", invalid="ignore"):
        v = a.astype(np.float64, copy=False)
    _need(np.isfinite(v).all(), "FLOAT_DOMAIN")
    return v


def _array_bool(a, shape):
    _need(a.shape == shape and a.dtype == bool, "BOOL_DOMAIN")
    return a


def _text(x, max_len=512, nonempty=False):
    return type(x) is str and len(x) <= max_len and (not nonempty or bool(x))


def _uint(x, max_value=2**63-1):
    return type(x) is int and 0 <= x <= max_value


def _number(x):
    # JSON integers may exceed representable finite float. Reject before cast.
    return type(x) in (float, int) and abs(x) <= np.finfo(np.float64).max and np.isfinite(float(x))


def _affine(a, shape):
    x = _float(a, shape)
    _need(np.max(abs(x[..., 3, :] - [0, 0, 0, 1]), initial=0) <= 1e-10, "AFFINE")
    return x


def _err(x, y):
    with np.errstate(over="ignore", invalid="ignore"):
        e = np.max(abs(x - y), initial=0.)
    _need(np.isfinite(e), "NUMERIC_OVERFLOW")
    return float(e)


def _fk(local, parent):
    p, order = _graph_order(parent)
    y = np.empty_like(local)
    with np.errstate(over="ignore", invalid="ignore"):
        for j in order:
            y[j] = local[j] if p[j] < 0 else y[p[j]] @ local[j]
            _need(np.isfinite(y[j]).all(), "FK_OVERFLOW")
    return y


def _quat_matrix(q):
    # Preserve supplied quaternions. Only normalize for this composition check.
    with np.errstate(over="ignore", invalid="ignore"):
        s = np.linalg.norm(q, axis=1)
    _need(np.all(np.isfinite(s)) and np.all(s > 0), "QUATERNION")
    x, y, z, w = (q / s[:, None]).T
    return np.array([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]).T.reshape(len(q), 3, 3)


@dataclass(frozen=True)
class AuthoredChannelV1:
    clip: int
    clip_name: str
    native_target_node: int
    retained_joint_row: int | None
    path: str
    sampler: int
    time_accessor: int
    value_accessor: int
    interpolation: str
    keys: int
    span: tuple


@dataclass(frozen=True)
class SourceAuthoredFrameEvidenceV1:
    """Read-only source evidence arrays (exact original names and dtypes).

    All arrays are immutable, indexed in the original native node, retained A,
    per-skin palette or sampled pose scope, never an inferred runtime command.
    """
    arrays: MappingProxyType
    channels: tuple
    raw_source_pins: tuple
    source_scope_sha256: str
    pose_scope_sha256: str
    source_manifest_sha256: str
    evidence_manifest_sha256: str
    frame_sidecar_sha256: str
    channel_sidecar_sha256: str
    diagnostics: MappingProxyType
    purpose: str = PURPOSE
    animation_key_values_available: bool = False
    legal_control_claim: bool = False
    canonical_frame_admission: bool = False
    teacher_admission: bool = False
    training_admission: bool = False
    production_admission: bool = False

    def require_source_scope(self, source_scope_sha256, pose_scope_sha256):
        _need(self.source_scope_sha256 == source_scope_sha256 and
              self.pose_scope_sha256 == pose_scope_sha256, "ADDRESS_SCOPE")


def _load_frames(core_root, source, evidence_manifest_sha256):
    root = Path(core_root)
    actor = source.source_actor_key
    _need(_text(actor, 256, True) and Path(actor).name == actor and
          actor not in (".", "..") and "/" not in actor and "\\" not in actor, "ACTOR_KEY")
    cm = _manifest(root, source.source_manifest_sha256)
    _need(isinstance(cm.get("actors"), dict) and actor in cm["actors"], "CORE_ACTOR")
    eroot = root / "evidence"
    native_rec = cm["actors"][actor].get("source_frame_evidence")
    names = ("AUTHORED_REFERENCE_FRAMES.npz", "AUTHORED_REFERENCE_CHANNELS.json")
    limits = (MAX_FRAME_BYTES, MAX_CHANNEL_BYTES)
    if native_rec is not None:
        # Newly written minimal source core: records are within owner manifest.
        # Do not silently choose between conflicting external/embedded receipts.
        _need(evidence_manifest_sha256 is None and isinstance(native_rec, dict) and
              set(native_rec) == set(names), "EMBEDDED_BINDING")
        rec = native_rec
        _need(all(isinstance(rec[n],dict) and set(rec[n])=={"sha256","bytes"} and
              _hex(rec[n]["sha256"]) and _uint(rec[n]["bytes"],lim) and rec[n]["bytes"]>0
              for n,lim in zip(names,limits)), "EMBEDDED_RECORD")
        pins = [rec[n]["sha256"] for n in names]
        vals = [_read(eroot, actor + "/" + n, rec[n]["sha256"], rec[n]["bytes"], limit=k)
                for n, k in zip(names, limits)]
        evidence_pin = source.source_manifest_sha256
    else:
        # Original portable source core: independently pinned evidence manifest.
        _need(_hex(evidence_manifest_sha256), "EXTERNAL_EVIDENCE_PIN")
        m = _manifest(eroot, evidence_manifest_sha256)
        _need(set(m) == {"scope","core_manifest_sha","semantic_role_names","actors"} and
              m["scope"] == "typed evidence ONLY; not training or physical authority" and
              m["core_manifest_sha"] == source.source_manifest_sha256 and
              isinstance(m["actors"], dict) and actor in m["actors"], "EXTERNAL_BINDING")
        rec = m["actors"][actor]
        _need(isinstance(rec, dict) and isinstance(rec.get("files"), dict) and
              all(n in rec["files"] for n in names), "EXTERNAL_RECORD")
        pins = [rec["files"][n] for n in names]
        vals = [_read(eroot, actor + "/" + n, h, limit=k) for n, h, k in zip(names, pins, limits)]
        evidence_pin = evidence_manifest_sha256
    # Bound aggregate decompressed working set before NumPy loads any fields.
    # Shared source NPZ reader still verifies exact names and all NPY headers.
    with zipfile.ZipFile(BytesIO(vals[0])) as z:
        _need(sum(m.file_size for m in z.infolist()) <= MAX_FRAME_DECOMPRESSED_BYTES, "FRAME_DECOMPRESSED_BUDGET")
    f = _npz(vals[0], _ARRAY_FIELDS)
    r = _strict_json(vals[1])
    return f, r, pins, evidence_pin


def _validate(f, r, source, frame_pin):
    actor = source.source_actor_key
    J, P = len(source.joints), len(source.pose_ids)
    raw_ids = f["native_node_ids"]
    _need(raw_ids.ndim == 1 and 0 < len(raw_ids) <= MAX_NATIVE_NODES, "NODE_COUNT")
    N = len(raw_ids)
    ids = _integer(raw_ids, (N,), 0)
    _need(len(np.unique(ids)) == N, "NODE_IDS")
    names = f["native_node_names"]
    _need(names.shape == (N,) and names.dtype.kind == "U" and names.dtype.itemsize <= 512*4, "NODE_NAMES")
    parent_ids = _integer(f["native_parent_ids"], (N,))
    ix = {int(n): i for i, n in enumerate(ids)}
    jids = _integer(f["source_joint_node_ids"], (J,), 0)
    rp = _integer(f["retained_joint_parent"], (J,), -1, J-1)
    _need(np.array_equal(jids, source.source_node_ids) and np.array_equal(rp, source.parent) and
          all(int(n) in ix for n in jids) and all(int(n) == -1 or int(n) in ix for n in parent_ids),
          "GRAPH_SCOPE")
    jx = {int(n): i for i, n in enumerate(jids)}
    rows = np.array([ix[int(n)] for n in jids])
    parent = np.array([ix[int(n)] if n >= 0 else -1 for n in parent_ids])
    # Validate complete native forest before walking any omitted path.
    _graph_order(parent)
    for k, expected in (("pose_ids",source.pose_ids),("train_pose",source.train_pose),
                        ("held_pose",source.held_pose),("reference_index",source.reference_index)):
        _need(np.array_equal(f[k],expected), "POSE_BINDING")
    _integer(f["reference_index"], (), 0, P-1)
    _integer(f["train_pose"], source.train_pose.shape, 0, P-1)
    _integer(f["held_pose"], source.held_pose.shape, 0, P-1)
    _need(f["pose_ids"].dtype.kind == "U" and f["pose_ids"].dtype.itemsize <= 1024*4, "POSE_IDS")
    ref = int(f["reference_index"])
    _need(set(r) == _RECORD_FIELDS and r["actor"] == actor and r["frame_kind"] == _FRAME_KIND and
          r["canonical_transform"] == "source_to_mars_similarity @ native_world_frame" and
          r["both_glTF_default_and_selected_reference_saved"] is True and
          r["exact_semantic_control_provenance"] == _AUTHORITY and r["sidecar_sha256"] == frame_pin and
          all(type(r[k]) is int and r[k] == v for k,v in (("ref_index",ref),("sample_states",P),
              ("validated_joint_nodes",J),("total_native_nodes",N))) and
          r["ref_id"] == str(source.pose_ids[ref]), "RECEIPT")
    q = r["raw_source_pins"]
    _need(isinstance(q,dict) and set(q) in ({"zip"},{"RAW_ACCESSORS.npz","SOURCE_SCENE.json"}) and
          all(isinstance(v,dict) and set(v)=={"id","sha"} and _text(v["id"],256,True) and
              _hex(v["sha"]) for v in q.values()), "RAW_PROVENANCE_PINS")
    val = r["validation"]
    _need(isinstance(val,dict) and set(val)=={"w_exact","packed_world_matrix_max_error","native_pos_maxerr","joint_pivot_maxerr"} and
          val["w_exact"] is True and all(_number(val[k]) and 0 <= val[k] <= 1e-5
            for k in ("packed_world_matrix_max_error","native_pos_maxerr","joint_pivot_maxerr")) and
          _number(r["cfx"]) and 0 <= r["cfx"] <= _TOL, "PRIOR_QUALIFICATION")

    dl = _affine(f["native_default_local"], (N,4,4))
    dw = _affine(f["native_default_world"], (N,4,4))
    rl = _affine(f["native_reference_local"], (N,4,4))
    rw = _affine(f["native_reference_world"], (N,4,4))
    cw = _affine(f["canonical_reference_world_frames_all_nodes"], (N,4,4))
    cr = _affine(f["canonical_reference_world_frames_retained"], (J,4,4))
    cl = _affine(f["canonical_reference_graph_local_frames"], (J,4,4))
    C = _affine(f["source_to_mars_similarity"], (4,4))
    # Historical source calibration permits small original fit drift.
    # Never normalize/project this matrix or label it a current coordinate view.
    _need(np.max(abs(C[:3,:3])) <= 1e8 and np.max(abs(C[:3,3])) <= 1e8, "CALIBRATION_BOUNDS")
    s = np.linalg.svd(C[:3,:3], compute_uv=False)
    _need(s[-1] >= 1e-8 and s[0] <= 1e8 and s[0]/s[-1]-1 <= 1e-5 and
          np.linalg.det(C[:3,:3]) > 0, "HISTORICAL_SIMILARITY")
    with np.errstate(over="ignore", invalid="ignore"):
        errors = dict(native_default_fk=_err(_fk(dl,parent),dw),native_reference_fk=_err(_fk(rl,parent),rw),
                      contracted_reference_fk=_err(_fk(cl,rp),cr),canonical_all=_err(C@rw,cw),
                      canonical_retained=_err(cw[rows],cr))
    _need(max(errors.values()) <= _TOL, "FRAME_REPLAY")
    matrix_mask = _array_bool(f["native_default_param_present"], (N,4))
    _need(not np.any(matrix_mask[:,0] & matrix_mask[:,1:].any(axis=1)), "MATRIX_TRS_OVERLAP")
    t = _float(f["native_default_translation"], (N,3))
    rot = _float(f["native_default_rotation_xyzw"], (N,4))
    scale = _float(f["native_default_scale"], (N,3))
    _need(np.all(t[~matrix_mask[:,1]] == 0) and np.all(rot[~matrix_mask[:,2]] == [0,0,0,1]) and
          np.all(scale[~matrix_mask[:,3]] == 1), "DEFAULT_PARAMETER_ABSENCE")
    trs = np.broadcast_to(np.eye(4), (N,4,4)).copy()
    trs[:,:3,3] = t
    with np.errstate(over="ignore", invalid="ignore"):
        trs[:,:3,:3] = _quat_matrix(rot) * scale[:,None,:]
    errors["default_trs"] = _err(trs[~matrix_mask[:,0]],dl[~matrix_mask[:,0]])
    _need(errors["default_trs"] <= _TOL, "TRS_REPLAY")

    # Raw path CSR may contain repeated omitted nodes across *different* paths.
    # Bounded graph traversal; compare each actual native ancestor sequence.
    path = f["native_intermediate_path_nodes"]
    _need(path.ndim == 1 and len(path) <= N*J, "PATH_EXTENT")
    path = _integer(path, (len(path),), 0)
    ptr = _integer(f["native_intermediate_path_ptr"], (J+1,), 0, len(path))
    _need(ptr[0] == 0 and ptr[-1] == len(path) and np.all(np.diff(ptr) >= 0), "PATH_CSR")
    used = set()
    bridges = 0
    for j,n in enumerate(jids):
        n = int(parent_ids[ix[int(n)]])
        chain = []
        while n >= 0 and n not in jx:
            _need(len(chain)<ptr[j+1]-ptr[j], "INTERMEDIATE_PATH")
            chain.append(n)
            n = int(parent_ids[ix[n]])
        _need(jx.get(n,-1) == rp[j] and np.array_equal(path[ptr[j]:ptr[j+1]],chain[::-1]), "INTERMEDIATE_PATH")
        bridges += bool(n >= 0 and chain)
        used.update(chain)
    _need(_uint(r["intermediate_joint_edges"]) and r["intermediate_joint_edges"] == bridges and
          isinstance(r["intermediate_native_node_addresses"],list) and
          all(_uint(n) for n in r["intermediate_native_node_addresses"]) and
          r["intermediate_native_node_addresses"] == sorted(used), "INTERMEDIATE_RECEIPT")

    # Preserve, never re-encode, source chart rows. Replayed frame-derived
    # pivots are independent continuous witnesses within existing quantization.
    pivot = cr[:,:3,3]
    coord = source.A_packet.coordinates
    rel = (pivot + .5) * 64 - coord.cell.astype(np.float64)
    _need(np.isfinite(rel).all() and np.all(rel >= -1e-4) and np.all(rel <= 1+1e-4), "PIVOT_CELL_SCOPE")
    errors["pivot_chart"] = _err(pivot,source.joints)
    errors["pivot_escape"] = _err(pivot[coord.escape_row.astype(int)],coord.escape_xyz)
    _need(errors["pivot_chart"] <= .5/(64*(2**coord.bits-1))+1e-6 and errors["pivot_escape"] <= 1e-6,
          "PIVOT_QUANTIZATION")

    # Original per-skin palettes are not identical to the retained A rows.
    # Absent IBM is explicitly flagged, and glTF specifies identity in that case.
    palette = f["original_ibm_palette_node_ids"]
    _need(palette.ndim == 1 and 0 < len(palette) <= MAX_NATIVE_NODES*8, "PALETTE_SIZE")
    B = len(palette)
    palette = _integer(palette, (B,), 0)
    ip = f["original_ibm_skin_ptr"]
    _need(ip.ndim == 1 and 2 <= len(ip) <= MAX_NATIVE_NODES, "SKIN_COUNT")
    ip = _integer(ip,(len(ip),),0,B)
    ib = _affine(f["original_ibm_matrices"],(B,4,4))
    explicit = _array_bool(f["original_ibm_explicit"],(B,))
    _need(ip[0]==0 and ip[-1]==B and np.all(np.diff(ip)>0) and all(int(n) in ix for n in palette),
          "IBM_PALETTE")
    for lo,hi in zip(ip[:-1],ip[1:]):
        _need(len(np.unique(palette[lo:hi])) == hi-lo, "IBM_SKIN_DUPLICATE")
        _need(np.all(explicit[lo:hi] == explicit[lo]), "IBM_SKIN_PRESENCE")
    _need(np.all(ib[~explicit]==np.eye(4)), "IBM_ABSENT_NOT_IDENTITY")

    # Record inventory only: no accessor value payload, interpolation execution,
    # legal controls or negative authority. Clip/name consistency is structural.
    raw = r["channel_records"]
    _need(isinstance(raw,list) and len(raw) <= MAX_CHANNELS, "CHANNEL_COUNT")
    channels=[];counts=Counter();nonjoint=Counter();nodes=set();clips={};seen=set()
    for c in raw:
        _need(isinstance(c,dict) and set(c)==_CHANNEL_FIELDS and
              all(_uint(c[k]) for k in ("clip","native_target_node","sampler","time_accessor","value_accessor","keys")) and
              c["keys"]>0 and c["native_target_node"] in ix and _text(c["clip_name"]) and
              c["path"] in ("translation","rotation","scale") and c["interpolation"] in ("LINEAR","STEP","CUBICSPLINE"),
              "CHANNEL_DOMAIN")
        n = c["native_target_node"]; row=c["retained_joint_row"]
        _need((row is None and n not in jx) or (_uint(row,J-1) and jx.get(n)==row), "CHANNEL_NODE_SCOPE")
        span=c["span"]
        _need(isinstance(span,list) and len(span)==2 and all(_number(x) for x in span) and
              0 <= span[0] <= span[1], "CHANNEL_SPAN")
        key=(c["clip"],n,c["path"])
        _need(key not in seen and clips.get(c["clip"],c["clip_name"])==c["clip_name"],"CHANNEL_DUPLICATE")
        seen.add(key);clips[c["clip"]]=c["clip_name"]
        counts[c["path"]]+=1
        if row is None:nonjoint[c["path"]]+=1;nodes.add(n)
        channels.append(AuthoredChannelV1(**{**c,"span":tuple(span)}))
    for k,expected in (("channel_counts",dict(counts)),("nonjoint_target_channel_counts",dict(nonjoint))):
        _need(isinstance(r[k],dict) and all(_uint(x) for x in r[k].values()) and r[k]==expected, "CHANNEL_RECEIPT")
    _need(isinstance(r["native_nonjoint_animated_nodes"],list) and
          all(_uint(x) for x in r["native_nonjoint_animated_nodes"]) and
          r["native_nonjoint_animated_nodes"]==sorted(nodes), "NONJOINT_CHANNEL_RECEIPT")

    sample_clip=_integer(f["source_sample_clips"],(P,))
    mask=_array_bool(f["source_sample_time_mask"],(P,))
    times=_float(f["source_sample_times"],(P,))
    _need(type(r["ref_clip"]) is int and r["ref_clip"]==sample_clip[ref] and
          ((r["ref_time"] is None and not mask[ref]) or
           (mask[ref] and _number(r["ref_time"]) and r["ref_time"]==times[ref])), "REFERENCE_TIME")
    for i,pid in enumerate(source.pose_ids):
        id=str(pid)
        if id=="default":
            _need(sample_clip[i]==-1 and not mask[i] and times[i]==0,"DEFAULT_TIME")
        elif id.startswith("clip:"):
            parts=id.split(":")
            _need(len(parts)==4 and parts[2]=="t","POSE_ID_FORMAT")
            try: a,b=int(parts[1]),float(parts[3])
            except (ValueError,OverflowError) as exc: raise ValueError("MARS_AUTHORED_FRAME_POSE_ID_FORMAT") from exc
            _need(a==sample_clip[i] and np.isfinite(b) and b==times[i] and mask[i] and a in clips and b>=0,
                  "SAMPLE_TIME")
        elif id.startswith("clip_"):
            parts=id.split("_")
            _need(len(parts)==3 and parts[1].isdigit() and parts[2].isdigit(),"POSE_ID_FORMAT")
            _need(int(parts[1])==sample_clip[i] and mask[i] and sample_clip[i] in clips and times[i]>=0,
                  "SAMPLE_TIME")
        else:
            raise ValueError("MARS_AUTHORED_FRAME_POSE_ID_FORMAT")
    if str(source.pose_ids[ref])=="default":
        _need(_err(dl,rl)<=_TOL and _err(dw,rw)<=_TOL,"DEFAULT_REFERENCE")
    return tuple(channels),tuple((k,v["id"],v["sha"]) for k,v in sorted(q.items())),errors


def load_source_authored_frame_evidence_v1(core_root, source, *, purpose, evidence_manifest_sha256=None):
    """Authenticate and validate source authored evidence, or fail closed.

    An older portable root requires an explicit independent evidence manifest
    pin. A source bundle written with B6 embeds the two evidence records in
    its owner manifest. No implicit search, frame fit or fallback occurs.
    """
    _need(purpose==PURPOSE and isinstance(source,MarsSourceCoreV1) and source.purpose==SOURCE_PURPOSE and
          source.source_binding is not None and source.A_packet is not None, "SOURCE_DOMAIN")
    f,r,pins,evidence_pin=_load_frames(core_root,source,evidence_manifest_sha256)
    channels,raw_pins,diag=_validate(f,r,source,pins[0])
    arrays=MappingProxyType({k:_immutable_array(a) for k,a in f.items()})
    b=source.source_binding
    return SourceAuthoredFrameEvidenceV1(arrays,channels,raw_pins,b.source_scope_sha256,b.pose_scope_sha256,
        source.source_manifest_sha256,evidence_pin,pins[0],pins[1],MappingProxyType(diag))
