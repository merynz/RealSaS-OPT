"""Explicit typed *source-only* MARS replay. No generated-puppet or V181 path.

Exact legacy packet readers (v1/v2/v3) are qualification adapters. This module
has no compressed M, TRELLIS G encoding, source extraction, legal-control,
training or teacher admission. It preserves indexed material occurrences and
uses the same corner-first P1 query convention as MARS.SourceCore.v1.
"""
from dataclasses import dataclass, replace
import io
from hashlib import sha256
import json
import math
from pathlib import Path
from types import MappingProxyType
import zipfile

import numpy as np

from .mars_source_core_v1 import (
    SOURCE_PURPOSE, EvidenceState, MAX_PACKET_BYTES, MAX_VERTICES, MAX_JOINTS,
    MAX_MOTION_JOINT_STATES, _manifest, _packet, _hex, _scope_digest, _read,
    _graph_order, _immutable_array, _face_points,
)

TYPED_SOURCE_SCHEMA = "MARS_TYPED_SOURCE_OPERATOR_V1"
_OLD_POLICY = "SOURCE_SUPERVISION_RESEARCH_ONLY_NO_IMAGE_INFERENCE"
_COMPOSITION = "SOURCE_BIND_PLUS_TYPED_MORPH_THEN_NATIVE_OPERATOR"
SKIN, RIGID_SKIN_HOST, RIGID_NATIVE, RIGID_GRAPH_HOST = range(4)
MAX_FACES = 4_000_000
MAX_SKIN_ENTRIES = 32_000_000
MAX_SCOPES = 256
MAX_MORPH_ENTRIES = 8_000_000
MAX_CONTROLS = 65_535
_CONSTRUCTION_TOKEN = object()
FRAME_WITNESS_SCHEMA = "MARS_TYPED_SOURCE_FRAME_WITNESS_V1"
MULTI_SKIN_WITNESS_SCHEMA = "MARS_TYPED_SOURCE_MULTI_SKIN_WITNESS_V1"
MULTI_SKIN_NORMALIZATION = "POSITIVE_RAW_CSR_ROW_SUM_FP64"
MAX_MULTI_SKIN_WITNESS_BYTES = 4 * 1024**2
MULTI_SKIN_WITNESS_ARRAYS = (
    "source_vertex_address", "operator_kind", "source_vertex_skin_id",
    "source_skin_slot_skin_id", "source_skin_slot_index", "source_skin_palette",
    "source_inverse_bind", "source_skin_indptr", "source_skin_columns",
    "source_skin_raw_values",
)

_BASE = """policy source_sha256 source_vertex_address source_face_address faces
face_material_source_id source_bind_xyz reference_world_xyz reference_state_index
source_states source_local_states source_parent source_topological_order source_skin_palette
source_inverse_bind source_skin_indptr source_skin_columns source_skin_raw_values
operator_kind rigid_source_node rigid_host_node scope_names face_scope vertex_scope_membership
source_historical_transform source_role_candidate_names role_candidate_nodes
role_candidate_known role_ancestry_conflict role_teacher_mask face_slr_candidate
face_teacher_mask source_skin_teacher_mask teacher_admission training_admission
production_admission""".split()
_MORPH = """contract_version morph_composition source_skin_slot_skin_id source_skin_slot_index
source_vertex_skin_id morph_control_addresses morph_control_default morph_control_curve_ids
morph_target_addresses morph_target_control morph_target_position_accessor
morph_target_normal_accessor morph_basis_offsets morph_basis_vertex_rows morph_basis_position
morph_basis_normal morph_curve_time_offsets morph_curve_value_offsets morph_curve_times
morph_curve_values morph_curve_interpolation morph_control_coefficients""".split()
_HOST = """source_animated_local_nodes rigid_graph_host_node rigid_graph_mesh_nodes
rigid_graph_hosts rigid_graph_path_offsets rigid_graph_path_nodes""".split()


def _need(cond, error):
    if not cond:
        raise ValueError("MARS_TYPED_SOURCE_" + error)


def _int(x):
    return isinstance(x, np.ndarray) and x.dtype.kind == "i"


def _real(x):
    return isinstance(x, np.ndarray) and x.dtype.kind == "f" and np.isfinite(x).all()


def _shape(x, shape, pred, reason):
    _need(pred(x) and x.shape == shape, reason)


def _text(x):
    return isinstance(x, np.ndarray) and x.dtype.kind == "U"


def _bool(x):
    return isinstance(x, np.ndarray) and x.dtype == np.bool_


def _affine(x, shape, reason):
    _shape(x, shape, _real, reason)
    _need(np.all(x[..., 3, :] == np.array([0, 0, 0, 1])), reason)


def _domain(x, low, high, reason):
    _need(_int(x) and np.all((x >= low) & (x < high)), reason)


def _unique(x, reason):
    _need(len(np.unique(x, axis=0)) == len(x), reason)


def _ptr(p, count, final, reason, positive=False):
    _shape(p, (count + 1,), _int, reason)
    _need(p[0] == 0 and p[-1] == final and np.all((p >= 0) & (p <= final))
          and np.all(np.diff(p) >= int(positive)), reason)


def _read_fields(data, version):
    """Legacy v3 has 64 arrays; use the shared core's strict NPY checks with
    the exact legacy field allowlist, not a weakened general core reader."""
    fields = _BASE + (_MORPH if version >= 2 else []) + (_HOST if version == 3 else [])
    expected = {name + ".npy" for name in fields}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        items = z.infolist()
        _need(len(items) == len(expected) and {m.filename for m in items} == expected
              and sum(m.file_size for m in items) <= MAX_PACKET_BYTES, "NPZ_MEMBERS")
        for m in items:
            with z.open(m) as f:
                ver = np.lib.format.read_magic(f)
                _need(ver in ((1, 0), (2, 0)), "NPY_VERSION")
                read = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
                shape, _, dtype = read(f)
                _need(not dtype.hasobject and dtype.fields is None and dtype.kind in "ifUb"
                      and dtype.itemsize > 0 and len(shape) <= 4
                      and all(0 <= n <= MAX_PACKET_BYTES for n in shape)
                      and math.prod(shape) * dtype.itemsize == m.file_size - f.tell(),
                      "NPY_HEADER_EXTENT")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        return {k: z[k] for k in fields}


def _upgrade(q, version, legacy_single_skin):
    """Only known historical single-skin v1 has an implicit slot namespace."""
    n = len(q["source_bind_xyz"])
    k = len(q["source_skin_palette"])
    s = len(q["source_states"])
    if version == 1:
        _need(legacy_single_skin is True and k > 0, "LEGACY_SINGLE_SKIN_AUTHORITY")
        # Before allocating: clip index is validated in _validate_base.
        c = max(0, int(q["source_states"][:, 0].max()) + 1)
        q.update(contract_version=np.array(2), morph_composition=np.array(_COMPOSITION),
                 source_skin_slot_skin_id=np.zeros(k, np.int32),
                 source_skin_slot_index=np.arange(k, dtype=np.int32),
                 source_vertex_skin_id=np.where(q["operator_kind"] == SKIN, 0, -1).astype(np.int32),
                 morph_control_addresses=np.empty((0, 2), np.int32), morph_control_default=np.empty(0),
                 morph_control_curve_ids=np.empty((c, 0), np.int32),
                 morph_target_addresses=np.empty((0, 3), np.int32),
                 morph_target_control=np.empty(0, np.int32), morph_target_position_accessor=np.empty(0, np.int32),
                 morph_target_normal_accessor=np.empty(0, np.int32), morph_basis_offsets=np.array([0], np.int64),
                 morph_basis_vertex_rows=np.empty(0, np.int64), morph_basis_position=np.empty((0, 3)),
                 morph_basis_normal=np.empty((0, 3)), morph_curve_time_offsets=np.array([0], np.int64),
                 morph_curve_value_offsets=np.array([0], np.int64), morph_curve_times=np.empty(0),
                 morph_curve_values=np.empty(0), morph_curve_interpolation=np.empty(0, dtype="U16"),
                 morph_control_coefficients=np.empty((s, 0)))
    else:
        _shape(q["contract_version"], (), _int, "LEGACY_VERSION")
        _need(int(q["contract_version"]) == version, "LEGACY_VERSION")
    if version <= 2:
        q.update(contract_version=np.array(3), source_animated_local_nodes=np.empty(0, np.int32),
                 rigid_graph_host_node=np.full(n, -1, np.int32), rigid_graph_mesh_nodes=np.empty(0, np.int32),
                 rigid_graph_hosts=np.empty(0, np.int32), rigid_graph_path_offsets=np.array([0], np.int64),
                 rigid_graph_path_nodes=np.empty(0, np.int32))
    return q


def _validate_base(q, version, source_sha):
    n = len(q["source_bind_xyz"]); p = len(q["source_parent"]); f = len(q["faces"])
    s = len(q["source_states"]); k = len(q["source_skin_palette"])
    _need(0 < n <= MAX_VERTICES and 0 < p <= MAX_JOINTS and 0 < f <= MAX_FACES
          and 0 < s and s*p <= MAX_MOTION_JOINT_STATES and k <= MAX_JOINTS, "PACKET_BUDGET")
    _shape(q["policy"], (), _text, "POLICY")
    _shape(q["source_sha256"], (), _text, "SOURCE_LINEAGE")
    _need(str(q["policy"]) == _OLD_POLICY and str(q["source_sha256"]) == source_sha, "SOURCE_LINEAGE")
    for name in ("teacher_admission", "training_admission", "production_admission"):
        _shape(q[name], (), _bool, "ADMISSION")
        _need(not bool(q[name]), "ADMISSION")
    for name in ("source_bind_xyz", "reference_world_xyz"):
        _shape(q[name], (n, 3), _real, "MATERIAL_COORDINATES")
    _affine(q["source_historical_transform"], (4, 4), "HISTORICAL_FRAME")
    sgn, logdet = np.linalg.slogdet(q["source_historical_transform"][:3, :3])
    _need(sgn != 0 and np.isfinite(logdet), "HISTORICAL_FRAME")
    va, fa, faces = q["source_vertex_address"], q["source_face_address"], q["faces"]
    for a, rows in ((va, n), (fa, f)):
        _shape(a, (rows, 3), _int, "RAW_OCCURRENCE")
        _need(np.all(a >= 0) and np.all(a[:, 0] < p), "RAW_OCCURRENCE")
        _unique(a, "DUPLICATE_RAW_OCCURRENCE")
    _shape(faces, (f, 3), _int, "FACE_DOMAIN")
    _domain(faces, 0, n, "FACE_DOMAIN")
    c = len(q["scope_names"])
    _need(0 < c <= MAX_SCOPES and n*c <= MAX_PACKET_BYTES, "SCOPE_BUDGET")
    _shape(q["scope_names"], (c,), _text, "SCOPE_NAMES")
    _unique(q["scope_names"], "SCOPE_NAMES")
    _need(np.all(q["scope_names"] != ""), "SCOPE_NAMES")
    _shape(q["face_scope"], (f,), _int, "FACE_SCOPE")
    _domain(q["face_scope"], 0, c, "FACE_SCOPE")
    mem = q["vertex_scope_membership"]
    _shape(mem, (n, c), _bool, "VERTEX_SCOPE")
    actual = np.zeros_like(mem)
    # Bounded face batches; every corner must stay in its original primitive.
    for a in range(0, f, 65536):
        b = slice(a, min(f, a + 65536)); tt = faces[b]
        _need(np.array_equal(va[tt][:, :, :2],
                             np.broadcast_to(fa[b, None, :2], (*tt.shape, 2))), "FACE_PRIMITIVE")
        actual[tt.ravel(), np.repeat(q["face_scope"][b], 3)] = True
    _need(np.array_equal(actual, mem) and np.all(mem.any(axis=1))
          and len(np.unique(q["face_scope"])) == c, "VERTEX_SCOPE")
    _shape(q["face_material_source_id"], (f,), _int, "MATERIAL_SOURCE_ID")
    _need(np.all(q["face_material_source_id"] >= -1), "MATERIAL_SOURCE_ID")
    _shape(q["source_parent"], (p,), _int, "PARENT")
    parent, _ = _graph_order(q["source_parent"])
    order = q["source_topological_order"]
    _shape(order, (p,), _int, "TOPOLOGICAL_ORDER")
    _need(np.array_equal(np.sort(order), np.arange(p)), "TOPOLOGICAL_ORDER")
    inv = np.empty(p, np.int64); inv[order] = np.arange(p)
    rr = np.flatnonzero(parent >= 0)
    _need(np.all(inv[parent[rr]] < inv[rr]), "TOPOLOGICAL_ORDER")
    _affine(q["source_local_states"], (s, p, 4, 4), "LOCAL_AFFINE")
    st = q["source_states"]
    _shape(st, (s, 2), _real, "STATE_ADDRESS")
    _need(np.all(st[:, 0] == np.floor(st[:, 0])) and np.all(st[:, 0] >= -1)
          and np.all(st[:, 0] < MAX_MOTION_JOINT_STATES) and np.all(st[:, 1] >= 0)
          and np.array_equal(st[0], [-1, 0]) and np.all(st[1:, 0] >= 0), "STATE_ADDRESS")
    _unique(st, "DUPLICATE_STATE_ADDRESS")
    _shape(q["reference_state_index"], (), _int, "REFERENCE_INDEX")
    _need(0 <= int(q["reference_state_index"]) < s, "REFERENCE_INDEX")
    op = q["operator_kind"]
    _shape(op, (n,), _int, "OPERATOR_KIND")
    _domain(op, 0, 4 if version == 3 else 3, "OPERATOR_KIND")
    skin = op == SKIN
    col = q["source_skin_columns"]; w = q["source_skin_raw_values"]; ptr = q["source_skin_indptr"]
    _need(col.ndim == 1 and len(col) <= MAX_SKIN_ENTRIES, "SKIN_BUDGET")
    _ptr(ptr, n, len(col), "SKIN_CSR")
    _domain(col, 0, k, "SKIN_COLUMN")
    _shape(w, col.shape, _real, "SKIN_VALUE")
    _need(np.all(w > 0) and np.array_equal(np.diff(ptr) > 0, skin), "SKIN_OPERATOR_MISMATCH")
    _shape(q["source_skin_palette"], (k,), _int, "SOURCE_PALETTE")
    _domain(q["source_skin_palette"], 0, p, "SOURCE_PALETTE")
    _affine(q["source_inverse_bind"], (k, 4, 4), "INVERSE_BIND")
    signs, mags = np.linalg.slogdet(q["source_inverse_bind"][:, :3, :3])
    _need(np.all(signs != 0) and np.isfinite(mags).all(), "SINGULAR_INVERSE_BIND")
    rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    if len(col):
        # A slot is an address; source CSR ordering is retained.
        keys = rows * k + col
        _need(len(np.unique(keys)) == len(keys), "DUPLICATE_WEIGHT_SLOT")
        total = np.bincount(rows, weights=w.astype(np.float64), minlength=n)
        _need(np.isfinite(total).all() and np.all(total[skin] > 0), "SKIN_SUM")
    raw = q["rigid_source_node"]; host = q["rigid_host_node"]
    for a in (raw, host):
        _shape(a, (n,), _int, "RIGID_NODE")
    _need(np.all(raw[skin] == -1) and np.all(raw[~skin] == va[~skin, 0]), "RIGID_RAW_NODE")
    _need(np.all(host[op != RIGID_SKIN_HOST] == -1)
          and np.all(np.isin(host[op == RIGID_SKIN_HOST], q["source_skin_palette"])), "RIGID_SKIN_HOST")
    role = q["role_candidate_nodes"]
    _shape(role, (19,), _int, "ROLE_CANDIDATE")
    _domain(role, -1, p, "ROLE_CANDIDATE")
    _unique(role[role >= 0], "ROLE_CANDIDATE")
    _shape(q["source_role_candidate_names"], (19,), _text, "ROLE_NAMES")
    _need(np.all(q["source_role_candidate_names"] != ""), "ROLE_NAMES")
    _unique(q["source_role_candidate_names"], "ROLE_NAMES")
    for name in ("role_candidate_known", "role_ancestry_conflict"):
        _shape(q[name], (19,), _bool, "ROLE_MASK")
    _need(np.array_equal(q["role_candidate_known"], role >= 0), "ROLE_MASK")
    _shape(q["face_slr_candidate"], (f,), _int, "SLR_CANDIDATE")
    _domain(q["face_slr_candidate"], -1, 9, "SLR_CANDIDATE")
    for name, count in (("role_teacher_mask", 19), ("face_teacher_mask", f), ("source_skin_teacher_mask", n)):
        _shape(q[name], (count,), _bool, "TEACHER_MASK")
        _need(not q[name].any(), "TEACHER_MASK")


def _coefficients_at(q, state):
    clip, time = q["source_states"][state]
    out = q["morph_control_default"].astype(np.float64).copy()
    if clip < 0:
        return out
    ti, vi = q["morph_curve_time_offsets"], q["morph_curve_value_offsets"]
    for j, h in enumerate(q["morph_control_curve_ids"][int(clip)]):
        if h < 0:
            continue
        typ = q["morph_curve_interpolation"][h]
        ts = q["morph_curve_times"][ti[h]:ti[h+1]]
        ys = q["morph_curve_values"][vi[h]:vi[h+1]].reshape(len(ts), 3 if typ == "CUBICSPLINE" else 1)
        if time <= ts[0] or time >= ts[-1]:
            out[j] = ys[0 if time <= ts[0] else -1, 1 if typ == "CUBICSPLINE" else 0]
            continue
        i = int(np.searchsorted(ts, time, side="right")) - 1
        dt = ts[i+1] - ts[i]; u = (time-ts[i])/dt
        if typ == "STEP":
            out[j] = ys[i, 0]
        elif typ == "LINEAR":
            out[j] = (1-u)*ys[i, 0] + u*ys[i+1, 0]
        else:  # Exact glTF Hermite tangents in units of time.
            out[j] = ((2*u**3-3*u*u+1)*ys[i, 1] + (u**3-2*u*u+u)*dt*ys[i, 2]
                      + (-2*u**3+3*u*u)*ys[i+1, 1] + (u**3-u*u)*dt*ys[i+1, 0])
    _need(np.isfinite(out).all(), "NONFINITE_COEFFICIENTS")
    return out


def _validate_morph(q, *, allow_multi_skin=False):
    _shape(q["morph_composition"], (), _text, "MORPH_COMPOSITION")
    _need(str(q["morph_composition"]) == _COMPOSITION, "MORPH_COMPOSITION")
    n = len(q["source_bind_xyz"]); p = len(q["source_parent"]); s = len(q["source_states"])
    k = len(q["source_skin_palette"])
    si, sl, vs = q["source_skin_slot_skin_id"], q["source_skin_slot_index"], q["source_vertex_skin_id"]
    for arr in (si, sl):
        _shape(arr, (k,), _int, "SKIN_SLOT_NAMESPACE")
        _need(np.all(arr >= 0), "SKIN_SLOT_NAMESPACE")
    _shape(vs, (n,), _int, "SKIN_SLOT_NAMESPACE")
    skin = q["operator_kind"] == SKIN
    _need(np.all(vs[~skin] == -1) and np.all(vs[skin] >= 0), "SKIN_SLOT_NAMESPACE")
    # The default source contract remains single-skin. Only the explicitly
    # pinned opt-in loader below permits distinct namespaces in a v3 packet.
    if not allow_multi_skin:
        _need(len(np.unique(si)) <= 1, "MULTI_SKIN_UNSUPPORTED")
        _need(np.array_equal(np.sort(sl), np.arange(k)), "SKIN_SLOT_INDEX")
        _unique(q["source_skin_palette"], "DUPLICATE_PALETTE_NODE")
    else:
        order = np.lexsort((sl, si))
        sorted_si = si[order]
        _need(len(np.unique(sorted_si)) > 1, "MULTI_SKIN_WITNESS_NOT_APPLICABLE")
        starts = np.r_[0, np.flatnonzero(sorted_si[1:] != sorted_si[:-1])+1]
        counts = np.diff(np.r_[starts, k])
        # Every skin has a complete, unique 0..K_skin-1 local slot inventory.
        # Flat row order is authoritative and must not be reordered here.
        expected = np.arange(k) - np.repeat(starts, counts)
        _need(np.array_equal(sl[order], expected), "SKIN_SLOT_INDEX")
        _unique(np.column_stack((si, q["source_skin_palette"])), "DUPLICATE_PALETTE_NODE")
    rows = np.repeat(np.arange(n), np.diff(q["source_skin_indptr"]))
    _need(np.array_equal(vs[rows], si[q["source_skin_columns"]]), "CROSS_SKIN_SLOT")
    ca = q["morph_control_addresses"]; ta = q["morph_target_addresses"]
    c, b = len(ca), len(ta); e = len(q["morph_basis_vertex_rows"])
    _need(c <= MAX_CONTROLS and b <= MAX_CONTROLS and e <= MAX_MORPH_ENTRIES, "MORPH_BUDGET")
    for adr, columns in ((ca, 2), (ta, 3)):
        _shape(adr, (len(adr), columns), _int, "MORPH_ADDRESS")
        _need(np.all(adr >= 0) and np.all(adr[:, 0] < p), "MORPH_ADDRESS")
        _unique(adr, "MORPH_ADDRESS")
    tc = q["morph_target_control"]; pa = q["morph_target_position_accessor"]; na = q["morph_target_normal_accessor"]
    for v in (tc, pa, na):
        _shape(v, (b,), _int, "MORPH_TARGET")
    _domain(tc, 0, c, "MORPH_TARGET_CONTROL")
    _need(np.all(pa >= -1) and np.all(na >= -1) and np.all((pa >= 0) | (na >= 0))
          and np.array_equal(ca[tc], ta[:, [0, 2]])
          and np.all(np.bincount(tc, minlength=c) > 0), "MORPH_TARGET")
    bo = q["morph_basis_offsets"]; br = q["morph_basis_vertex_rows"]
    _ptr(bo, b, e, "MORPH_BASIS_OFFSETS", positive=True)
    _shape(br, (e,), _int, "MORPH_BASIS_ROWS")
    _domain(br, 0, n, "MORPH_BASIS_ROWS")
    bp, bn = q["morph_basis_position"], q["morph_basis_normal"]
    for a in (bp, bn):
        _shape(a, (e, 3), _real, "MORPH_BASIS")
    va = q["source_vertex_address"]
    # Every target covers exactly its source primitive occurrence domain.
    primitives = {}
    if b:
        for i, pair in enumerate(va[:, :2]):
            primitives.setdefault((int(pair[0]), int(pair[1])), []).append(i)
    for i, (node, prim, _) in enumerate(ta):
        slc = slice(bo[i], bo[i+1]); ii = br[slc]
        _need(np.array_equal(np.sort(ii), primitives.get((int(node), int(prim)), []))
              and not (pa[i] == -1 and np.any(bp[slc]))
              and not (na[i] == -1 and np.any(bn[slc])), "MORPH_PRIMITIVE")
    ci, cd, cv = q["morph_control_curve_ids"], q["morph_control_default"], q["morph_control_coefficients"]
    _need(_int(ci) and ci.ndim == 2 and ci.shape[1] == c
          and ci.shape[0] > int(q["source_states"][:, 0].max()), "MORPH_CURVE_ID")
    _shape(cd, (c,), _real, "MORPH_DEFAULT")
    _shape(cv, (s, c), _real, "MORPH_COEFFICIENTS")
    typ = q["morph_curve_interpolation"]; t, v = q["morph_curve_times"], q["morph_curve_values"]
    _shape(typ, (len(typ),), _text, "MORPH_INTERPOLATION")
    _shape(t, (len(t),), _real, "MORPH_CURVE_TIME")
    _shape(v, (len(v),), _real, "MORPH_CURVE_VALUE")
    _domain(ci, -1, len(typ), "MORPH_CURVE_ID")
    ti, vi = q["morph_curve_time_offsets"], q["morph_curve_value_offsets"]
    _ptr(ti, len(typ), len(t), "MORPH_CURVE_TIME", positive=True)
    _ptr(vi, len(typ), len(v), "MORPH_CURVE_VALUE", positive=True)
    for j, mode in enumerate(typ):
        ts, val = t[ti[j]:ti[j+1]], v[vi[j]:vi[j+1]]
        _need(mode in ("LINEAR", "STEP", "CUBICSPLINE") and np.all(np.diff(ts) > 0)
              and np.all(ts >= 0) and len(val) == len(ts)*(3 if mode == "CUBICSPLINE" else 1), "MORPH_CURVE")
    for i in range(s):
        _need(np.allclose(_coefficients_at(q, i), cv[i], rtol=0, atol=5e-14), "MORPH_CURVE_REPLAY")


def _path(node, host, parent):
    path = []
    while node >= 0 and node != host:
        path.append(node); node = int(parent[node])
    _need(node == host, "RIGID_HOST_ANCESTRY")
    return path


def _host_groups(q, version):
    """Return exact sampled static offsets. Host claims are retained-state-only.
    No inverse host reference, so finite singular raw source is replayable."""
    n = len(q["operator_kind"]); p = len(q["source_parent"]); op = q["operator_kind"]
    parent = q["source_parent"]; raw = q["rigid_source_node"]; local = q["source_local_states"]
    anim = q["source_animated_local_nodes"]
    _shape(anim, (len(anim),), _int, "ANIMATED_NODE")
    _domain(anim, 0, p, "ANIMATED_NODE")
    _unique(anim, "ANIMATED_NODE")
    animated = set(anim.tolist())
    host = q["rigid_graph_host_node"]
    _shape(host, (n,), _int, "GRAPH_HOST")
    _need(np.all(host[op != RIGID_GRAPH_HOST] == -1), "GRAPH_HOST")
    _domain(host[op == RIGID_GRAPH_HOST], 0, p, "GRAPH_HOST")
    mesh, h, ip, path = (q["rigid_graph_mesh_nodes"], q["rigid_graph_hosts"],
                          q["rigid_graph_path_offsets"], q["rigid_graph_path_nodes"])
    for a in (mesh, h, path):
        _shape(a, (len(a),), _int, "GRAPH_HOST_PATH")
        _domain(a, 0, p, "GRAPH_HOST_PATH")
    _need(np.array_equal(mesh, np.unique(raw[op == RIGID_GRAPH_HOST]))
          and len(h) == len(mesh), "GRAPH_HOST_PATH")
    _ptr(ip, len(mesh), len(path), "GRAPH_HOST_PATH")
    groups = []
    for tag, mapping in ((RIGID_SKIN_HOST, q["rigid_host_node"]), (RIGID_GRAPH_HOST, host)):
        rr = np.flatnonzero(op == tag)
        # Per raw-node sorting avoids a native-sized scan for every host.
        rr = rr[np.argsort(raw[rr], kind="stable")]
        cuts = np.r_[0, np.flatnonzero(np.diff(raw[rr])) + 1, len(rr)] if len(rr) else np.array([0])
        graph_i = 0
        for a, b in zip(cuts[:-1], cuts[1:]):
            rows = rr[a:b]; node = int(raw[rows[0]]); j = int(mapping[rows[0]])
            _need(np.all(mapping[rows] == j), "RIGID_HOST_INCONSISTENT")
            pp = _path(node, j, parent)
            if tag == RIGID_GRAPH_HOST:
                z = node
                while z not in animated and parent[z] >= 0:
                    z = int(parent[z])
                _need(j == z and h[graph_i] == j
                      and np.array_equal(path[ip[graph_i]:ip[graph_i+1]], pp), "GRAPH_HOST_PATH")
                graph_i += 1
            # All sampled states, not an arbitrary subset. Channel membership
            # in a v3 authored inventory is additional evidence when present.
            off = np.eye(4, dtype=np.float64)
            for v in reversed(pp):
                _need(np.all(local[:, v] == local[0, v]), "DYNAMIC_HOST_PATH")
                _need(version < 3 or v not in animated, "ANIMATED_HOST_PATH")
                off = off @ local[0, v]
            _need(np.isfinite(off).all(), "NONFINITE_STATIC_PATH")
            groups.append((rows, node, j, off))
    return groups


@dataclass(frozen=True)
class TypedSourceBinding:
    actor: str
    packet_sha256: str
    manifest_sha256: str
    source_sha256: str
    source_scope_sha256: str
    face_corner_scope_sha256: str
    pose_scope_sha256: str
    source_frame_scope_sha256: str | None = None
    historical_frame_scope_sha256: str | None = None
    mars_frame_scope_sha256: str | None = None
    multi_skin_witness_sha256: str | None = None
    multi_skin_source_audit_sha256: str | None = None
    multi_skin_normalization_policy_sha256: str | None = None
    multi_skin_replay_evidence_sha256: str | None = None


class MarsTypedSourceOperatorV1:
    """Validated immutable decoded source operator; construct using loader."""
    __slots__ = ("_q", "_groups", "_weight", "_rows", "_natives", "_frame", "_binding", "_version", "_locked")

    def __setattr__(self, name, value):
        if getattr(self, "_locked", False):
            raise AttributeError("MARS_TYPED_SOURCE_IMMUTABLE")
        object.__setattr__(self, name, value)

    def __init__(self, q, version, binding, groups, mars_frame, *, token=None):
        _need(token is _CONSTRUCTION_TOKEN, "UNVERIFIED_CONSTRUCTION")
        self._q = MappingProxyType({k: _immutable_array(v) for k, v in q.items()})
        self._groups = tuple((_immutable_array(r), node, host, _immutable_array(c)) for r, node, host, c in groups)
        self._rows = _immutable_array(np.repeat(np.arange(len(q["operator_kind"]), dtype=np.int64),
                                                 np.diff(q["source_skin_indptr"])))
        raw = q["source_skin_raw_values"].astype(np.float64)
        total = np.bincount(self._rows, weights=raw, minlength=len(q["operator_kind"]))
        self._weight = _immutable_array(raw/total[self._rows])
        self._natives = _immutable_array(np.flatnonzero(q["operator_kind"] == RIGID_NATIVE))
        self._frame = None if mars_frame is None else _immutable_array(mars_frame)
        self._binding = binding; self._version = version
        self._locked = True

    @property
    def source(self):
        return self._q

    @property
    def source_binding(self):
        return self._binding

    @property
    def purpose(self):
        return SOURCE_PURPOSE

    @property
    def mars_frame_status(self):
        return "VERIFIED_SOURCE_TO_MARS" if self._frame is not None else "HOLD_NO_VERIFIED_SOURCE_TO_MARS"

    @property
    def attachment_evidence(self):
        return EvidenceState.NO_SOURCE_SUPERVISION

    @property
    def normal_direction_evidence(self):
        # Basis deltas are preserved but these legacy packets have no raw base NORMAL.
        return EvidenceState.NO_SOURCE_SUPERVISION

    @property
    def skin_applicable(self):
        return self._q["operator_kind"] == SKIN

    @property
    def morph_applicable(self):
        return len(self._q["morph_target_addresses"]) > 0

    @property
    def host_path_scope(self):
        return "RETAINED_STATES_ONLY"

    def _scope(self, expected, got, reason):
        if expected is not None:
            _need(_hex(expected) and expected == got, reason)

    def frame_scope_sha256(self, frame):
        """Separate coordinate witness identity from raw material/pose addresses."""
        if frame == "source":
            return self._binding.source_frame_scope_sha256
        if frame == "historical":
            return self._binding.historical_frame_scope_sha256
        if frame == "mars":
            _need(self._binding.mars_frame_scope_sha256 is not None, "MARS_FRAME_HOLD")
            return self._binding.mars_frame_scope_sha256
        raise ValueError("MARS_TYPED_SOURCE_FRAME")

    def world_at(self, pose_index):
        q = self._q; _need(isinstance(pose_index, (int, np.integer))
                            and not isinstance(pose_index, (bool, np.bool_))
                            and 0 <= pose_index < len(q["source_states"]), "POSE_INDEX")
        local = q["source_local_states"][pose_index]; w = np.empty(local.shape, np.float64)
        for j in q["source_topological_order"]:
            p = int(q["source_parent"][j])
            w[j] = local[j] if p < 0 else w[p] @ local[j]
        _need(np.isfinite(w).all(), "NONFINITE_WORLD")
        return w

    def posed_vertices(self, pose_index, *, frame="source", pose_scope_sha256=None,
                       frame_scope_sha256=None):
        self._scope(pose_scope_sha256, self._binding.pose_scope_sha256, "POSE_SCOPE")
        self._scope(frame_scope_sha256, self.frame_scope_sha256(frame), "FRAME_SCOPE")
        q = self._q; w = self.world_at(pose_index)
        x = q["source_bind_xyz"].astype(np.float64).copy()
        coeff = _coefficients_at(q, pose_index)
        bo, br = q["morph_basis_offsets"], q["morph_basis_vertex_rows"]
        for i, j in enumerate(q["morph_target_control"]):
            sl = slice(bo[i], bo[i+1])
            x[br[sl]] += coeff[j]*q["morph_basis_position"][sl]
        _need(np.isfinite(x).all(), "NONFINITE_MORPH")
        xh = np.c_[x, np.ones(len(x))]
        y = np.zeros_like(x)
        M = w[q["source_skin_palette"]] @ q["source_inverse_bind"]
        for i in range(0, len(self._rows), 65536):
            sl = slice(i, i+65536); rr = self._rows[sl]
            val = np.einsum("nij,nj->ni", M[q["source_skin_columns"][sl]], xh[rr])[:, :3]
            np.add.at(y, rr, val*self._weight[sl, None])
        for rows, _, host, off in self._groups:
            y[rows] = (xh[rows] @ (w[host] @ off).T)[:, :3]
        for i in range(0, len(self._natives), 65536):
            rr = self._natives[i:i+65536]
            y[rr] = np.einsum("nij,nj->ni", w[q["rigid_source_node"][rr]], xh[rr])[:, :3]
        _need(np.isfinite(y).all(), "NONFINITE_OPERATOR")
        if frame == "source":
            return y
        if frame == "historical":
            transform = q["source_historical_transform"]
        elif frame == "mars":
            _need(self._frame is not None, "MARS_FRAME_HOLD")
            transform = self._frame
        else:
            raise ValueError("MARS_TYPED_SOURCE_FRAME")
        y = y @ transform[:3, :3].T + transform[:3, 3]
        _need(np.isfinite(y).all(), "NONFINITE_FRAME")
        return y

    def surface_points(self, face_ids, barycentric, *, pose_index=None, frame="source",
                       face_corner_scope_sha256=None, pose_scope_sha256=None, frame_scope_sha256=None):
        self._scope(face_corner_scope_sha256, self._binding.face_corner_scope_sha256, "FACE_CORNER_SCOPE")
        ri = int(self._q["reference_state_index"]) if pose_index is None else pose_index
        return _face_points(self.posed_vertices(ri, frame=frame, pose_scope_sha256=pose_scope_sha256,
                                                frame_scope_sha256=frame_scope_sha256),
                            self._q["faces"], face_ids, barycentric)

    def iter_poses(self, *, frame="source"):
        for i in range(len(self._q["source_states"])):
            yield i, self.posed_vertices(i, frame=frame)


def _mars_transform(root, frame, binding):
    """Only an external trust-root-bound explicit coordinate witness."""
    if frame is None:
        return None
    _need(isinstance(frame, dict) and frame.get("state") == "VERIFIED_SOURCE_TO_MARS"
          and frame.get("source_scope_sha256") == binding.source_scope_sha256
          and _hex(frame.get("evidence_sha256")) and isinstance(frame.get("evidence_file"), str)
          and type(frame.get("evidence_bytes")) is int and 0 < frame["evidence_bytes"] <= 65536,
          "MARS_FRAME_AUTHORITY")
    content = _read(root, frame["evidence_file"], frame["evidence_sha256"], frame["evidence_bytes"], limit=65536)
    def pairs(items):
        o = {}
        for k, v in items:
            _need(k not in o, "MARS_FRAME_WITNESS_DUPLICATE_KEY")
            o[k] = v
        return o
    witness = json.loads(content, object_pairs_hook=pairs)
    _need(isinstance(witness, dict) and witness.get("schema") == FRAME_WITNESS_SCHEMA
          and witness.get("source_scope_sha256") == binding.source_scope_sha256
          and witness.get("source_only") is True and witness.get("training_admission") is False
          and witness.get("production_admission") is False and witness.get("state") == frame["state"]
          and witness.get("matrix") == frame.get("matrix"), "MARS_FRAME_WITNESS")
    raw = frame.get("matrix")
    _need(isinstance(raw, list) and len(raw) == 4 and all(isinstance(r, list) and len(r) == 4 for r in raw)
          and all(type(t) in (int, float) for r in raw for t in r), "MARS_FRAME")
    T = np.array(raw, np.float64)
    _affine(T, (4, 4), "MARS_FRAME")
    A = T[:3, :3]; scale = np.linalg.norm(A, ord="fro")/np.sqrt(3.)
    _need(scale > 0 and np.isfinite(scale), "MARS_FRAME")
    R = A/scale
    _need(np.linalg.det(R) > 0 and np.allclose(R.T@R, np.eye(3), atol=1e-10, rtol=0),
          "MARS_FRAME_PROPER_SIMILARITY")
    return T


def multi_skin_witness_array_sha256(value):
    """Exact byte/shape/dtype binding for externally checked source arrays.

    The digest is not itself independent source verification. Supply a
    witness derived from checked original source, never self-authorize by
    hashing arbitrary packet arrays. No normalization or slot sorting.
    """
    a = np.asarray(value)
    _need(not a.dtype.hasobject and a.dtype.fields is None, "MULTI_SKIN_WITNESS_ARRAY")
    h = sha256()
    h.update(b"MARS_TYPED_MULTI_SKIN_ARRAY_V1\0")
    h.update(json.dumps([a.dtype.str, list(a.shape)], separators=(",", ":")).encode("ascii"))
    h.update(b"\0")
    h.update(np.ascontiguousarray(a).view(np.uint8))
    return h.hexdigest()


def _canonical_skin_array_sha256(value, dtype, index=None):
    """Canonical little-endian semantic byte digest; bounded chunk mapping."""
    a = np.asarray(value)
    dtype = np.dtype(dtype)
    shape = a.shape if index is None else (len(index), *a.shape[1:])
    h = sha256()
    h.update(b"MARS_TYPED_MULTI_SKIN_CANONICAL_ARRAY_V1\0")
    h.update(json.dumps([dtype.str, list(shape)], separators=(",", ":")).encode("ascii"))
    h.update(b"\0")
    for i in range(0, shape[0], 65536):
        sl = slice(i,i+65536)
        chunk = a[sl] if index is None else a[index[sl]]
        h.update(np.ascontiguousarray(chunk, dtype=dtype).view(np.uint8))
    return h.hexdigest()


def multi_skin_witness_semantic_sha256(q):
    """Canonical source slot and CSR digests, independent of flat slot order.

    Input must be independently verified and domain checked. Physical slots
    are ordered by skin/local-slot for this digest only. Material rows and
    positive CSR influence order are NOT changed; each flat column is
    represented by its true skin/local-slot address. Exact packet array
    digests remain required separately (including original dtype/bytes).
    """
    si, sl = q["source_skin_slot_skin_id"], q["source_skin_slot_index"]
    order = np.lexsort((sl,si))
    slot = {name:_canonical_skin_array_sha256(q[name],dtype,order)
            for name,dtype in (("source_skin_slot_skin_id","<i8"),("source_skin_slot_index","<i8"),
                               ("source_skin_palette","<i8"),("source_inverse_bind","<f8"))}
    csr = {name:_canonical_skin_array_sha256(q[name],dtype)
           for name,dtype in (("source_vertex_address","<i8"),("source_vertex_skin_id","<i8"),
                              ("source_skin_indptr","<i8"),("source_skin_raw_values","<f8"))}
    col = q["source_skin_columns"]
    csr["positive_slot_skin_id"] = _canonical_skin_array_sha256(si,"<i8",col)
    csr["positive_slot_local_index"] = _canonical_skin_array_sha256(sl,"<i8",col)
    return dict(slot_semantic_sha256=_scope_digest("MARS_TYPED_MULTI_SKIN_SLOT_V1",**slot),
                raw_csr_semantic_sha256=_scope_digest("MARS_TYPED_MULTI_SKIN_CSR_V1",**csr))


def _multi_skin_witness(root, request, q, binding):
    # Separate caller pin, not a boolean or a manifest-embedded opt-in. The
    # external caller owns independent source-audit authority and must supply
    # the exact independently checked witness file. No source extraction in
    # this source replay loader.
    _need(isinstance(request, dict) and set(request)=={"file","sha256","bytes"}
          and isinstance(request["file"], str) and _hex(request["sha256"])
          and type(request["bytes"]) is int and 0 < request["bytes"] <= MAX_MULTI_SKIN_WITNESS_BYTES,
          "MULTI_SKIN_WITNESS_PIN")
    content = _read(root, request["file"], request["sha256"], request["bytes"],
                    limit=MAX_MULTI_SKIN_WITNESS_BYTES)
    def pairs(items):
        out = {}
        for k, v in items:
            _need(k not in out, "MULTI_SKIN_WITNESS_DUPLICATE_KEY")
            out[k] = v
        return out
    def reject(raw):
        raise ValueError("MARS_TYPED_SOURCE_MULTI_SKIN_WITNESS_NONINTEGER")
    try:
        witness = json.loads(content, object_pairs_hook=pairs, parse_float=reject, parse_constant=reject)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError("MARS_TYPED_SOURCE_MULTI_SKIN_WITNESS_JSON") from exc
    fields = {"schema", "state", "source_only", "teacher_admission", "training_admission",
              "production_admission", "legal_control_claim", "source_sha256",
              "source_manifest_sha256", "packet_sha256", "source_scope_sha256",
              "source_audit_sha256", "source_normalization_policy_receipt_sha256",
              "source_replay_evidence_sha256", "normalization", "mesh_node_skin_rows",
              "skin_slot_counts", "array_sha256", "semantic_sha256"}
    _need(isinstance(witness,dict) and set(witness)==fields
          and witness["schema"] == MULTI_SKIN_WITNESS_SCHEMA
          and witness["state"] == "VERIFIED_SOURCE_NAMESPACE_AND_RAW_WEIGHT_POLICY"
          and witness["source_only"] is True
          and all(witness[x] is False for x in ("teacher_admission","training_admission",
                                              "production_admission","legal_control_claim"))
          and witness["source_sha256"] == binding.source_sha256
          and witness["source_manifest_sha256"] == binding.manifest_sha256
          and witness["packet_sha256"] == binding.packet_sha256
          and witness["source_scope_sha256"] == binding.source_scope_sha256
          and all(_hex(witness[k]) for k in ("source_audit_sha256",
                    "source_normalization_policy_receipt_sha256","source_replay_evidence_sha256"))
          and witness["normalization"] == MULTI_SKIN_NORMALIZATION,
          "MULTI_SKIN_WITNESS_SCOPE")
    ar = witness["array_sha256"]
    _need(isinstance(ar,dict) and set(ar)==set(MULTI_SKIN_WITNESS_ARRAYS)
          and all(_hex(ar[k]) and ar[k]==multi_skin_witness_array_sha256(q[k])
                  for k in MULTI_SKIN_WITNESS_ARRAYS), "MULTI_SKIN_WITNESS_ARRAY_BINDING")
    namespace, counts = np.unique(q["source_skin_slot_skin_id"],return_counts=True)
    want_counts = np.column_stack((namespace,counts)).tolist()
    got_counts = witness["skin_slot_counts"]
    _need(isinstance(got_counts,list) and len(got_counts)==len(want_counts)
          and all(isinstance(row,list) and len(row)==2 and all(type(v) is int for v in row)
                  for row in got_counts)
          and got_counts==want_counts, "MULTI_SKIN_WITNESS_SLOT_COUNTS")
    sem = witness["semantic_sha256"]
    _need(isinstance(sem,dict) and set(sem)=={"slot_semantic_sha256","raw_csr_semantic_sha256"}
          and all(_hex(v) for v in sem.values())
          and sem==multi_skin_witness_semantic_sha256(q), "MULTI_SKIN_WITNESS_SEMANTIC_BINDING")
    # Exact original raw mesh-node -> authored skin namespace (or -1 for
    # nonskin mesh node). No mixed or invented per-row owner under one raw
    # mesh node is admitted by this conservative v3 opt-in.
    mesh = witness["mesh_node_skin_rows"]
    va = q["source_vertex_address"][:,0]
    nodes, ix = np.unique(va, return_inverse=True)
    _need(isinstance(mesh,list) and len(mesh)==len(nodes)
          and all(isinstance(row,list) and len(row)==2 and
                  all(type(v) is int and -1 <= v <= 2**63-1 for v in row) for row in mesh),
          "MULTI_SKIN_WITNESS_MESH_NAMESPACE")
    mapping = np.array(mesh, dtype=np.int64)
    _need(np.array_equal(mapping[:,0], nodes)
          and np.all(np.isin(mapping[:,1], np.r_[-1,np.unique(q["source_skin_slot_skin_id"])]))
          and np.array_equal(mapping[ix,1], q["source_vertex_skin_id"]),
          "MULTI_SKIN_WITNESS_MESH_NAMESPACE")
    return replace(binding, multi_skin_witness_sha256=request["sha256"],
                   multi_skin_source_audit_sha256=witness["source_audit_sha256"],
                   multi_skin_normalization_policy_sha256=witness["source_normalization_policy_receipt_sha256"],
                   multi_skin_replay_evidence_sha256=witness["source_replay_evidence_sha256"])


def _load(root, actor, *, source_manifest_sha256, purpose, multi_skin_witness=None):
    """Explicit externally pinned typed source-only load, never Factory admission.
    Manifest supplies typed authority; the legacy actor packet remains unchanged."""
    _need(type(purpose) is str and purpose == SOURCE_PURPOSE, "PURPOSE_HOLD")
    _need(isinstance(actor, str) and actor not in ("", ".", "..")
          and Path(actor).name == actor and "/" not in actor and "\\" not in actor, "ACTOR_ADDRESS")
    root = Path(root); m = _manifest(root, source_manifest_sha256)
    _need(m.get("schema") == TYPED_SOURCE_SCHEMA and m.get("source_only") is True
          and all(m.get(k) is False for k in ("teacher_admission", "training_admission", "production_admission", "legal_control_claim")), "MANIFEST_SCHEMA")
    actors = m.get("actors")
    _need(isinstance(actors, dict) and actor in actors and isinstance(actors[actor], dict), "UNKNOWN_ACTOR")
    rec = actors[actor]; ver = rec.get("version")
    _need(type(ver) is int and ver in (1, 2, 3) and _hex(rec.get("source_sha256"))
          and _hex(rec.get("sha256")) and type(rec.get("bytes")) is int
          and 0 < rec["bytes"] <= MAX_PACKET_BYTES and isinstance(rec.get("file"), str), "PACKET_MANIFEST")
    q = _read_fields(_packet(root, rec["file"], rec), ver)
    _validate_base(q, ver, rec["source_sha256"])
    q = _upgrade(q, ver, rec.get("legacy_single_skin_audit"))
    if multi_skin_witness is not None:
        _need(ver == 3, "MULTI_SKIN_WITNESS_VERSION")
    _validate_morph(q, allow_multi_skin=multi_skin_witness is not None)
    groups = _host_groups(q, ver)
    # Bind exact packet bytes and original ordered row/pose scope. Frame is
    # separately bound by the caller-authenticated manifest (no circular hash).
    fields = dict(actor=actor, packet=rec["sha256"], source=rec["source_sha256"])
    scope = _scope_digest("MARS_TYPED_SOURCE_SCOPE_V1", **fields)
    binding = TypedSourceBinding(actor, rec["sha256"], source_manifest_sha256, rec["source_sha256"], scope,
                                 _scope_digest("MARS_TYPED_FACE_CORNER_SCOPE_V1", **fields),
                                 _scope_digest("MARS_TYPED_POSE_SCOPE_V1", **fields))
    if multi_skin_witness is not None:
        binding = _multi_skin_witness(root, multi_skin_witness, q, binding)
    frame = _mars_transform(root, rec.get("mars_frame"), binding)
    # Raw address tokens stay stable through an authorized frame rebind.
    # Coordinate-bearing observations must pin the independent frame token,
    # with authenticated manifest, exact transform, and witness provenance.
    coordinate = dict(source_scope=scope, manifest=source_manifest_sha256)
    fs = lambda kind, matrix, evidence: _scope_digest(
        "MARS_TYPED_COORDINATE_FRAME_SCOPE_V1", **coordinate,
        kind=kind, transform=matrix.tolist(), evidence=evidence)
    binding = replace(
        binding,
        source_frame_scope_sha256=fs("source", np.eye(4), rec["sha256"]),
        historical_frame_scope_sha256=fs("historical", q["source_historical_transform"].astype(np.float64), rec["sha256"]),
        mars_frame_scope_sha256=None if frame is None else fs("mars", frame, rec["mars_frame"]["evidence_sha256"]),
    )
    obj = MarsTypedSourceOperatorV1(q, ver, binding, groups, frame, token=_CONSTRUCTION_TOKEN)
    ref = obj.posed_vertices(int(q["reference_state_index"]), frame="source")
    claimed = q["reference_world_xyz"]
    # Compare differences before chart translation, so large origins cannot
    # cancel an incorrect source reference. Preserve both native-relative and
    # historical host-coordinate evidence; neither is a canonical MARS proof.
    native_delta = ref-claimed
    hist_delta = native_delta @ q["source_historical_transform"][:3, :3].T
    relative = np.linalg.norm(native_delta, axis=1) / (1. + np.linalg.norm(claimed, axis=1))
    _need(np.isfinite(relative).all() and np.isfinite(hist_delta).all()
          and np.max(relative, initial=0.) <= 2e-5
          and np.max(np.linalg.norm(hist_delta, axis=1), initial=0.) <= 2e-5, "REFERENCE_REPLAY")
    if frame is not None:
        v = obj.posed_vertices(int(q["reference_state_index"]), frame="mars")
        _need(np.all((v >= -.5) & (v <= .5)), "MARS_REFERENCE_FRAME_DOMAIN")
    return obj


def load_mars_typed_source_v1(root, actor, *, source_manifest_sha256, purpose, multi_skin_witness=None):
    """Load an externally pinned legacy typed replay packet, failing closed.

    This public source-only API does not expose training or actor admission.
    Malformed array shapes, NPZ/NPY headers and missing fields become an
    explicit rejected packet, not a fallback to a different source reader.
    Default multi-skin remains HOLD. Optional multi_skin_witness is a
    separate externally pinned independently checked v3 namespace and
    raw-weight normalization witness; it cannot confer training, frame,
    native W32/R64, or product authority.
    """
    try:
        return _load(root, actor, source_manifest_sha256=source_manifest_sha256, purpose=purpose,
                     multi_skin_witness=multi_skin_witness)
    except (OSError, KeyError, IndexError, TypeError, OverflowError, zipfile.BadZipFile, np.linalg.LinAlgError) as exc:
        raise ValueError("MARS_TYPED_SOURCE_MALFORMED_PACKET") from exc
