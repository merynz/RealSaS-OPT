"""Opt-in source-only Factory material scope, domain-frame and G binding.

An externally reviewed material-address policy is required. Scope types describe
source evidence, not predicted semantics or permissions. The typed source
operator remains authoritative for authored native slots, pose and geometry.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
import json
import numpy as np

HOST, PROP, MOUNTED, AUXILIARY, COMPANION, ENVIRONMENT, OUTLINE, COINCIDENT, GEOMETRY_ONLY = range(9)
PHYSICAL = frozenset((HOST, PROP, MOUNTED, AUXILIARY, COMPANION, GEOMETRY_ONLY))
MECHANICAL = PHYSICAL - {GEOMETRY_ONLY}
MAX_DOMAINS = 256
MAX_FACES = 4_000_000
MAX_VERTICES = 2_000_000


def _need(cond, reason):
    if not cond:
        raise ValueError("MARS_FACTORY_SCOPE_" + reason)


def _pin(s):
    return isinstance(s, str) and len(s) == 64 and all(x in "0123456789abcdef" for x in s)


def _immutable(x):
    a = np.ascontiguousarray(x)
    return np.frombuffer(a.tobytes(), dtype=a.dtype).reshape(a.shape)


def _int(a, shape):
    return isinstance(a, np.ndarray) and a.dtype.kind in "iu" and a.shape == shape


def _real(a, shape):
    return isinstance(a, np.ndarray) and a.dtype.kind == "f" and a.shape == shape and np.isfinite(a).all()


def policy_sha256(source_scope_sha256, face_corner_scope_sha256, face_address, face_domain, domain_kind):
    """Digest an externally reviewed exact occurrence policy, not its authority."""
    _need(_pin(source_scope_sha256) and _pin(face_corner_scope_sha256), "SCOPE_PIN")
    h = sha256(b"MARS_FACTORY_SCOPE_POLICY_V1\0")
    h.update(bytes.fromhex(source_scope_sha256)); h.update(bytes.fromhex(face_corner_scope_sha256))
    for a in (face_address, face_domain, domain_kind):
        _need(isinstance(a, np.ndarray) and a.dtype.kind in "iu" and a.size <= MAX_FACES*3, "POLICY_ARRAY")
        a = np.ascontiguousarray(a, dtype="<i8")
        h.update(json.dumps(list(a.shape), separators=(",", ":")).encode("ascii") + b"\0")
        h.update(a.tobytes())
    return h.hexdigest()


@dataclass(frozen=True)
class DomainSource:
    domain: int
    kind: int
    source_vertex_rows: np.ndarray
    source_face_rows: np.ndarray
    native_skin_direct: np.ndarray
    native_rigid_direct: np.ndarray
    native_ancestor_or_self: np.ndarray


@dataclass(frozen=True)
class SourceScopePartition:
    source_scope_sha256: str
    face_corner_scope_sha256: str
    policy_sha256: str
    face_domain: np.ndarray
    domain_kind: np.ndarray
    physical_face_rows: np.ndarray
    excluded_face_rows: np.ndarray
    domains: tuple[DomainSource, ...]
    source_only: bool = True
    training_admission: bool = False
    production_admission: bool = False
    semantic_holder_admission: bool = False


def _partition(q, source_scope_sha256, face_corner_scope_sha256, face_address,
               face_domain, domain_kind, expected_policy_sha256):
    """Internal core; q must already come from validated native typed source."""
    f = q["faces"]; va = q["source_vertex_address"]; fa = q["source_face_address"]
    n, nf = len(va), len(f)
    _need(0 < n <= MAX_VERTICES and 0 < nf <= MAX_FACES, "BUDGET")
    _need(_int(face_address, (nf, 3)) and np.array_equal(face_address, fa), "FACE_ADDRESS")
    _need(_int(face_domain, (nf,)) and isinstance(domain_kind, np.ndarray)
          and domain_kind.ndim == 1 and domain_kind.dtype.kind in "iu", "DOMAIN_SHAPE")
    nd = len(domain_kind)
    _need(0 < nd <= MAX_DOMAINS and np.all((face_domain >= 0)&(face_domain < nd))
          and np.array_equal(np.unique(face_domain), np.arange(nd))
          and np.all((domain_kind >= HOST)&(domain_kind <= GEOMETRY_ONLY))
          and np.count_nonzero(domain_kind == HOST) == 1, "DOMAIN_POLICY")
    digest = policy_sha256(source_scope_sha256, face_corner_scope_sha256, face_address,
                           face_domain, domain_kind)
    _need(_pin(expected_policy_sha256) and digest == expected_policy_sha256, "POLICY_PIN")
    ptr, col, weights = q["source_skin_indptr"], q["source_skin_columns"], q["source_skin_raw_values"]
    palette, parent, order = q["source_skin_palette"], q["source_parent"], q["source_topological_order"]
    rigid = q["rigid_source_node"]; rigid_host = q["rigid_host_node"]
    # Do not collapse raw slots with different inverse binds. This is only
    # *support membership*, never a substitute native deformation operator.
    _need(len(col)*nd <= 100_000_000 and len(parent)*nd <= 8_000_000, "SUPPORT_WORK_BUDGET")
    influence_row = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    result = []
    for d, kind in enumerate(domain_kind.tolist()):
        fi = np.flatnonzero(face_domain == d)
        vi = np.unique(f[fi])
        direct = np.zeros(len(parent), bool); rigid_direct = direct.copy()
        if kind in MECHANICAL:
            vselect = np.zeros(n, bool); vselect[vi] = True
            pos = vselect[influence_row] & (weights > 0)
            direct[palette[col[pos]]] = True
            for rr in (rigid[vi], rigid_host[vi]):
                rigid_direct[rr[rr >= 0]] = True
            # V3 graph-host controls are explicit source graph evidence.
            graph_host = q.get("rigid_graph_host_node")
            if graph_host is not None:
                rr = graph_host[vi]; rigid_direct[rr[rr >= 0]] = True
        ancestry = direct | rigid_direct
        for j in reversed(order):
            p = parent[j]
            if p >= 0 and ancestry[j]:
                ancestry[p] = True
        result.append(DomainSource(d, kind, _immutable(vi), _immutable(fi),
                                   _immutable(np.flatnonzero(direct)),
                                   _immutable(np.flatnonzero(rigid_direct)),
                                   _immutable(np.flatnonzero(ancestry))))
    physical = np.isin(domain_kind[face_domain], list(PHYSICAL))
    return SourceScopePartition(source_scope_sha256, face_corner_scope_sha256, digest,
                                _immutable(face_domain), _immutable(domain_kind), _immutable(np.flatnonzero(physical)),
                                _immutable(np.flatnonzero(~physical)), tuple(result))


def partition_typed_source_v1(operator, *, face_address, face_domain, domain_kind,
                              expected_policy_sha256):
    """Bind reviewed scope policy to an existing verified native source operator.

    An independent caller supplies the policy pin. All face occurrences must be
    assigned exactly once; exclusion never mutates the original operator.
    """
    from .mars_typed_source_operator_v1 import MarsTypedSourceOperatorV1
    _need(isinstance(operator, MarsTypedSourceOperatorV1), "VERIFIED_OPERATOR")
    b = operator.source_binding
    return _partition(operator.source, b.source_scope_sha256, b.face_corner_scope_sha256,
                      face_address, face_domain, domain_kind, expected_policy_sha256)


def _local_geometry(xyz, faces, fi, *, preserve_frame):
    vi = np.unique(faces[fi]); v = xyz[vi]
    if preserve_frame:
        center = np.zeros(3, np.float64); scale = 1.
        _need(np.max(np.abs(v)) <= .5000001, "HOST_FRAME_OUTSIDE_CUBE")
    else:
        center = (v.min(0)+v.max(0))/2
        extent = float(np.ptp(v, axis=0).max())
        _need(np.isfinite(extent) and extent > 0, "DEGENERATE_DOMAIN")
        scale = .98/extent
    local = (v-center)*scale
    _need(np.isfinite(local).all() and np.max(np.abs(local)) <= .5000001
          and np.max(np.abs(local/scale+center-v)) <= 2e-12, "FRAME_ROUNDTRIP")
    ff = np.searchsorted(vi, faces[fi])
    _need(np.array_equal(vi[ff], faces[fi]), "FACE_CORNER_REPLAY")
    return MappingProxyType(dict(source_vertex_rows=_immutable(vi), source_face_rows=_immutable(fi),
        xyz=_immutable(local), faces=_immutable(ff), host_xyz=_immutable(v),
        local_to_host_center=_immutable(center), host_to_local_scale=scale))


def host_frame_sha256(source_scope_sha256, frame_scope_sha256, scope_policy_sha256, similarity):
    """Exact external host-frame witness; it does NOT assert full-scene cube fit."""
    _need(all(_pin(v) for v in (source_scope_sha256, frame_scope_sha256, scope_policy_sha256))
          and _real(similarity,(4,4)) and np.array_equal(similarity[3],[0,0,0,1]), "FRAME_PIN")
    A=similarity[:3,:3]; scale=float(np.linalg.norm(A,ord="fro")/np.sqrt(3))
    _need(scale>0 and np.isfinite(scale), "FRAME_PROPER_SIMILARITY")
    R=A/scale
    _need(np.linalg.det(R)>0 and np.allclose(R.T@R,np.eye(3),rtol=0,atol=1e-10),
          "FRAME_PROPER_SIMILARITY")
    h=sha256(b"MARS_FACTORY_HOST_FRAME_V1\0")
    for v in (source_scope_sha256, frame_scope_sha256, scope_policy_sha256):
        h.update(bytes.fromhex(v))
    h.update(np.ascontiguousarray(similarity,dtype="<f8").tobytes())
    return h.hexdigest()


def shape_inputs_v1(operator, partition, *, source_frame_scope_sha256, expected_policy_sha256,
                    source_to_host_similarity, expected_host_frame_sha256):
    """Actual source geometry; externally pinned host gauge and untouched native replay.

    The existing typed operator's MARS-frame contract is unchanged (whole cube).
    Overflow uses a distinct host-frame witness bound to the verified source
    frame and reviewed policy. The source operator is never relabelled.
    """
    from .mars_typed_source_operator_v1 import MarsTypedSourceOperatorV1
    _need(isinstance(operator, MarsTypedSourceOperatorV1) and isinstance(partition, SourceScopePartition),
          "VERIFIED_OPERATOR")
    b = operator.source_binding
    _need(partition.source_scope_sha256 == b.source_scope_sha256 and
          partition.face_corner_scope_sha256 == b.face_corner_scope_sha256 and
          _pin(source_frame_scope_sha256) and operator.frame_scope_sha256("source") == source_frame_scope_sha256,
          "FRAME_SCOPE")
    q = operator.source
    partition = _partition(q, b.source_scope_sha256, b.face_corner_scope_sha256,
                           q["source_face_address"], partition.face_domain, partition.domain_kind,
                           expected_policy_sha256)
    _need(_pin(expected_host_frame_sha256) and expected_host_frame_sha256 ==
          host_frame_sha256(b.source_scope_sha256,source_frame_scope_sha256,
                            partition.policy_sha256,source_to_host_similarity), "HOST_FRAME_PIN")
    x = operator.posed_vertices(int(q["reference_state_index"]), frame="source",
                                pose_scope_sha256=b.pose_scope_sha256,
                                frame_scope_sha256=source_frame_scope_sha256)
    v = x @ source_to_host_similarity[:3,:3].T + source_to_host_similarity[:3,3]
    f = q["faces"]; host = next(d for d in partition.domains if d.kind == HOST)
    _need(np.isfinite(v).all() and np.max(np.abs(v[host.source_vertex_rows])) <= .5000001,
          "HOST_FRAME_OUTSIDE_CUBE")
    p = partition.physical_face_rows
    if np.max(np.abs(v[np.unique(f[p])])) <= .5000001:
        return MappingProxyType({"composite": _local_geometry(v,f,p,preserve_frame=True)})
    out = {"host": _local_geometry(v,f,host.source_face_rows,preserve_frame=True)}
    for d in partition.domains:
        if d.kind in PHYSICAL and d.kind != HOST:
            out[str(d.domain)] = _local_geometry(v,f,d.source_face_rows,preserve_frame=False)
    return MappingProxyType(out)


def exact_material_g_cells_v1(xyz, model_xyz, sparse_coords):
    """No nearest substitution. FP64 material and FP32 model addresses explicit."""
    n = len(xyz)
    _need(_real(xyz,(n,3)) and _real(model_xyz,(n,3)) and 0<n<=MAX_VERTICES
          and np.allclose(xyz,model_xyz,rtol=0,atol=3e-8)
          and isinstance(sparse_coords,np.ndarray) and sparse_coords.ndim==2
          and sparse_coords.dtype.kind in "iu" and sparse_coords.shape[1]==4
          and 0<len(sparse_coords)<=64**3 and np.all(sparse_coords[:,0]==0)
          and np.all((sparse_coords[:,1:]>=0)&(sparse_coords[:,1:]<64)), "G_ADDRESS")
    keys = np.ravel_multi_index(sparse_coords[:,1:].T,(64,64,64))
    _need(len(keys)==len(np.unique(keys)), "G_DUPLICATE_CELL")
    lut=np.full(64**3,-1,np.int32);lut[keys]=np.arange(len(keys),dtype=np.int32)
    def query(v):
        cell=np.floor((v+.5)*64).astype(np.int64)
        valid=np.all((cell>=0)&(cell<64),axis=1)
        idx=np.full(len(v),-1,np.int32);idx[valid]=lut[np.ravel_multi_index(cell[valid].T,(64,64,64))]
        return cell,idx
    a,i=query(xyz);f,j=query(model_xyz)
    return MappingProxyType({k:_immutable(v) for k,v in dict(material_cell=a,material_index=i,
         model_cell=f,model_index=j,common_exact=(i>=0)&(j>=0)&np.all(a==f,axis=1),
         material_exact=i>=0,model_exact=j>=0,cell_changed=np.any(a!=f,axis=1)).items()})


def transport_orthographic_camera_v1(camera13, similarity):
    """Proper global similarity, same normalized projection; no image/pose edit."""
    _need(_real(camera13,(13,)) and _real(similarity,(4,4))
          and np.array_equal(similarity[3], [0,0,0,1]) and camera13[12]>0, "CAMERA")
    A=similarity[:3,:3];scale=float(np.linalg.norm(A,ord="fro")/np.sqrt(3))
    _need(scale>0 and np.isfinite(scale),"CAMERA_SIMILARITY");R=A/scale
    _need(np.linalg.det(R)>0 and np.allclose(R.T@R,np.eye(3),rtol=0,atol=1e-10),"CAMERA_SIMILARITY")
    B=camera13[3:12].reshape(3,3)
    _need(np.allclose(B@B.T,np.eye(3),rtol=0,atol=1e-10),"CAMERA_BASIS")
    out=np.r_[A@camera13[:3]+similarity[:3,3],(B@R.T).ravel(),camera13[12]*scale]
    _need(np.isfinite(out).all() and out[12]>0,"CAMERA_NONFINITE")
    return _immutable(out)
