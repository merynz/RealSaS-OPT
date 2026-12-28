"""Opt-in proper-similarity coordinate views, not canonical packet rewrites.

The source material/graph/weight/G addresses retain their original domain.
A coordinate view is bound to independent evidence and a separate frame token.
No source-to-image estimate, G channel transform or Factory admission occurs.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import re

import numpy as np

from .mars_source_core_v1 import (
    MarsSourceCoreV1, SOURCE_PURPOSE, _hex, _immutable_array, _scope_digest,
)

FRAME_VIEW_SCHEMA = "MARS_SOURCE_COORDINATE_VIEW_WITNESS_V1"
MIN_SCALE = 1e-8
MAX_SCALE = 1e8
MAX_TRANSLATION = 1e8
_GEOMETRY_TOL = 1e-10
_MAX_WITNESS_BYTES = 1 << 16
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def _need(condition, reason):
    if not condition:
        raise ValueError("MARS_SOURCE_FRAME_" + reason)


def _real_array(a, trailing, reason):
    v = np.asarray(a)
    _need(v.dtype.kind in "iuf" and v.ndim >= len(trailing) and
          v.shape[-len(trailing):] == trailing and np.isfinite(v).all(), reason)
    with np.errstate(over="ignore", invalid="ignore"):
        v = v.astype(np.float64, copy=False)
    _need(np.isfinite(v).all(), reason)
    return v


def _finite(a, reason):
    _need(np.isfinite(a).all(), reason)
    return a


def _affine(a):
    v = np.asarray(a)
    _need(v.ndim >= 2 and v.shape[-2:] in ((3,4),(4,4)), "AFFINE_SHAPE")
    v = _real_array(v, v.shape[-2:], "AFFINE_DOMAIN")
    compact = v.shape[-2] == 3
    if compact:
        h = np.broadcast_to(np.eye(4), (*v.shape[:-2],4,4)).copy()
        h[..., :3, :] = v
    else:
        _need(np.all(v[...,3,:] == [0.,0.,0.,1.]), "AFFINE_HOMOGENEOUS")
        h = v
    return h, compact


def _conjugate(a, h, inv):
    x, compact = _affine(a)
    with np.errstate(over="ignore", invalid="ignore"):
        y = h @ x @ inv
    _finite(y, "NONFINITE_AFFINE_RESULT")
    # Both multiplying maps are affine. Do not repair arbitrary/projective
    # inputs, which have already been rejected.
    _need(np.all(y[...,3,:] == [0.,0.,0.,1.]), "AFFINE_HOMOGENEOUS_RESULT")
    return y[...,:3,:] if compact else y


@dataclass(frozen=True, init=False)
class ProperSimilarityV1:
    """Finite positive uniform scale, proper rotation and translation.

    No SVD projection or implicit normalization. Bounds are numerical
    preconditions of this public coordinate-view implementation, not
    product limits on raw authored source coordinates.
    """
    matrix: np.ndarray
    inverse_matrix: np.ndarray
    linear: np.ndarray
    inverse_linear: np.ndarray
    rotation: np.ndarray
    scale: float

    def __init__(self, matrix):
        h = _real_array(matrix,(4,4),"MATRIX_DOMAIN")
        _need(h.shape == (4,4) and np.array_equal(h[3],[0.,0.,0.,1.]),
              "MATRIX_HOMOGENEOUS")
        l = h[:3,:3]
        # Bound prior to squaring or inversion.
        _need(np.max(np.abs(l)) <= MAX_SCALE and
              np.max(np.abs(h[:3,3])) <= MAX_TRANSLATION, "MATRIX_BOUNDS")
        s = float(np.linalg.norm(l, ord="fro")/math.sqrt(3.))
        _need(math.isfinite(s) and MIN_SCALE <= s <= MAX_SCALE, "SCALE_BOUNDS")
        q = l/s
        _need(np.max(np.abs(q.T@q-np.eye(3))) <= _GEOMETRY_TOL and
              abs(float(np.linalg.det(q))-1.) <= _GEOMETRY_TOL,
              "NOT_PROPER_SIMILARITY")
        # Invert the supplied linear matrix, rather than replacing its
        # rotation by a nearby projected SO(3) matrix.
        il = np.linalg.inv(l)
        ti = -il@h[:3,3]
        _need(np.isfinite(il).all() and np.isfinite(ti).all() and
              np.max(np.abs(ti)) <= MAX_TRANSLATION, "INVERSE_BOUNDS")
        _need(np.max(np.abs(il@l-np.eye(3))) <= _GEOMETRY_TOL, "INVERSE_CLOSURE")
        inv=np.eye(4);inv[:3,:3]=il;inv[:3,3]=ti
        ml=np.eye(4);ml[:3,:3]=l
        mil=np.eye(4);mil[:3,:3]=il
        for k, v in (("matrix",h),("inverse_matrix",inv),("linear",ml),
                     ("inverse_linear",mil),("rotation",q)):
            object.__setattr__(self,k,_immutable_array(v))
        object.__setattr__(self,"scale",s)

    def points(self, points):
        x = _real_array(points,(3,),"POINT_DOMAIN")
        with np.errstate(over="ignore",invalid="ignore"):
            y = x @ self.matrix[:3,:3].T + self.matrix[:3,3]
        return _finite(y,"NONFINITE_POINT_RESULT")

    def inverse_points(self, points):
        x = _real_array(points,(3,),"POINT_DOMAIN")
        with np.errstate(over="ignore",invalid="ignore"):
            # Subtract first, avoiding an unnecessary large cancellation
            # between inverse transformed points and inverse translation.
            y = (x-self.matrix[:3,3]) @ self.inverse_matrix[:3,:3].T
        return _finite(y,"NONFINITE_INVERSE_POINT_RESULT")

    def vectors(self, vectors):
        v = _real_array(vectors,(3,),"VECTOR_DOMAIN")
        with np.errstate(over="ignore",invalid="ignore"):
            y = v @ self.matrix[:3,:3].T
        return _finite(y,"NONFINITE_VECTOR_RESULT")

    def unit_normals(self, normals):
        n = _real_array(normals,(3,),"NORMAL_DOMAIN")
        _need(np.all(np.max(np.abs(n),axis=-1) <= 1.+1e-6) and
              np.all(np.abs(np.linalg.norm(n,axis=-1)-1.) <= 1e-6),
              "NORMAL_NOT_UNIT")
        return _finite(n@self.rotation.T,"NONFINITE_NORMAL_RESULT")

    def oriented_area_vectors(self, area_vectors):
        n = _real_array(area_vectors,(3,),"AREA_VECTOR_DOMAIN")
        with np.errstate(over="ignore",invalid="ignore"):
            y = self.scale**2*(n@self.rotation.T)
        return _finite(y,"NONFINITE_AREA_VECTOR_RESULT")

    def skin_affines(self, transforms):
        """Coordinate-frame conjugation H T H^-1, including finite singular T."""
        return _conjugate(transforms,self.matrix,self.inverse_matrix)

    def replay_local_deltas(self, deltas):
        """H_j=[I,p_j] replay gauge: conjugate by linear-only L, not H.

        This is deliberately not a conversion of authored local TRS or IBM.
        For raw authored source operators apply the coordinate view to final
        posed points instead.
        """
        return _conjugate(deltas,self.linear,self.inverse_linear)


def _camera13(cameras):
    c = _real_array(cameras,(13,),"CAMERA13_DOMAIN")
    b = c[...,3:12].reshape(*c.shape[:-1],3,3)
    _need(np.all(np.abs(b) <= 1.+1e-6) and
          np.all(np.abs(b@np.swapaxes(b,-1,-2)-np.eye(3)) <= 1e-6) and
          np.all(np.abs(np.linalg.det(b)-1.) <= 1e-6),
          "CAMERA13_BASIS")
    _need(np.all((c[...,12] >= MIN_SCALE)&(c[...,12] <= MAX_SCALE)),
          "CAMERA13_EXTENT")
    return c


def transform_camera13_v1(cameras, similarity):
    """Position, right/up/view unit-axis rows, orthographic half-extent.

    The last coordinate of project_camera13_v1 is metric signed view depth.
    UV is invariant under a simultaneous positive proper similarity; depth
    scales by s. Camera order and IDs are caller-owned and not inferred.
    """
    _need(isinstance(similarity,ProperSimilarityV1),"SIMILARITY_REQUIRED")
    c = _camera13(cameras)
    o = np.empty_like(c)
    o[...,:3] = similarity.points(c[...,:3])
    b = c[...,3:12].reshape(*c.shape[:-1],3,3)
    o[...,3:12]=(b@similarity.rotation.T).reshape(*c.shape[:-1],9)
    o[...,12]=similarity.scale*c[...,12]
    return _camera13(o)


def project_camera13_v1(points, camera):
    """Project points to one camera; output (..., u, v, metric depth)."""
    x = _real_array(points,(3,),"POINT_DOMAIN")
    c = _camera13(camera)
    _need(c.shape==(13,),"SINGLE_CAMERA_REQUIRED")
    with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
        out=(x-c[:3])@c[3:12].reshape(3,3).T
        out=out/np.array([c[12],c[12],1.])
    return _finite(out,"NONFINITE_PROJECTED_POINT")


def reorder_camera13_v1(cameras, new_to_old):
    """An explicit bijective camera correspondence; no automatic front choice."""
    c=_camera13(cameras)
    i=np.asarray(new_to_old)
    _need(c.ndim==2 and i.ndim==1 and i.shape==(len(c),) and
          i.dtype.kind in "iu" and np.array_equal(np.sort(i),np.arange(len(c))),
          "CAMERA_REORDER_BIJECTION")
    return c[i]


def source_base_frame_scope_sha256_v1(source, frame="source"):
    """Return identity of the already verified input coordinate frame.

    Core V1's stored coordinates are its native source/MARS chart, not a
    claim about a raw authoring frame. Typed C1 has distinct source,
    historical and optionally verified MARS frames.
    """
    if isinstance(source,MarsSourceCoreV1):
        _need(frame=="source" and source.source_binding is not None and
              source.M_packet is not None and source.A_packet is not None and
              source.G_address is not None and source.local_motion_packet is not None and
              source.purpose==SOURCE_PURPOSE,"CORE_SOURCE_FRAME")
        return _scope_digest("MARS_CORE_NATIVE_COORDINATE_SCOPE_V1",
                             source_scope=source.source_binding.source_scope_sha256)
    # The corrected owner has the same material/pose addresses but a distinct
    # authenticated replay operator. Do not reuse the old core frame witness.
    from .mars_source_bind_moment_v1 import SourceBindMomentV1, PURPOSE as MOMENT_PURPOSE
    if isinstance(source,SourceBindMomentV1):
        _need(frame=="source" and source.purpose==MOMENT_PURPOSE,"MOMENT_SOURCE_FRAME")
        b=source.source_binding
        return _scope_digest("MARS_SOURCE_BIND_MOMENT_NATIVE_FRAME_SCOPE_V1",
                             source_scope=b.source_scope_sha256,
                             moment_scope=b.moment_scope_sha256)
    # Import lazily so the pure geometry primitive has no dependency on
    # typed operator loading, and neither source owner depends on this view.
    from .mars_typed_source_operator_v1 import MarsTypedSourceOperatorV1
    _need(isinstance(source,MarsTypedSourceOperatorV1) and
          source.purpose==SOURCE_PURPOSE,"SOURCE_OWNER")
    return source.frame_scope_sha256(frame)


def _witness(data, pin):
    _need(type(data) is bytes and 0<len(data)<=_MAX_WITNESS_BYTES and
          _hex(pin) and sha256(data).hexdigest()==pin,"WITNESS_PIN")
    def pairs(items):
        out={}
        for k,v in items:
            _need(k not in out,"WITNESS_DUPLICATE_KEY");out[k]=v
        return out
    def finite(s):
        v=float(s);_need(math.isfinite(v),"WITNESS_NONFINITE");return v
    def bad(s):
        raise ValueError("MARS_SOURCE_FRAME_WITNESS_NONFINITE")
    try:
        q=json.loads(data,object_pairs_hook=pairs,parse_float=finite,parse_constant=bad)
    except (UnicodeDecodeError,json.JSONDecodeError) as e:
        raise ValueError("MARS_SOURCE_FRAME_WITNESS_JSON") from e
    fields={"schema","status","source_scope_sha256","base_frame",
            "base_frame_scope_sha256","frame_name","matrix","source_purpose",
            "canonical_frame_admission","teacher_admission","training_admission",
            "production_admission"}
    _need(isinstance(q,dict) and set(q)==fields and q["schema"]==FRAME_VIEW_SCHEMA and
          q["status"]=="COORDINATE_VIEW_ONLY" and q["source_purpose"]==SOURCE_PURPOSE and
          all(q[k] is False for k in ("canonical_frame_admission","teacher_admission",
                                     "training_admission","production_admission")),
          "WITNESS_SCOPE")
    matrix=q["matrix"]
    _need(isinstance(matrix,list) and len(matrix)==4 and
          all(isinstance(row,list) and len(row)==4 and
              all(type(v) in (int,float) for v in row) for row in matrix),
          "WITNESS_MATRIX")
    return q


@dataclass(frozen=True,init=False)
class SourceCoordinateViewV1:
    """Explicit coordinate-only view of a verified source owner.

    The independent witness binds the base source packet and base coordinate
    frame; the output frame token is not a new material/pose address token.
    No public method re-encodes a source packet, reallocates addresses, or
    claims transformed native G features.
    """
    source: object
    similarity: ProperSimilarityV1
    source_scope_sha256: str
    base_frame: str
    base_frame_scope_sha256: str
    frame_name: str
    witness_sha256: str
    frame_scope_sha256: str

    def __init__(self,source,*,witness_bytes,witness_sha256):
        q=_witness(witness_bytes,witness_sha256)
        base=q["base_frame"]
        _need(isinstance(base,str) and isinstance(q["frame_name"],str) and
              _NAME.fullmatch(q["frame_name"]) is not None,"FRAME_NAME")
        old=source_base_frame_scope_sha256_v1(source,base)
        scope=source.source_binding.source_scope_sha256
        _need(q["source_scope_sha256"]==scope and q["base_frame_scope_sha256"]==old and
              _hex(scope) and _hex(old),"WITNESS_BINDING")
        sim=ProperSimilarityV1(q["matrix"])
        token=_scope_digest("MARS_SOURCE_COORDINATE_VIEW_SCOPE_V1",
                            source_scope=scope,base_scope=old,base_frame=base,
                            frame_name=q["frame_name"],witness=witness_sha256)
        for k,v in (("source",source),("similarity",sim),("source_scope_sha256",scope),
                    ("base_frame",base),("base_frame_scope_sha256",old),
                    ("frame_name",q["frame_name"]),("witness_sha256",witness_sha256),
                    ("frame_scope_sha256",token)):
            object.__setattr__(self,k,v)

    @property
    def source_binding(self):
        return self.source.source_binding

    def require_frame_scope(self, expected):
        _need(_hex(expected) and expected==self.frame_scope_sha256,"VIEW_FRAME_SCOPE")

    def _core(self):
        _need(isinstance(self.source,MarsSourceCoreV1),"CORE_REPLAY_GAUGE_REQUIRED")
        return self.source

    def material_vertices(self,*,frame_scope_sha256):
        self.require_frame_scope(frame_scope_sha256)
        return self.similarity.points(self._core().vertices)

    def joint_pivots(self,*,frame_scope_sha256):
        self.require_frame_scope(frame_scope_sha256)
        return self.similarity.points(self._core().joints)

    def skin_affines(self,*,frame_scope_sha256):
        self.require_frame_scope(frame_scope_sha256)
        return self.similarity.skin_affines(self._core().pose_transforms)

    def replay_local_deltas(self,*,frame_scope_sha256):
        self.require_frame_scope(frame_scope_sha256)
        return self.similarity.replay_local_deltas(self._core().local_motion_packet.delta_local)

    def posed_vertices(self,pose_index,*,frame_scope_sha256,pose_scope_sha256=None,
                       moment_scope_sha256=None):
        self.require_frame_scope(frame_scope_sha256)
        src=self.source
        from .mars_source_bind_moment_v1 import SourceBindMomentV1
        if isinstance(src,SourceBindMomentV1):
            y=src.posed_vertices(pose_index,moment_scope_sha256=moment_scope_sha256,
                                 pose_scope_sha256=pose_scope_sha256)
            return self.similarity.points(y)
        _need(moment_scope_sha256 is None,"UNEXPECTED_MOMENT_SCOPE")
        if isinstance(src,MarsSourceCoreV1):
            y=src.posed_vertices(pose_index,pose_scope_sha256=pose_scope_sha256)
        else:
            y=src.posed_vertices(pose_index,frame=self.base_frame,
                                 frame_scope_sha256=self.base_frame_scope_sha256,
                                 pose_scope_sha256=pose_scope_sha256)
        return self.similarity.points(y)

    def surface_points(self,face_ids,barycentric,*,pose_index=None,
                       frame_scope_sha256,face_corner_scope_sha256=None,
                       pose_scope_sha256=None,moment_scope_sha256=None):
        self.require_frame_scope(frame_scope_sha256)
        src=self.source
        kw=dict(pose_index=pose_index,face_corner_scope_sha256=face_corner_scope_sha256,
                pose_scope_sha256=pose_scope_sha256)
        from .mars_source_bind_moment_v1 import SourceBindMomentV1
        if isinstance(src,SourceBindMomentV1):
            # Corner-first correction occurs in native source gauge; only
            # final material points are transported. Explicit pose required.
            return self.similarity.points(src.surface_points(
                face_ids,barycentric,moment_scope_sha256=moment_scope_sha256,**kw))
        _need(moment_scope_sha256 is None,"UNEXPECTED_MOMENT_SCOPE")
        if not isinstance(src,MarsSourceCoreV1):
            kw.update(frame=self.base_frame,frame_scope_sha256=self.base_frame_scope_sha256)
        return self.similarity.points(src.surface_points(face_ids,barycentric,**kw))

    def inverse_points(self,points,*,frame_scope_sha256):
        """Recover coordinates in the original base frame for native queries.

        This returns continuous coordinates, NOT a new discrete G cell or
        material occurrence. In particular, do not floor a decoded M point
        to replace its original stored cell; use the original link/masks.
        """
        self.require_frame_scope(frame_scope_sha256)
        return self.similarity.inverse_points(points)
