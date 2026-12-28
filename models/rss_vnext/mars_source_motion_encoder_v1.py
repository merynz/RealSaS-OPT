"""Source-only sampled local affine motion writer for MARS.SourceCore.v1.

The replay reference H_j=[I,p_j] is not the authored joint frame or IBM.
These functions store sampled local affine deltas in that explicit replay
gauge. There is no inferred control, DOF, joint limit, animation synthesis,
retargeting, or native glTF TRS reconstruction.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .mars_source_core_v1 import (
    MAX_MOTION_JOINT_STATES,
    MAX_PACKET_BYTES,
    ArticulationAddressPacket,
    LocalMotionPacket,
    decode_local_motion,
    _graph_order,
)
from .mars_source_articulation_encoder_v1 import encode_source_articulation_v1


class SourceMotionInputKind(str, Enum):
    REPLAY_GAUGE_LOCAL_DELTA = "REPLAY_GAUGE_LOCAL_DELTA"
    REPLAY_GAUGE_LOCAL_AFFINE = "REPLAY_GAUGE_LOCAL_AFFINE"
    SOURCE_SKIN_MATRICES_ORACLE = "SOURCE_SKIN_MATRICES_ORACLE"


@dataclass(frozen=True)
class SourceMotionDiagnostics:
    input_kind: SourceMotionInputKind
    poses: int
    graph_rows: int
    train_poses: int
    held_poses: int
    unassigned_poses: int
    storage_rounding_max_abs: float
    reference_motion_max_abs: float
    source_oracle_fk_max_abs: float | None
    maximum_inverted_parent_condition: float | None


@dataclass(frozen=True)
class EncodedSourceLocalMotion:
    """Existing local motion packet ABI and explicit non-admission provenance."""
    motion: LocalMotionPacket
    diagnostics: SourceMotionDiagnostics

    def npz_arrays(self) -> dict[str, np.ndarray]:
        p = self.motion
        return dict(delta_local=p.delta_local, reference_index=p.reference_index,
                    pose_ids=p.pose_ids, train_pose=p.train_pose, held_pose=p.held_pose)


def _require(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError("MARS_MOTION_ENCODER_" + label)


def _immutable(a: np.ndarray) -> np.ndarray:
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def _graph(articulation, source_node_ids, source_parent):
    _require(isinstance(articulation, ArticulationAddressPacket) and
             articulation.coordinates.material is False, "ARTICULATION_SCOPE")
    j = articulation.coordinates.decode()
    J = len(j)
    p, order = _graph_order(articulation.parent)
    _require(j.shape == (J,3) and p.shape == (J,), "ARTICULATION_SCOPE")
    ids = articulation.source_node_ids
    _require(isinstance(ids,np.ndarray) and ids.dtype.kind in "iu" and
             ids.shape == (J,) and np.all(ids >= 0) and
             np.all(ids <= np.iinfo(np.int64).max) and
             len(np.unique(ids)) == J, "SOURCE_NODE_IDS")
    _require(isinstance(source_node_ids,np.ndarray) and source_node_ids.dtype.kind in "iu" and
             source_node_ids.shape == (J,) and np.array_equal(source_node_ids,ids),
             "SOURCE_NODE_ROW_BINDING")
    _require(isinstance(source_parent,np.ndarray) and source_parent.dtype.kind in "iu" and
             source_parent.shape == (J,) and np.array_equal(source_parent,p),
             "SOURCE_PARENT_BINDING")
    return j,p,order


def _source_pivot_binding(raw_pivots, articulation, source_node_ids, source_parent):
    # The original raw pivot gauge for deriving local data must correspond
    # to this decoded A packet. Re-encode and compare all authoritative chart
    # arrays, including signed cells and exact precision escapes.
    enc = encode_source_articulation_v1(
        raw_pivots,source_parent,source_node_ids,articulation.role_candidate,
        bits=articulation.coordinates.bits,
    ).articulation.coordinates
    ref = articulation.coordinates
    names = ("cell","offset","escape_row","escape_xyz")
    if all(np.array_equal(getattr(enc,k),getattr(ref,k)) for k in names):
        # Historical default exact-value bind, unchanged.
        return
    # Nondefault packets can only replay caller-selected exact *raw* source
    # FP32 rows. Reject otherwise valid-looking decoded-gauge or incomplete
    # classes; a re-encode with the packet's explicit rows must reproduce the
    # entire canonical default-plus-request closure.
    rows = ref.escape_row
    xy = ref.escape_xyz
    J = len(raw_pivots)
    _require(isinstance(rows,np.ndarray) and rows.dtype == np.dtype("uint16") and
             rows.ndim == 1 and 0 < len(rows) <= J and np.all(rows < J) and
             np.all(rows[1:] > rows[:-1]) and
             isinstance(xy,np.ndarray) and xy.dtype == np.dtype("float32") and
             xy.shape == (len(rows),3) and
             xy.tobytes(order="C") == raw_pivots[rows].astype(np.float32).tobytes(order="C"),
             "SOURCE_PIVOT_BINDING")
    try:
        explicit = encode_source_articulation_v1(
            raw_pivots,source_parent,source_node_ids,articulation.role_candidate,
            bits=ref.bits,required_escape_rows=rows,
        ).articulation.coordinates
    except ValueError as exc:
        raise ValueError("MARS_MOTION_ENCODER_SOURCE_PIVOT_BINDING") from exc
    _require(all(getattr(explicit,k).dtype == getattr(ref,k).dtype and
                 getattr(explicit,k).shape == getattr(ref,k).shape and
                 getattr(explicit,k).tobytes(order="C") == getattr(ref,k).tobytes(order="C")
                 for k in names), "SOURCE_PIVOT_BINDING")


def _affine(a, J):
    _require(isinstance(a,np.ndarray) and a.dtype.kind=="f" and a.dtype.itemsize in (4,8) and
             a.ndim==4 and a.shape[1:]==(J,3,4) and
             0 < len(a)*J <= MAX_MOTION_JOINT_STATES and np.isfinite(a).all(),
             "SAMPLED_AFFINE_DOMAIN")
    return a.astype(np.float64)


def _pose_metadata(P, pose_ids, reference_index, train_pose, held_pose):
    _require(isinstance(pose_ids,np.ndarray) and pose_ids.dtype.kind=="U" and
             pose_ids.shape==(P,) and pose_ids.nbytes <= MAX_PACKET_BYTES and
             np.all(pose_ids!="") and len(np.unique(pose_ids))==P, "POSE_IDS")
    _require(isinstance(reference_index,(int,np.integer)) and
             not isinstance(reference_index,(bool,np.bool_)) and
             0 <= int(reference_index) < P, "REFERENCE_INDEX")
    def split(x):
        _require(isinstance(x,np.ndarray) and x.dtype.kind in "iu" and x.ndim==1 and
                 np.all((x>=0)&(x<P)) and len(np.unique(x))==len(x), "POSE_SPLIT")
        return x.astype(np.int32)
    train=split(train_pose);held=split(held_pose)
    _require(not np.intersect1d(train,held).size, "POSE_SPLIT_OVERLAP")
    return int(reference_index),train,held


def _pack(delta, joints, p, pose_ids, reference_index, train_pose, held_pose, kind,
          *, source_oracle_fk_max_abs=None, max_inverted_parent_condition=None):
    J=len(joints);P=len(delta)
    ref,train,held=_pose_metadata(P,pose_ids,reference_index,train_pose,held_pose)
    _require(delta.nbytes//2 + pose_ids.nbytes + train.nbytes + held.nbytes + 8 <=
             MAX_PACKET_BYTES, "PACKET_EXTENT")
    _require(np.max(np.abs(delta[ref]-np.eye(4)[:3])) < 1e-12, "SOURCE_REFERENCE_DELTA")
    with np.errstate(over="ignore",invalid="ignore"):
        d32=delta.astype(np.float32)
    _require(np.isfinite(d32).all(), "FP32_STORAGE_RANGE")
    # Forward composition only; a singular sampled affine is valid in a
    # directly supplied local packet, including a singular parent.
    decoded=decode_local_motion(d32,joints,p)
    referr=float(np.max(np.abs(decoded[ref]-np.eye(4)[:3])))
    _require(referr < 1e-12, "REFERENCE_MOTION")
    return EncodedSourceLocalMotion(
        motion=LocalMotionPacket(*map(_immutable,(
            d32,np.array(ref,dtype=np.int64),pose_ids,train,held))),
        diagnostics=SourceMotionDiagnostics(
            input_kind=kind,poses=P,graph_rows=J,train_poses=len(train),
            held_poses=len(held),unassigned_poses=P-len(train)-len(held),
            storage_rounding_max_abs=float(np.max(np.abs(d32.astype(np.float64)-delta))),
            reference_motion_max_abs=referr,
            source_oracle_fk_max_abs=source_oracle_fk_max_abs,
            maximum_inverted_parent_condition=max_inverted_parent_condition,
        ),
    )


def _frame(j):
    H=np.broadcast_to(np.eye(4),(len(j),4,4)).copy()
    H[:,:3,3]=j
    return H


def _local_reference(H,p):
    # Inverses only of the translation-only reference frames H, not any posed
    # transform. Retain the historical R376 multiplication order.
    return np.stack([H[i] if q<0 else np.linalg.inv(H[q])@H[i] for i,q in enumerate(p)])


def _affine4(a):
    r=np.broadcast_to(np.eye(4),(*a.shape[:2],4,4)).copy()
    r[...,:3,:]=a
    return r


def encode_source_local_deltas_v1(
    delta_local, *, articulation, source_node_ids, source_parent,
    pose_ids, reference_index, train_pose, held_pose,
) -> EncodedSourceLocalMotion:
    """Encode caller-verified local deltas already in the MARS replay gauge.

    They must not be raw native TRS, raw IBM, or a different local frame basis.
    No posed inverse or parent reconstruction is performed; singular finite
    local affines remain valid and their FK is checked by the existing reader.
    """
    j,p,_=_graph(articulation,source_node_ids,source_parent)
    d=_affine(delta_local,len(j))
    return _pack(d,j,p,pose_ids,reference_index,train_pose,held_pose,
                 SourceMotionInputKind.REPLAY_GAUGE_LOCAL_DELTA)


def encode_source_replay_local_affines_v1(
    local_affines, *, raw_source_pivots, articulation, source_node_ids,
    source_parent, pose_ids, reference_index, train_pose, held_pose,
) -> EncodedSourceLocalMotion:
    """Encode verified sampled local affine L(t) already in replay H0 gauge.

    The raw source reference pivots define H0 and L0. Then Delta=L0^-1 L(t);
    only the reference translations are inverted, never a posed parent.
    A nondefault A escape packet must also exactly reproduce the canonical
    raw FP32 default-plus-request closure. This is source binding only.
    This accepts singular local/posed affines if finite FK is valid. Native
    glTF local matrices in the true authored graph are NOT this gauge.
    """
    j,p,_=_graph(articulation,source_node_ids,source_parent)
    _source_pivot_binding(raw_source_pivots,articulation,source_node_ids,source_parent)
    L=_affine(local_affines,len(j))
    L0=_local_reference(_frame(raw_source_pivots.astype(np.float64)),p)
    with np.errstate(over="ignore",invalid="ignore"):
        d=(np.linalg.inv(L0)@_affine4(L))[...,:3,:]
    _require(np.isfinite(d).all(),"LOCAL_DELTA_DOMAIN")
    return _pack(d,j,p,pose_ids,reference_index,train_pose,held_pose,
                 SourceMotionInputKind.REPLAY_GAUGE_LOCAL_AFFINE)


def encode_source_skin_matrix_oracle_v1(
    source_skin_matrices, *, raw_source_pivots, articulation, source_node_ids,
    source_parent, pose_ids, reference_index, train_pose, held_pose,
) -> EncodedSourceLocalMotion:
    """Derive replay-gauge sampled local deltas from verified source skin T.

    In the raw source normalized reference frame, H0=[I,p], F(t)=T(t)H0.
    Derive local L(t)=F_parent(t)^-1 F_j(t) (root F_j), then Delta=L0^-1 L.
    This is an inverse-derived source oracle, not raw authored local TRS
    recovery. Reject singular or dangerously ill-conditioned posed parent
    frames *before* attempting any such inverse. A singular leaf, which is
    never inverted, is allowed. If a parent is singular, supply independently
    acquired replay-gauge local data via the direct functions; a pseudoinverse
    cannot resolve the original local action.

    The source reference index must be externally pinned and its T must be
    identity up to 1e-12. Source pivots and graph rows must bind to this A.
    An independent exact raw-gauge FK closure check precedes FP32 storage.
    """
    j,p,order=_graph(articulation,source_node_ids,source_parent)
    _source_pivot_binding(raw_source_pivots,articulation,source_node_ids,source_parent)
    T=_affine(source_skin_matrices,len(j));J=len(j)
    ref,_,_=_pose_metadata(len(T),pose_ids,reference_index,train_pose,held_pose)
    _require(np.max(np.abs(T[ref]-np.eye(4)[:3])) < 1e-12, "SOURCE_REFERENCE_SKIN")
    H=_frame(raw_source_pivots.astype(np.float64));L0=_local_reference(H,p)
    with np.errstate(over="ignore",invalid="ignore"):
        F=_affine4(T)@H
    _require(np.isfinite(F).all(),"SOURCE_POSED_FRAME_DOMAIN")
    unique_parents=np.unique(p[p>=0])
    parent_cond=0.
    if len(unique_parents):
        try:
            singular_values=np.linalg.svd(F[:,unique_parents,:3,:3],compute_uv=False)
        except np.linalg.LinAlgError as exc:
            raise ValueError("MARS_MOTION_ENCODER_PARENT_SINGULAR_HOLD") from exc
        svmax=singular_values[...,0];svmin=singular_values[...,-1]
        _require(np.isfinite(singular_values).all() and
                 np.all(svmin>0.) and np.all(svmin>=svmax*1e-12),
                 "PARENT_SINGULAR_HOLD")
        parent_cond=float((svmax/svmin).max())
    # Historical R376 exact multiplication order; parent inverses only after
    # validating every posed parent. No guessed replacement/pseudoinverse.
    try:
        with np.errstate(over="ignore",invalid="ignore",divide="ignore"):
            L=np.stack([F[:,i] if q<0 else np.linalg.inv(F[:,q])@F[:,i]
                        for i,q in enumerate(p)],axis=1)
            d4=np.linalg.inv(L0)@L
    except np.linalg.LinAlgError as exc:
        raise ValueError("MARS_MOTION_ENCODER_PARENT_SINGULAR_HOLD") from exc
    _require(np.isfinite(d4).all(),"LOCAL_DELTA_DOMAIN")
    # Independent double precision closure in the original raw pivot gauge.
    # Do not use quantized pivots for this inverse-oracle proof.
    with np.errstate(over="ignore",invalid="ignore"):
        local=L0@d4; world=np.empty_like(local)
        for k in order:
            world[:,k]=local[:,k] if p[k]<0 else world[:,p[k]]@local[:,k]
            _require(np.isfinite(world[:,k]).all(),"SOURCE_ORACLE_FK_DOMAIN")
        replay=(world@np.linalg.inv(H))[...,:3,:]
    err=float(np.max(np.abs(replay-T)))
    _require(np.isfinite(err) and err < 1e-10, "SOURCE_ORACLE_FK_CLOSURE")
    return _pack(d4[...,:3,:],j,p,pose_ids,ref,train_pose,held_pose,
                 SourceMotionInputKind.SOURCE_SKIN_MATRICES_ORACLE,
                 source_oracle_fk_max_abs=err,max_inverted_parent_condition=parent_cond)
