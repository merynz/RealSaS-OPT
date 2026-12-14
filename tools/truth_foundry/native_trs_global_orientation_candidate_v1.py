"""Explicit global-orientation candidate migration of an immutable native TRS record.

The independent source evaluator and selected state remain the authority.
A proper chart rotation is not a per-joint anatomical frame, ground plane,
pose correction, or training qualification. Never infer up/front here.
"""
import copy
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_bind_parameter_v1 import inverse_bind_from_parameters_v1
from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_skin_matrices_v1
from .native_reference_render_plan_v1 import array_digest_v1
from .native_trs_record_v1 import read_native_trs_record_v1, verify_native_trs_source_join_v1
from .native_trs_supervision_candidate_v1 import _replay

REVIEW_SCHEMA="BUSTED.NativeTRSGlobalOrientationReviewCandidate.v1"
REBUILD_CHANNELS=("actor_domain","structural_binding","record_partition","axis_targets",
    "appearance_binding","slr_role_binding","render_membership_binding",
    "camera_observations","iris_grid","reveal_support","attachment_binding")


def _need(ok,why):
    if not ok: raise ValueError("NATIVE_TRS_REFRAME_"+why)


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def _rotation(v):
    r=np.asarray(v,dtype=np.float64)
    _need(r.shape==(3,3) and np.isfinite(r).all()
        and np.allclose(r.T@r,np.eye(3),rtol=0,atol=1e-10)
        and abs(np.linalg.det(r)-1)<1e-10,"ROTATION")
    return r


def reviewed_orientation_basis_v1(up,front):
    """An explicit source-space front points TOWARDS the front observer.
    The existing camera owner uses +Z as back; no implicit 180 degree guess.
    """
    u=np.asarray(up,dtype=np.float64);f=np.asarray(front,dtype=np.float64)
    _need(u.shape==f.shape==(3,) and np.isfinite(u).all() and np.isfinite(f).all()
        and abs(np.linalg.norm(u)-1)<1e-9 and abs(np.linalg.norm(f)-1)<1e-9
        and abs(u@f)<1e-9,"ORIENTATION_DIRECTIONS")
    back=-f
    return _rotation(np.stack((np.cross(u,back),u,back),axis=1))


def rotate_native_trs_arrays_v1(arrays,Q,reference_index):
    """Preserve all local mechanics except root chart T/R. Same origin/scale."""
    q=_rotation(Q);a={k:np.array(v,copy=True) for k,v in arrays.items()}
    root=a["parents"]<0
    _need(root.any() and type(reference_index) is int
        and 0<=reference_index<len(a["posed_xyz"]),"STATE")
    a["translation"][:,root]=a["translation"][:,root]@q.T
    a["rotation6d"][:,root,:3]=a["rotation6d"][:,root,:3]@q.T
    a["rotation6d"][:,root,3:]=a["rotation6d"][:,root,3:]@q.T
    a["output_origin_offset"]=a["output_origin_offset"]@q.T
    a["posed_xyz"]=a["posed_xyz"]@q.T
    a["reference_xyz"]=a["posed_xyz"][reference_index].copy()
    return a


@torch.no_grad()
def reframe_native_trs_candidate_v1(raw_candidate,identity,arrays,*,expected_binder_sha256,
        review,expected_review_sha256):
    old=read_native_trs_record_v1(identity,arrays,expected_candidate_sha256=expected_binder_sha256)
    verify_native_trs_source_join_v1(raw_candidate,old)
    _need(type(review) is dict and set(review)=={"schema","source_candidate_sha256",
        "previous_binder_sha256","reference_state_id","source_up","source_front",
        "visual_evidence_sha256","mechanical_evidence_sha256","reason","teacher_admission"}
        and review["schema"]==REVIEW_SCHEMA and _sha(expected_review_sha256)
        and digest_json(review)==expected_review_sha256
        and review["source_candidate_sha256"]==old.source_candidate_sha256
        and review["previous_binder_sha256"]==old.candidate_sha256
        and review["reference_state_id"]==old.reference_state_id
        and _sha(review["visual_evidence_sha256"]) and _sha(review["mechanical_evidence_sha256"])
        and type(review["reason"]) is str and bool(review["reason"].strip())
        and review["teacher_admission"] is False,"REVIEW_PIN")
    R=_rotation(identity["frame_rotation"])
    B=reviewed_orientation_basis_v1(review["source_up"],review["source_front"])
    Q=_rotation(B.T@R)
    a=rotate_native_trs_arrays_v1(old.arrays,Q,old.reference_state_index)
    unchanged=set(a)-{"translation","rotation6d","posed_xyz","reference_xyz",
        "output_origin_offset","replay_error"}
    _need(all(array_digest_v1(a[k])==old.array_hashes[k] for k in unchanged),"IMMUTABLE_ARRAY")
    nonroot=a["parents"]>=0
    _need(all(np.array_equal(a[k][:,nonroot],old.arrays[k][:,nonroot])
        for k in ("translation","rotation6d")),"LOCAL_MECHANICS_DRIFT")
    rows=np.repeat(np.arange(len(a["bind_vertices"]),dtype=np.int64),np.diff(a["indptr"]))
    errors=np.empty((len(old.state_ids),2),np.float64)
    for col,dtype in enumerate((torch.float64,torch.float32)):
        t=lambda k:torch.from_numpy(a[k]).to(dtype=dtype)
        m=native_local_trs_skin_matrices_v1(old.parents,**{k:t(k) for k in
            ("translation","rotation6d","logscale")},
            inverse_bind=inverse_bind_from_parameters_v1(t("bind_parameters"))).numpy()
        npdtype=np.float64 if col==0 else np.float32
        x=a["bind_vertices"].astype(npdtype)
        weights=a["weights"].astype(npdtype)
        offset=a["output_origin_offset"].astype(npdtype)
        for i in range(len(old.state_ids)):
            y=_replay(x,rows,a["columns"],weights,m[i],offset)
            errors[i,col]=np.linalg.norm(y.astype(np.float64)-a["posed_xyz"][i],axis=1).max()
    _need(np.isfinite(errors).all() and errors.max()<=2e-5,"REPLAY")
    a["replay_error"]=errors
    frame_evidence=dict(schema="BUSTED.NativeTRSGlobalOrientationTransportEvidence.v1",
        prior_binder_sha256=old.candidate_sha256,prior_frame_review_sha256=identity["frame_review_sha256"],
        orientation_review_sha256=expected_review_sha256,chart_rotation=Q.tolist(),
        new_source_basis=B.tolist(),unchanged_array_sha256={k:old.array_hashes[k] for k in sorted(unchanged)},
        nonroot_local_trs_unchanged=True,source_evaluator_reexecuted=False,
        source_geometry_changed=False,reference_pose_changed=False,
        rebuild_channels=list(REBUILD_CHANNELS),orientation_review_qualified=False,
        ground_contact_qualified=False,teacher_admission=False,training_admission=False)
    new=copy.deepcopy(identity)
    new.update(frame_rotation=B.tolist(),frame_review_sha256=digest_json(frame_evidence),
        arrays={k:array_digest_v1(v) for k,v in a.items()},
        max_fp64_error=float(errors[:,0].max()),max_fp32_error=float(errors[:,1].max()),
        sampled_replay_within_existing_reference_tolerance=True)
    pin=digest_json(new)
    _need(pin!=old.candidate_sha256,"IDENTITY_REUSE")
    opened=read_native_trs_record_v1(new,a,expected_candidate_sha256=pin)
    verify_native_trs_source_join_v1(raw_candidate,opened)
    return dict(binder=dict(identity=new,arrays=a,candidate_sha256=pin,teacher_admission=False),
        frame_evidence=frame_evidence,frame_evidence_sha256=digest_json(frame_evidence),
        rebuild_channels=REBUILD_CHANNELS,teacher_admission=False,training_admission=False)
