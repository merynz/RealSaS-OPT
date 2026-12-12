"""Candidate geometric reveal support on immutable native TRS addresses.

A missing ray hit is NOT missing anatomy, background truth or a training
negative. Membership intervals, source geometry, physical SLR role and
independent removal/footprint qualification remain distinct.
"""
import numpy as np
from models.rss_vnext.factory_reference_layer_bank_v1 import (
    digest_json,compile_native_membership_ranges_v8)
from .native_reference_render_plan_v1 import array_digest_v1
from .native_reference_ray_bank_v8 import measure_rectangular_ray_bank_v8,replay_ray_bank_v8
from .native_fixed_camera_bank_candidate_v1 import build_fixed_camera_bank_candidate_v1
from .native_upright_observation_camera_v1 import source_upright_basis_v1
from .native_trs_structural_binding_candidate_v1 import verify_native_trs_structural_binding_candidate_v1

STATES=("NO_FULL_SOURCE_HIT","RETAINED_FOREGROUND","FOREGROUND_MEMBERSHIP_UNREVIEWED",
    "NEW_GUARANTEED_RETAINED_HIT","NEW_HIT_MEMBERSHIP_UNREVIEWED",
    "NO_POSSIBLE_RETAINED_SOURCE_HIT","RAY_GEOMETRY_AMBIGUOUS")


def _need(ok,why):
    if not ok:raise ValueError("NATIVE_TRS_REVEAL_"+why)


def classify_reveal_centres_v1(bank,bounds,*,level):
    """One exact ordered geometric stack, one independent membership interval.

    If the first hit is definitely removed, the first possibly retained hit
    certifies a reveal only if it is also definitely retained. Unknown
    nearer hits cannot be skipped. Whole-ray tie/parallel cases are held.
    This ignores opacity and culling: not a rendered pixel teacher.
    """
    h,w=bank["height"],bank["width"]
    ip=np.asarray(bank["indptr"]);ids=np.asarray(bank["face_ids"]);z=np.asarray(bank["depth"])
    b=np.asarray(bounds);tie=np.asarray(bank["depth_tie"]);parallel=np.asarray(bank["parallel_uncertain"])
    _need(type(level) is int and level in (1,2) and type(h) is int and type(w) is int
        and 0<h<=2048 and 0<w<=2048 and b.ndim==2 and b.shape[1]==2
        and b.dtype.kind in "iu" and np.all((b>=0)&(b<=2)) and np.all(b[:,0]<=b[:,1])
        and ip.shape==(h*w+1,) and ip.dtype.kind in "iu" and ip[0]==0
        and ip[-1]==len(ids) and np.all(ip[1:]>=ip[:-1])
        and ids.ndim==1 and ids.dtype.kind in "iu" and np.all((ids>=0)&(ids<len(b)))
        and z.shape==ids.shape and np.isfinite(z).all() and np.all(z>0)
        and tie.shape==parallel.shape==(h,w) and tie.dtype==parallel.dtype==np.bool_,"RAY_DOMAIN")
    counts=np.diff(ip.astype(np.int64));rows=np.repeat(np.arange(h*w,dtype=np.int64),counts)
    same=rows[1:]==rows[:-1]
    _need(np.all(np.diff(z)[same]>=0),"RAY_ORDER")
    out=np.zeros(h*w,np.int8); full=np.full(h*w,-1,np.int64);reveal=full.copy()
    possible=np.full(h*w,len(ids),np.int64)
    hit_possible=b[ids,1]>=level
    np.minimum.at(possible,rows[hit_possible],np.flatnonzero(hit_possible))
    clear=~(tie|parallel).ravel()
    p=np.flatnonzero(clear&(counts>0));first=ids[ip[p]]
    full[p]=first
    keep=b[first,0]>=level;remove=b[first,1]<level
    out[p[keep]]=1;out[p[~(keep|remove)]]=2
    q=p[remove];exists=possible[q]<len(ids)
    out[q[~exists]]=5
    q=q[exists];next_face=ids[possible[q]]
    known=b[next_face,0]>=level
    out[q[known]]=3;reveal[q[known]]=next_face[known]
    out[q[~known]]=4
    out[~clear]=6
    return dict(state=out.reshape(h,w),full_face_id=full.reshape(h,w),
        revealed_face_id=reveal.reshape(h,w),counts={name:int((out==k).sum()) for k,name in enumerate(STATES)},
        teacher_admission=False,pixel_footprint_qualified=False)


def source_up_reveal_camera_bank_v1(vertices, *, frame_rotation,source_axes):
    """Source-up observation in immutable anatomical chart coordinates."""
    R=np.asarray(frame_rotation,dtype=np.float64)
    B=source_upright_basis_v1(R,source_axes=source_axes)
    result=build_fixed_camera_bank_candidate_v1(vertices,R.T@B)
    return dict(**result,policy="SOURCE_UP_TRANSPORTED_TO_NATIVE_TRS_CHART_V1",
        source_axes=source_axes,chart_up=(R.T@B[:,1]).tolist(),
        ground_contact_qualified=False)


def reveal_camera_bank_candidate_v1(vertices, *, frame_rotation,source_axes,camera_mode):
    """Explicit diagnostic alternatives, neither is an orientation review."""
    if camera_mode=="DECLARED_SOURCE_UP":
        result=source_up_reveal_camera_bank_v1(vertices,frame_rotation=frame_rotation,source_axes=source_axes)
    elif camera_mode=="ANATOMICAL_CHART_UP":
        result=build_fixed_camera_bank_candidate_v1(vertices,np.eye(3))
        result=dict(**result,policy="ANATOMICAL_CHART_UP_DIAGNOSTIC_V1",
            source_axes=source_axes,chart_up=[0.,1.,0.],ground_contact_qualified=False)
    else:
        raise ValueError("NATIVE_TRS_REVEAL_CAMERA_MODE_HOLD")
    return dict(**result,orientation_review_qualified=False)


def measure_native_trs_reveal_support_candidate_v1(raw_candidate,record,payload,*,policy,binder_identity,camera_mode,
        structural_identity,expected_structural_binding_sha256,membership_review,
        expected_membership_candidate_sha256,resolution=128):
    _need(type(resolution) is int and 32<=resolution<=256,"RESOLUTION")
    s=verify_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,
        policy=policy,identity=structural_identity,expected_binding_sha256=expected_structural_binding_sha256)
    d=s["actor_domain"]; f=record.arrays["faces"]; x=record.arrays["reference_xyz"]
    _need(membership_review["teacher_admission"] is False
        and membership_review["source_candidate_sha256"]==record.source_candidate_sha256
        and membership_review["binder_sha256"]==record.candidate_sha256
        and membership_review["source_asset_sha256"]==record.source_asset_sha256
        and membership_review["candidate_sha256"]==expected_membership_candidate_sha256,"MEMBERSHIP_SOURCE_PIN")
    m=compile_native_membership_ranges_v8(faces=f.tolist(),
        source_asset_sha256=record.source_asset_sha256,
        ordered_faces_sha256=membership_review["ordered_faces_sha256"],
        membership_ranges=membership_review["membership_ranges"],
        level_review_sha256=membership_review["level_review_sha256"])
    _need(m["candidate_sha256"]==expected_membership_candidate_sha256,"MEMBERSHIP_REPLAY")
    b=np.asarray(m["membership_bounds"],np.int64); selected=d["native_face_ids"]
    _need(type(binder_identity) is dict
        and digest_json(binder_identity)==record.candidate_sha256,"BINDER_FRAME_PIN")
    cam=reveal_camera_bank_candidate_v1(x[d["native_vertex_rows"]],
        frame_rotation=binder_identity["frame_rotation"],
        source_axes=raw_candidate["identity"]["source_axes"],camera_mode=camera_mode)
    _need(np.array_equal(d["native_vertex_rows"][d["faces"]],f[selected]),"ACTOR_ADDRESS")
    levels={}
    for level in (1,2):
        bb=b[selected];keep=bb[:,0]>=level;remove=bb[:,1]<level
        shared=np.intersect1d(np.unique(f[selected[keep]]),np.unique(f[selected[remove]]))
        levels[level]=dict(guaranteed_faces=int(keep.sum()),excluded_faces=int(remove.sum()),
            unresolved_membership_faces=int((~(keep|remove)).sum()),
            shared_native_vertices_between_known_retained_and_removed=int(len(shared)),
            views=[],reveal_faces=set())
    maps={}
    for i,c in enumerate(cam["cameras"]):
        ray=measure_rectangular_ray_bank_v8(x,f,selected,c,height=resolution,width=resolution,
            max_pairs=96_000_000,max_hits=16_000_000,tie_epsilon=1e-8)
        err=replay_ray_bank_v8(ray,x,f,c)
        for level in (1,2):
            r=classify_reveal_centres_v1(ray,b,level=level)
            key=f"L{level}_V{i}"
            for name in ("state","full_face_id","revealed_face_id"):
                maps[key+"_"+name]=r[name]
            q=levels[level]
            q["views"].append(dict(view=c["view"],counts=r["counts"],ray_replay_max_abs=err))
            q["reveal_faces"].update(r["revealed_face_id"][r["revealed_face_id"]>=0].tolist())
    for q in levels.values():
        q["distinct_revealed_native_faces"]=len(q.pop("reveal_faces"))
        q["counts"]={k:sum(v["counts"][k] for v in q["views"]) for k in STATES}
    levels={str(k):v for k,v in levels.items()}
    identity=dict(schema="BUSTED.NativeTRSGeometricRevealSupportCandidate.v2",
        camera_policy=cam["policy"],orientation_review_qualified=False,
        source_candidate_sha256=record.source_candidate_sha256,binder_sha256=record.candidate_sha256,
        structural_binding_sha256=expected_structural_binding_sha256,
        actor_domain_sha256=d["domain_sha256"],membership_candidate_sha256=expected_membership_candidate_sha256,
        reference_xyz_sha256=array_digest_v1(x),camera_bank_sha256=digest_json(cam),
        resolution=resolution,states=list(STATES),levels=levels,
        map_sha256={k:array_digest_v1(v) for k,v in maps.items()},
        geometry_only=True,complete_anatomy_qualified=False,independent_removal_qualified=False,
        pixel_footprint_qualified=False,teacher_admission=False,training_admission=False)
    return dict(identity=identity,measurement_sha256=digest_json(identity),maps=maps,cameras=cam)
