"""Full-resolution SLR geometric reveal on already verified source-ray stacks.

No ray casting, image synthesis, geometry completion or new renderer receipt.
A geometric ray centre is not an alpha-aware pixel footprint. Membership
bounds are F04 evidence, not SLR semantic labels or anatomy completeness.
"""
from pathlib import Path
from hashlib import sha256
import numpy as np
from models.rss_vnext.factory_reference_layer_bank_v1 import (
    digest_json,compile_native_membership_ranges_v8)
from .native_reference_render_plan_v1 import array_digest_v1
from .native_actor_scope_candidate_v1 import replay_native_actor_scope_review_v1
from .native_trs_reveal_support_candidate_v1 import classify_reveal_centres_v1,STATES

SCHEMA="BUSTED.NativeTRSRetainedGeometricRevealCandidate.v1"

def _need(ok,why):
    if not ok:raise ValueError("NATIVE_RETAINED_REVEAL_"+why)

def _file_sha(path):
    h=sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def prepare_native_trs_retained_reveal_candidate_v1(*,binder_identity,faces,vertex_count,
        observation_identity,expected_observation_sha256,cameras,lineage,
        expected_lineage_sha256,membership_review,membership_transport,
        scope_review,ray_root):
    """Bind the new chart using exact prior observation/lineage identities."""
    i=observation_identity;bi=binder_identity;m=membership_review;t=membership_transport
    pin=digest_json(bi);f=np.asarray(faces)
    _need(type(vertex_count) is int and vertex_count>0
        and i["schema"]=="BUSTED.NativeTRSRetainedObservationRebindCandidate.v1"
        and digest_json(i)==expected_observation_sha256
        and i["binder_sha256"]==pin
        and i["source_candidate_sha256"]==bi["source_candidate_sha256"]
        and i["transported_source_cameras_sha256"]==digest_json(cameras)
        and i["teacher_admission"] is False and i["training_admission"] is False
        and i["render_reexecuted"] is False and i["pixel_footprint_qualified"] is False
        and digest_json(lineage)==expected_lineage_sha256==i["lineage_sha256"]
        and lineage["new_binder_sha256"]==pin
        and lineage["new_structural_sha256"]==i["structural_binding_sha256"]
        and lineage["teacher_admission"] is False and lineage["training_admission"] is False
        and bi["teacher_admission"] is False
        and array_digest_v1(f)==bi["arrays"]["faces"]==t["native_faces_sha256"],
        "OBSERVATION_LINEAGE_PIN")
    _need(t["previous_review_sha256"]==digest_json(m)
        and t["old_binder_sha256"]==m["binder_sha256"]==lineage["old_binder_sha256"]
        and t["new_binder_sha256"]==pin
        and t["membership_candidate_sha256"]==m["candidate_sha256"]
        and m["source_candidate_sha256"]==bi["source_candidate_sha256"]
        and m["source_asset_sha256"]==bi["source_asset_sha256"]
        and m["teacher_admission"] is False and t["teacher_admission"] is False
        and t["render_supervision_qualified"] is False and t["reveal_recomputed"] is False,
        "MEMBERSHIP_TRANSPORT_PIN")
    scope=replay_native_actor_scope_review_v1(f,vertex_count,
        source_candidate_sha256=bi["source_candidate_sha256"],review=scope_review,
        expected_review_sha256=i["actor_scope_review_sha256"])
    selected=scope["actor_face_ids"]
    _need(scope["complete_candidate"] and len(selected)==i["actor_faces"],"ACTOR_SCOPE")
    member=compile_native_membership_ranges_v8(faces=f.tolist(),source_asset_sha256=bi["source_asset_sha256"],
        ordered_faces_sha256=m["ordered_faces_sha256"],membership_ranges=m["membership_ranges"],
        level_review_sha256=m["level_review_sha256"])
    _need(member["candidate_sha256"]==t["membership_candidate_sha256"],"MEMBERSHIP_REPLAY")
    b=np.asarray(member["membership_bounds"],np.int64);bb=b[selected]
    actor_mask=np.zeros(len(f),bool);actor_mask[selected]=True
    h,w=i["height"],i["width"]
    _need(type(h) is int and type(w) is int and h==w and 0<h<=2048
        and len(i["views"])==len(cameras)==6,"CAMERA_DOMAIN")
    levels={};maps={};stacks=[]
    for level in (1,2):
        keep=bb[:,0]>=level;remove=bb[:,1]<level
        shared=np.intersect1d(np.unique(f[selected[keep]]),np.unique(f[selected[remove]]))
        levels[str(level)]=dict(guaranteed_faces=int(keep.sum()),excluded_faces=int(remove.sum()),
            unresolved_membership_faces=int((~(keep|remove)).sum()),
            shared_native_vertices_between_known_retained_and_removed=int(len(shared)),
            views=[],reveal_faces=set())
    for j,(v,c) in enumerate(zip(i["views"],cameras)):
        q=v["geometric_stack"];name=q["file"]
        _need(v["view"]==c["view"] and name==f"GEOMETRIC_{j}.npz","VIEW_ORDER")
        path=Path(ray_root)/name
        _need(_file_sha(path)==q["sha256"],"STACK_BYTES")
        with np.load(path,allow_pickle=False) as z:
            _need(set(z.files)=={"indptr","face_ids","barycentric","depth","depth_tie","parallel_uncertain"},"STACK_FIELDS")
            ray={k:z[k] for k in z.files}
        ids=ray["face_ids"]
        _need(ids.ndim==1 and ids.dtype.kind in "iu" and len(ids)==q["hits"]
            and np.all((ids>=0)&(ids<len(f))) and actor_mask[ids].all(),"STACK_ADDRESS")
        # Depth order survives a positive chart scale. We do not cast or
        # replay the hits again: the externally pinned observation owner
        # already verified those exact bytes and every chart-space hit.
        ray.update(height=h,width=w)
        stacks.append(dict(view=v["view"],file=name,sha256=q["sha256"],hits=len(ids)))
        for level in (1,2):
            r=classify_reveal_centres_v1(ray,b,level=level)
            key=f"L{level}_V{j}"
            for k in ("state","full_face_id","revealed_face_id"):maps[key+"_"+k]=r[k]
            a=levels[str(level)];a["views"].append(dict(view=v["view"],counts=r["counts"]))
            a["reveal_faces"].update(r["revealed_face_id"][r["revealed_face_id"]>=0].tolist())
    for a in levels.values():
        a["distinct_revealed_native_faces"]=len(a.pop("reveal_faces"))
        a["counts"]={k:sum(v["counts"][k] for v in a["views"]) for k in STATES}
        _need(sum(a["counts"].values())==6*h*w,"RAY_COUNT")
    identity=dict(schema=SCHEMA,binder_sha256=pin,
        source_candidate_sha256=bi["source_candidate_sha256"],
        observation_binding_sha256=expected_observation_sha256,
        lineage_sha256=expected_lineage_sha256,structural_binding_sha256=i["structural_binding_sha256"],
        membership_candidate_sha256=member["candidate_sha256"],
        membership_transport_sha256=digest_json(t),actor_scope_review_sha256=i["actor_scope_review_sha256"],
        native_faces_sha256=array_digest_v1(f),actor_faces=len(selected),source_camera_sha256=digest_json(cameras),
        height=h,width=w,stacks=stacks,states=list(STATES),levels=levels,
        map_sha256={k:array_digest_v1(v) for k,v in maps.items()},geometry_only=True,
        ray_cast_reexecuted=False,render_reexecuted=False,complete_anatomy_qualified=False,
        independent_removal_qualified=False,pixel_footprint_qualified=False,
        teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),maps=maps)
