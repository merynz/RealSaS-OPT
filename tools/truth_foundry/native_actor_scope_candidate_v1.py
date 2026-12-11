"""Explicit actor/scene face scope on immutable native addresses. No admission."""
import numpy as np
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_source_gauge_v8 import _valid
from .native_reference_render_plan_v1 import array_digest_v1

SCHEMA = "BUSTED.NativeActorScopeReviewCandidate.v1"


def _need(ok, why):
    if not ok:
        raise ValueError("FACTORY_NATIVE_ACTOR_SCOPE_" + why)


def _sha(s):
    return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)


def compile_native_actor_scope_candidate_v1(raw_candidate, *, review, expected_review_sha256):
    """Explicit face-domain decisions; UNKNOWN is not scene or actor.

    No topology replacement, semantic label, skin change or training receipt.
    Original face and vertex IDs remain authoritative even across boundaries.
    """
    a,i=_valid(raw_candidate)
    f=a["faces"]; n=len(a["bind_vertices"]); m=len(f)
    _need(np.array_equal(a["native_face_ids"],np.arange(m))
          and np.array_equal(a["native_vertex_rows"],np.arange(n)),"REVIEW_PIN")
    return replay_native_actor_scope_review_v1(f,n,source_candidate_sha256=raw_candidate["candidate_sha256"],
        review=review,expected_review_sha256=expected_review_sha256)


def replay_native_actor_scope_review_v1(f,n,*,source_candidate_sha256,review,expected_review_sha256):
    """Address-only replay for an already pinned render bank; not F00 verification."""
    m=len(f)
    fields={"schema","source_candidate_sha256","ordered_faces_sha256","atlas_sha256","ranges","teacher_admission"}
    _need(type(review) is dict and set(review)==fields and review["schema"]==SCHEMA
          and _sha(expected_review_sha256) and digest_json(review)==expected_review_sha256
          and review["teacher_admission"] is False
          and _sha(source_candidate_sha256) and review["source_candidate_sha256"]==source_candidate_sha256
          and review["ordered_faces_sha256"]==digest_json(f.tolist()) and _sha(review["atlas_sha256"]),"REVIEW_PIN")
    _need(f.ndim==2 and f.shape[1]==3 and m>0 and f.dtype.kind in "iu"
          and np.all((f>=0)&(f<n)),"FACE_DOMAIN")
    rows=review["ranges"];cursor=0; labels=np.full(m,-1,dtype=np.int8)
    _need(type(rows) is list and bool(rows),"RANGES")
    codes={"UNKNOWN":-1,"SCENE":0,"ACTOR":1}
    for row in rows:
        _need(type(row) is dict and set(row)=={"start","end","scope","reason","evidence_sha256"}
              and type(row["start"]) is int and type(row["end"]) is int
              and row["start"]==cursor and cursor<row["end"]<=m
              and type(row["scope"]) is str and row["scope"] in codes
              and type(row["reason"]) is str and bool(row["reason"].strip())
              and _sha(row["evidence_sha256"]),"RANGE_DOMAIN")
        labels[cursor:row["end"]]=codes[row["scope"]];cursor=row["end"]
    _need(cursor==m,"RANGE_COVERAGE")
    actor=np.flatnonzero(labels==1);scene=np.flatnonzero(labels==0);unknown=np.flatnonzero(labels==-1)
    av=np.unique(f[actor]);sv=np.unique(f[scene]);uv=np.unique(f[unknown])
    identity=dict(schema="BUSTED.NativeActorScopeCandidate.v1",source_candidate_sha256=source_candidate_sha256,
                  review_sha256=expected_review_sha256,source_face_count=m,scope_sha256=array_digest_v1(labels),
                  actor_faces_sha256=array_digest_v1(actor),scene_faces_sha256=array_digest_v1(scene),
                  unknown_faces_sha256=array_digest_v1(unknown),teacher_admission=False)
    return dict(identity=identity,candidate_sha256=digest_json(identity),actor_face_ids=actor,
                scene_face_ids=scene,unknown_face_ids=unknown,actor_vertex_ids=av,
                scene_vertex_ids=sv,unknown_vertex_ids=uv,shared_actor_scene_vertex_ids=np.intersect1d(av,sv),
                complete_candidate=bool(len(actor)>0 and len(unknown)==0),teacher_admission=False)


def measure_native_actor_scope_candidate_v1(raw_candidate,record,*,review,expected_review_sha256):
    """Selected-reference camera and area diagnostic, no renderer dispatch.

    This must not be used as a replacement F04 receipt (whose level 0 is all
    native faces), or as a new source geometry bank. A separate observation
    and actor-loss domain owner must explicitly consume the scope later.
    """
    from .native_trs_record_v1 import verify_native_trs_source_join_v1
    from .native_fixed_camera_bank_candidate_v1 import build_fixed_camera_bank_candidate_v1
    a,i,z,g=verify_native_trs_source_join_v1(raw_candidate,record)
    scope=compile_native_actor_scope_candidate_v1(raw_candidate,review=review,expected_review_sha256=expected_review_sha256)
    _need(scope["complete_candidate"],"UNRESOLVED_SCOPE_HOLD")
    x=z["reference_xyz"];f=z["faces"];tri=x[f]
    area=.5*np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    _need(np.isfinite(area).all() and np.all(area>0),"AREA_DOMAIN")
    full=build_fixed_camera_bank_candidate_v1(x[np.unique(f)],np.eye(3))
    actor=build_fixed_camera_bank_candidate_v1(x[scope["actor_vertex_ids"]],np.eye(3))
    evidence=dict(schema="BUSTED.NativeActorScopeMeasurementCandidate.v1",binder_sha256=record.candidate_sha256,
        scope_sha256=scope["candidate_sha256"],reference_state_id=record.reference_state_id,
        reference_xyz_sha256=array_digest_v1(x),actor_area=float(area[scope["actor_face_ids"]].sum()),
        scene_area=float(area[scope["scene_face_ids"]].sum()),full_area=float(area.sum()),
        full_ortho_span=full["ortho_span"],actor_ortho_span=actor["ortho_span"],
        full_camera_sha256=digest_json(full),actor_camera_sha256=digest_json(actor),teacher_admission=False)
    return dict(scope=scope,evidence=evidence,measurement_sha256=digest_json(evidence),
                full_camera=full,actor_camera=actor,teacher_admission=False)


def prepare_native_actor_scope_measure_candidate_v1(raw_candidate,record,payload,*,review,expected_review_sha256):
    """Use the real measure owners with explicit original face IDs.

    Full-source payload and skin stay unchanged. This returns loss/conditioning
    measure candidates only, NOT a scoped TESSA topology or complete objective.
    """
    import torch
    from .native_trs_record_v1 import verify_native_trs_source_join_v1
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceGeometryCandidateV1,tensor_sha256_v1
    from models.rss_vnext.skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
    from models.rss_vnext.surface_conditioning_measure_v1 import native_bone_surface_pool_v1
    a,i,z,g=verify_native_trs_source_join_v1(raw_candidate,record)
    scope=compile_native_actor_scope_candidate_v1(raw_candidate,review=review,expected_review_sha256=expected_review_sha256)
    _need(scope["complete_candidate"],"UNRESOLVED_SCOPE_HOLD")
    w=payload["witness"];skin=payload["skin"];mask=payload["sample_mask"]
    _need(type(w) is NativeFaceGeometryCandidateV1 and payload.get("teacher_admission") is False
          and payload.get("binder_sha256")==record.candidate_sha256
          and w.source_candidate_sha256==record.source_candidate_sha256
          and w.source_asset_sha256==record.source_asset_sha256,"PAYLOAD_PIN")
    t=record.reference_targets(device=w.vertices.device)
    _need(torch.equal(w.faces,t["faces"]) and torch.equal(w.vertices,t["bind_xyz"].float())
          and torch.equal(skin,t["skin"].float()) and mask.dtype==torch.bool
          and mask.shape==w.sample_face_ids.shape and mask.device==w.faces.device,"PAYLOAD_DRIFT")
    ids=torch.as_tensor(scope["actor_face_ids"],device=w.faces.device,dtype=torch.long)
    actor_mask=torch.zeros(len(w.faces),dtype=torch.bool,device=w.faces.device);actor_mask[ids]=True
    sample_mask=mask & actor_mask[w.sample_face_ids]
    _need(bool(sample_mask.any()),"ACTOR_SAMPLE_HOLD")
    vm=tessa_vertex_surface_mass_v1(w.vertices[None],w.faces[ids])[0]
    p=native_bone_surface_pool_v1(witness=w,vertex_features=w.vertices,vertex_weights=skin,
        centroid_xyz=t["reference_xyz"],geometry_candidate=True,diagnostic_face_ids=ids)
    evidence=dict(schema="BUSTED.NativeActorScopeMeasureBindingCandidate.v1",
        binder_sha256=record.candidate_sha256,witness_sha256=w.receipt_sha256(),
        scope_sha256=scope["candidate_sha256"],skin_sha256=tensor_sha256_v1(skin),
        actor_vertex_mass_sha256=tensor_sha256_v1(vm),sample_mask_sha256=tensor_sha256_v1(sample_mask),
        bone_mass_sha256=tensor_sha256_v1(p["mass"]),teacher_admission=False)
    return dict(scope=scope,evidence=evidence,measurement_sha256=digest_json(evidence),
        actor_vertex_mass=vm,actor_sample_mask=sample_mask,bone_pool=p,teacher_admission=False)
