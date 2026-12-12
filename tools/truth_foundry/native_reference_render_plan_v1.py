"""F05 candidate render jobs: one F07 pose, one camera bank, native face IDs.

This module is usable in a NumPy-only Blender worker. It never writes
training admission, interprets an unknown role as absence, or creates normals
from a flat triangle soup. Camera calibration and renderer parity are separate.
"""
from __future__ import annotations
import numpy as np
from hashlib import sha256
from models.rss_vnext.factory_reference_layer_bank_v1 import (
    build_native_face_selection_v1, build_native_face_selection_bounds_v2, digest_json,
)

SCHEMA = "BUSTED.NativeReferenceRenderPlan.v1"
VIEWS = ("front", "front_right", "right", "back", "left", "front_left")
FACE_FIELDS = ("faces", "face_owner_privileged", "face_material_privileged",
               "triangle_uv", "triangle_uv_valid")


def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def array_digest_v1(x):
    x=np.ascontiguousarray(x)
    h=sha256()
    h.update(digest_json(dict(dtype=x.dtype.str,shape=list(x.shape))).encode())
    h.update(x.tobytes())
    return h.hexdigest()


def _geometry(arrays):
    x=np.asarray(arrays["reference_vertices_source_world"])
    f,o,m,uv,valid=(np.asarray(arrays[k]) for k in FACE_FIELDS)
    if (x.ndim!=2 or x.shape[1]!=3 or not len(x) or x.dtype.kind!="f"
        or not np.isfinite(x).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f)
        or f.dtype.kind not in "iu" or np.any(f<0) or np.any(f>=len(x))
        or o.shape!=(len(f),) or m.shape!=(len(f),)
        or any(a.dtype.kind not in "iu" or np.any(a<0) for a in (o,m))
        or uv.shape!=(len(f),3,2) or uv.dtype.kind!="f" or not np.isfinite(uv).all()
        or valid.shape!=(len(f),) or valid.dtype.kind!="b"):
        raise ValueError("FACTORY_REFERENCE_RENDER_GEOMETRY")
    return x,f


from models.rss_vnext.reference_framing_policy_v8 import (
    LEGACY_INPUT_POLICY,SQUARE_INPUT_POLICY,reference_hw_v8,
)

def _cameras(cameras, resolution, *, views=VIEWS, framing_policy=LEGACY_INPUT_POLICY):
    if type(resolution) is not int or resolution not in (512,768,1024):
        raise ValueError("FACTORY_REFERENCE_RENDER_RESOLUTION")
    h,w=reference_hw_v8(resolution,framing_policy)
    if not isinstance(cameras,(list,tuple)) or len(cameras)!=len(views):
        raise ValueError("FACTORY_REFERENCE_CAMERA_COUNT")
    keys={"view","origin","right","up","forward","ortho_width","ortho_height","clip_start","clip_end"}
    for view,c in zip(views,cameras):
        if not isinstance(c,dict) or set(c)!=keys or c["view"]!=view:
            raise ValueError("FACTORY_REFERENCE_CAMERA_ORDER")
        r,u,d,o=(np.asarray(c[k],dtype=np.float64) for k in ("right","up","forward","origin"))
        if any(a.shape!=(3,) or not np.isfinite(a).all() for a in (r,u,d,o)):
            raise ValueError("FACTORY_REFERENCE_CAMERA_BASIS")
        b=np.stack((r,u,-d),axis=1)
        if not np.allclose(b.T@b,np.eye(3),atol=1e-7,rtol=0) or np.linalg.det(b)<=0:
            raise ValueError("FACTORY_REFERENCE_CAMERA_BASIS")
        cw,ch,near,far=(c[k] for k in ("ortho_width","ortho_height","clip_start","clip_end"))
        if (any(type(v) not in (float,int) or not np.isfinite(v) for v in (cw,ch,near,far))
            or not 0<near<far or cw<=0 or ch<=0 or abs(cw/ch-w/h)>1e-8):
            raise ValueError("FACTORY_REFERENCE_CAMERA_FRUSTUM")
    return h,w


def reviewed_actor_l1_selection_v1(faces,scope,bounds,review,*,expected_review_sha256,
        source_asset_sha256,reference_program_sha256,membership_candidate_sha256,scope_review_sha256):
    """Explicit source selection review, not an independent physics/socket teacher.

    Complete actor-local membership is necessary. Do not conflate raw
    index separation with a physical instance or a complete internal body.
    This deliberately supports only L1 external-equipment removal.
    """
    fields={"schema","source_asset_sha256","reference_program_sha256",
        "membership_candidate_sha256","actor_scope_review_sha256","level",
        "retained_face_ids_sha256","excluded_face_ids_sha256","visual_evidence_sha256",
        "geometric_reveal_binding_sha256","reason","teacher_admission"}
    if (type(review) is not dict or set(review)!=fields
            or review["schema"]!="BUSTED.NativeActorL1SelectionReviewCandidate.v1"
            or digest_json(review)!=expected_review_sha256 or not _sha(expected_review_sha256)
            or review["source_asset_sha256"]!=source_asset_sha256
            or review["reference_program_sha256"]!=reference_program_sha256
            or review["membership_candidate_sha256"]!=membership_candidate_sha256
            or review["actor_scope_review_sha256"]!=scope_review_sha256
            or type(review["level"]) is not int or review["level"]!=1
            or review["teacher_admission"] is not False
            or not _sha(review["visual_evidence_sha256"])
            or not _sha(review["geometric_reveal_binding_sha256"])
            or type(review["reason"]) is not str or not review["reason"].strip()):
        raise ValueError("FACTORY_REFERENCE_ACTOR_L1_REVIEW_PIN")
    f=np.asarray(faces)
    selected=np.asarray(scope["actor_face_ids"],dtype=np.int64)
    b=np.asarray(bounds)[selected]
    keep=b[:,0]>=1;remove=b[:,1]<1
    if (not scope["complete_candidate"] or not np.all(keep|remove)
            or not keep.any() or not remove.any()):
        raise ValueError("FACTORY_REFERENCE_ACTOR_L1_UNRESOLVED_OR_EMPTY")
    retained=selected[keep];excluded=selected[remove]
    if np.intersect1d(f[retained],f[excluded]).size:
        raise ValueError("FACTORY_REFERENCE_ACTOR_L1_SHARED_INDEX_HOLD")
    if (array_digest_v1(retained)!=review["retained_face_ids_sha256"]
            or array_digest_v1(excluded)!=review["excluded_face_ids_sha256"]):
        raise ValueError("FACTORY_REFERENCE_ACTOR_L1_ADDRESS_DRIFT")
    return retained.tolist()


def reviewed_actor_l2_selection_v1(faces,scope,bounds,review,*,expected_review_sha256,
        source_asset_sha256,reference_program_sha256,membership_candidate_sha256,scope_review_sha256,
        anatomy_coverage_review_sha256):
    """Explicit complete-source-anatomy review, not a geometric classifier.

    This validates pins and native selection only. The independent human/source
    coverage review is external; a digest is not proof that anatomy exists.
    The candidate never certifies removal instances, pixels or training.
    """
    fields={"schema","source_asset_sha256","reference_program_sha256",
        "membership_candidate_sha256","actor_scope_review_sha256","level",
        "retained_face_ids_sha256","excluded_face_ids_sha256","visual_evidence_sha256",
        "anatomy_coverage_review_sha256","selection_kind","reason","teacher_admission"}
    if (type(review) is not dict or set(review)!=fields
            or review["schema"]!="BUSTED.NativeActorL2SelectionReviewCandidate.v1"
            or not _sha(expected_review_sha256) or digest_json(review)!=expected_review_sha256
            or not all(_sha(v) for v in (source_asset_sha256,reference_program_sha256,
                membership_candidate_sha256,scope_review_sha256,anatomy_coverage_review_sha256))
            or review["source_asset_sha256"]!=source_asset_sha256
            or review["reference_program_sha256"]!=reference_program_sha256
            or review["membership_candidate_sha256"]!=membership_candidate_sha256
            or review["actor_scope_review_sha256"]!=scope_review_sha256
            or review["anatomy_coverage_review_sha256"]!=anatomy_coverage_review_sha256
            or type(review["level"]) is not int or review["level"]!=2
            or review["teacher_admission"] is not False
            or not _sha(review["visual_evidence_sha256"])
            or review["selection_kind"] not in ("ANATOMY_ONLY_SOURCE","REMOVAL_FROM_LAYERED_SOURCE")
            or type(review["reason"]) is not str or not review["reason"].strip()):
        raise ValueError("FACTORY_REFERENCE_ACTOR_L2_REVIEW_PIN")
    f=np.asarray(faces); selected=np.asarray(scope["actor_face_ids"]); b=np.asarray(bounds)
    if (scope["complete_candidate"] is not True or f.ndim!=2 or f.shape[1]!=3
            or f.dtype.kind not in "iu" or np.any(f<0) or selected.dtype!=np.int64
            or selected.ndim!=1 or not 0<len(selected)<=len(f)
            or np.any((selected<0)|(selected>=len(f))) or np.any(np.diff(selected)<=0)
            or b.shape!=(len(f),2) or b.dtype.kind not in "iu"
            or np.any(b<0) or np.any(b>2) or np.any(b[:,0]>b[:,1])):
        raise ValueError("FACTORY_REFERENCE_ACTOR_L2_DOMAIN")
    b=b[selected]; keep=b[:,0]>=2; remove=b[:,1]<2
    if not np.all(keep|remove) or not keep.any():
        raise ValueError("FACTORY_REFERENCE_ACTOR_L2_UNRESOLVED_OR_EMPTY")
    if (review["selection_kind"]=="ANATOMY_ONLY_SOURCE")!=bool(not remove.any()):
        raise ValueError("FACTORY_REFERENCE_ACTOR_L2_SELECTION_KIND")
    retained=selected[keep];excluded=selected[remove]
    if np.intersect1d(f[retained],f[excluded]).size:
        raise ValueError("FACTORY_REFERENCE_ACTOR_L2_SHARED_INDEX_HOLD")
    if (array_digest_v1(retained)!=review["retained_face_ids_sha256"]
            or array_digest_v1(excluded)!=review["excluded_face_ids_sha256"]):
        raise ValueError("FACTORY_REFERENCE_ACTOR_L2_ADDRESS_DRIFT")
    return retained.tolist()


def reviewed_actor_dressed_core_selection_v2(faces, scope, bounds, review, *,
        expected_review_sha256, source_asset_sha256, reference_program_sha256,
        membership_candidate_sha256, scope_review_sha256, dressed_review_sha256):
    """Render membership only: hair/accessory exclusion is not mechanics.

    External reviewed dressed-core evidence is required. This does not
    certify a removable instance, physical control, or pixel visibility.
    Equal L0/L1 selections are legal when explicitly reviewed.
    """
    fields={"schema","source_asset_sha256","reference_program_sha256",
        "membership_candidate_sha256","actor_scope_review_sha256","level",
        "retained_face_ids_sha256","excluded_face_ids_sha256","visual_evidence_sha256",
        "dressed_review_sha256","selection_kind","reason","teacher_admission"}
    pins=dict(source_asset_sha256=source_asset_sha256,reference_program_sha256=reference_program_sha256,
        membership_candidate_sha256=membership_candidate_sha256,actor_scope_review_sha256=scope_review_sha256,
        dressed_review_sha256=dressed_review_sha256)
    if (type(review) is not dict or set(review)!=fields
            or review["schema"]!="BUSTED.NativeActorDressedCoreSelectionReviewCandidate.v2"
            or not _sha(expected_review_sha256) or digest_json(review)!=expected_review_sha256
            or any(not _sha(v) or review[k]!=v for k,v in pins.items())
            or type(review["level"]) is not int or review["level"]!=1
            or review["teacher_admission"] is not False or not _sha(review["visual_evidence_sha256"])
            or review["selection_kind"] not in ("REVIEWED_SUBSET","REVIEWED_NO_OP")
            or type(review["reason"]) is not str or not review["reason"].strip()):
        raise ValueError("FACTORY_REFERENCE_DRESSED_CORE_REVIEW_PIN")
    f=np.asarray(faces); selected=np.asarray(scope["actor_face_ids"]); b=np.asarray(bounds)
    if (scope["complete_candidate"] is not True or f.ndim!=2 or f.shape[1]!=3
            or f.dtype.kind not in "iu" or np.any(f<0) or selected.dtype!=np.int64
            or selected.ndim!=1 or not 0<len(selected)<=len(f)
            or np.any((selected<0)|(selected>=len(f))) or np.any(np.diff(selected)<=0)
            or b.shape!=(len(f),2) or b.dtype.kind not in "iu"
            or np.any(b<0) or np.any(b>2) or np.any(b[:,0]>b[:,1])):
        raise ValueError("FACTORY_REFERENCE_DRESSED_CORE_DOMAIN")
    b=b[selected]; keep=b[:,0]>=1; remove=b[:,1]<1
    if not np.all(keep|remove) or not keep.any():
        raise ValueError("FACTORY_REFERENCE_DRESSED_CORE_UNRESOLVED_OR_EMPTY")
    if (review["selection_kind"]=="REVIEWED_NO_OP")!=bool(not remove.any()):
        raise ValueError("FACTORY_REFERENCE_DRESSED_CORE_SELECTION_KIND")
    retained=selected[keep]; excluded=selected[remove]
    if np.intersect1d(f[retained],f[excluded]).size:
        raise ValueError("FACTORY_REFERENCE_DRESSED_CORE_SHARED_INDEX_HOLD")
    if (array_digest_v1(retained)!=review["retained_face_ids_sha256"]
            or array_digest_v1(excluded)!=review["excluded_face_ids_sha256"]):
        raise ValueError("FACTORY_REFERENCE_DRESSED_CORE_ADDRESS_DRIFT")
    return retained.tolist()


def build_reference_render_plan_v1(*, arrays, max_level=None, membership_bounds=None, membership_only=False, level_reviewed, cameras,
        resolution, source_asset_sha256, reference_program_sha256,
        appearance_policy_sha256, renderer_sha256, native_reference_selection=None,
        membership_review_candidate=None, observation_identity=None, framing_policy=LEGACY_INPUT_POLICY,
        actor_scope_review=None,actor_scope_review_sha256=None,
        actor_scope_layer_review=None,actor_scope_layer_review_sha256=None,
        actor_scope_l2_review=None,actor_scope_l2_review_sha256=None):
    x,f=_geometry(arrays)
    h,w=_cameras(cameras,resolution,framing_policy=framing_policy)
    scope=None
    if actor_scope_review is not None or actor_scope_review_sha256 is not None:
        from .native_actor_scope_candidate_v1 import replay_native_actor_scope_review_v1
        if (type(actor_scope_review) is not dict or observation_identity is None
                or framing_policy!=SQUARE_INPUT_POLICY or not membership_only
                or native_reference_selection is None or membership_review_candidate is None):
            raise ValueError("FACTORY_REFERENCE_ACTOR_SCOPE_DIAGNOSTIC_REQUIRED")
        scope=replay_native_actor_scope_review_v1(f,len(x),
            source_candidate_sha256=actor_scope_review.get("source_candidate_sha256"),
            review=actor_scope_review,expected_review_sha256=actor_scope_review_sha256)
        if not scope["complete_candidate"]:
            raise ValueError("FACTORY_REFERENCE_ACTOR_SCOPE_UNKNOWN_HOLD")
    if framing_policy==SQUARE_INPUT_POLICY:
        points=x[np.unique(f) if scope is None else scope["actor_vertex_ids"]]
        for camera in cameras:
            delta=points-np.asarray(camera["origin"])
            px=delta@np.asarray(camera["right"]);py=delta@np.asarray(camera["up"])
            z=delta@np.asarray(camera["forward"])
            if (np.any(abs(px)>=camera["ortho_width"]/2)
                    or np.any(abs(py)>=camera["ortho_height"]/2)
                    or np.any(z<=camera["clip_start"]) or np.any(z>=camera["clip_end"])):
                raise ValueError("FACTORY_REFERENCE_FULL_ACTOR_FRUSTUM_HOLD")
    if any(not _sha(s) for s in (source_asset_sha256,reference_program_sha256,
                                 appearance_policy_sha256,renderer_sha256)):
        raise ValueError("FACTORY_REFERENCE_RENDER_IDENTITY")
    if membership_review_candidate is not None:
        from models.rss_vnext.factory_reference_layer_bank_v1 import replay_native_membership_ranges_v8
        review=replay_native_membership_ranges_v8(membership_review_candidate,
            faces=f.tolist(),source_asset_sha256=source_asset_sha256)
        if (max_level is not None or membership_bounds!=review["membership_bounds"]
                or list(level_reviewed)!=review["level_reviewed"]):
            raise ValueError("FACTORY_REFERENCE_MEMBERSHIP_REVIEW_DRIFT")
    if (type(membership_only) is not bool or (membership_only and membership_bounds is None)
            or (max_level is None) == (membership_bounds is None)):
        raise ValueError("FACTORY_REFERENCE_RENDER_MEMBERSHIP_POLICY")
    if membership_bounds is None:
        selected,receipt=build_native_face_selection_v1(faces=f.tolist(),
            max_level=max_level,level_reviewed=level_reviewed)
        membership_fields=dict(max_level=list(max_level))
    else:
        selected,receipt=build_native_face_selection_bounds_v2(faces=f.tolist(),
            membership_bounds=membership_bounds,level_reviewed=level_reviewed)
        membership_fields=dict(membership_bounds=[list(b) for b in membership_bounds])
        if membership_only:
            membership_fields["membership_only"]=True
    base=dict(schema=SCHEMA,source_asset_sha256=source_asset_sha256,
        reference_program_sha256=reference_program_sha256,
        reference_xyz_sha256=array_digest_v1(x),
        geometry_sha256={k:array_digest_v1(arrays[k]) for k in FACE_FIELDS},
        appearance_policy_sha256=appearance_policy_sha256,renderer_sha256=renderer_sha256,
        cameras=list(cameras),height=h,width=w,selection=receipt,
        **membership_fields,level_reviewed=list(level_reviewed))
    if framing_policy!=LEGACY_INPUT_POLICY:
        base["framing_policy"]=framing_policy
    if native_reference_selection is not None:
        from models.rss_vnext.reference_pose_policy_v8 import validate_native_reference_render_selection_v8
        base["native_reference_selection"]=validate_native_reference_render_selection_v8(
            native_reference_selection,asset=source_asset_sha256,program=reference_program_sha256)
    if membership_review_candidate is not None:
        base["membership_review_candidate"]=membership_review_candidate["identity"]
        base["membership_review_candidate_sha256"]=membership_review_candidate["candidate_sha256"]
    if observation_identity is not None:
        from .native_reference_observation_v8 import verify_observation_plan_binding_v8
        base["observation_identity"]=verify_observation_plan_binding_v8(observation_identity,arrays,
            source_asset_sha256,appearance_policy_sha256)
    if scope is not None:
        base.update(actor_scope_review=actor_scope_review,actor_scope_review_sha256=actor_scope_review_sha256,
            actor_scope_candidate_sha256=scope["candidate_sha256"],
            actor_scope_policy="SOURCE_REVIEWED_ACTOR_ONLY_OBSERVATION_DIAGNOSTIC_V1")
    l1=None
    if actor_scope_layer_review is not None or actor_scope_layer_review_sha256 is not None:
        if scope is None or membership_review_candidate is None or not level_reviewed[0]:
            raise ValueError("FACTORY_REFERENCE_ACTOR_L1_SCOPE_REQUIRED")
        if (type(actor_scope_layer_review) is dict and
                actor_scope_layer_review.get("schema")=="BUSTED.NativeActorDressedCoreSelectionReviewCandidate.v2"):
            if not level_reviewed[1]:
                raise ValueError("FACTORY_REFERENCE_DRESSED_CORE_LEVEL_REVIEW_REQUIRED")
            l1=reviewed_actor_dressed_core_selection_v2(f,scope,membership_bounds,actor_scope_layer_review,
                expected_review_sha256=actor_scope_layer_review_sha256,
                source_asset_sha256=source_asset_sha256,reference_program_sha256=reference_program_sha256,
                membership_candidate_sha256=membership_review_candidate["candidate_sha256"],
                scope_review_sha256=actor_scope_review_sha256,
                dressed_review_sha256=membership_review_candidate["identity"]["level_review_sha256"][1])
        else:
            l1=reviewed_actor_l1_selection_v1(f,scope,membership_bounds,actor_scope_layer_review,
                expected_review_sha256=actor_scope_layer_review_sha256,
                source_asset_sha256=source_asset_sha256,reference_program_sha256=reference_program_sha256,
                membership_candidate_sha256=membership_review_candidate["candidate_sha256"],
                scope_review_sha256=actor_scope_review_sha256)
        base.update(actor_scope_layer_review=actor_scope_layer_review,
            actor_scope_layer_review_sha256=actor_scope_layer_review_sha256)
    l2=None
    if actor_scope_l2_review is not None or actor_scope_l2_review_sha256 is not None:
        if scope is None or membership_review_candidate is None or not level_reviewed[0] or not level_reviewed[2]:
            raise ValueError("FACTORY_REFERENCE_ACTOR_L2_SCOPE_REQUIRED")
        l2=reviewed_actor_l2_selection_v1(f,scope,membership_bounds,actor_scope_l2_review,
            expected_review_sha256=actor_scope_l2_review_sha256,
            source_asset_sha256=source_asset_sha256,reference_program_sha256=reference_program_sha256,
            membership_candidate_sha256=membership_review_candidate["candidate_sha256"],
            scope_review_sha256=actor_scope_review_sha256,
            anatomy_coverage_review_sha256=membership_review_candidate["identity"]["level_review_sha256"][2])
        base.update(actor_scope_l2_review=actor_scope_l2_review,
            actor_scope_l2_review_sha256=actor_scope_l2_review_sha256)
    base_sha=digest_json(base)
    jobs=[]
    for i,ids in enumerate(selected):
        if scope is not None and i==1 and l1 is not None:
            job=dict(level=i,status="RENDER_CANDIDATE",base_sha256=base_sha,
                selected_faces=l1,selected_faces_sha256=digest_json(dict(
                    ordered_faces_sha256=receipt["ordered_faces_sha256"],indices=l1)))
            jobs.append(dict(job,recipe_sha256=digest_json(job)))
        elif scope is not None and i==2 and l2 is not None:
            job=dict(level=i,status="RENDER_CANDIDATE",base_sha256=base_sha,
                selected_faces=l2,selected_faces_sha256=digest_json(dict(
                    ordered_faces_sha256=receipt["ordered_faces_sha256"],indices=l2)))
            jobs.append(dict(job,recipe_sha256=digest_json(job)))
        elif scope is not None and i!=0:
            jobs.append(dict(level=i,status="WITHHELD_ACTOR_SCOPE_LAYER_REVIEW"))
        elif not receipt["level_valid"][i]:
            jobs.append(dict(level=i,status="WITHHELD_NATIVE_FACE_LEVEL"))
        else:
            selected_hash=receipt["selected_sha256"][i]
            if scope is not None:
                ids=scope["actor_face_ids"].tolist()
                selected_hash=digest_json(dict(ordered_faces_sha256=receipt["ordered_faces_sha256"],indices=ids))
            job=dict(level=i,status="RENDER_CANDIDATE",base_sha256=base_sha,
                selected_faces=list(ids),selected_faces_sha256=selected_hash)
            jobs.append(dict(job,recipe_sha256=digest_json(job)))
    return dict(base=base,base_sha256=base_sha,jobs=jobs,teacher_admission=False)


def verify_reference_render_plan_v1(plan, arrays):
    b=plan["base"]
    membership_review_candidate=None
    if "membership_review_candidate" in b:
        from models.rss_vnext.factory_reference_layer_bank_v1 import compile_native_membership_ranges_v8
        i=b["membership_review_candidate"]
        membership_review_candidate=compile_native_membership_ranges_v8(
            faces=arrays["faces"].tolist(),source_asset_sha256=b["source_asset_sha256"],
            ordered_faces_sha256=i["ordered_faces_sha256"],membership_ranges=i["membership_ranges"],
            level_review_sha256=i["level_review_sha256"])
    expected=build_reference_render_plan_v1(arrays=arrays,
        max_level=b.get("max_level"),membership_bounds=b.get("membership_bounds"),
        membership_only=b.get("membership_only",False),level_reviewed=b["level_reviewed"],
        cameras=b["cameras"],resolution=b["height"],
        source_asset_sha256=b["source_asset_sha256"],
        reference_program_sha256=b["reference_program_sha256"],
        appearance_policy_sha256=b["appearance_policy_sha256"],renderer_sha256=b["renderer_sha256"],
        native_reference_selection=b.get("native_reference_selection"),
        membership_review_candidate=membership_review_candidate,observation_identity=b.get("observation_identity"),
        framing_policy=b.get("framing_policy",LEGACY_INPUT_POLICY),
        actor_scope_review=b.get("actor_scope_review"),actor_scope_review_sha256=b.get("actor_scope_review_sha256"),
        actor_scope_layer_review=b.get("actor_scope_layer_review"),
        actor_scope_layer_review_sha256=b.get("actor_scope_layer_review_sha256"),
        actor_scope_l2_review=b.get("actor_scope_l2_review"),
        actor_scope_l2_review_sha256=b.get("actor_scope_l2_review_sha256"))
    if plan!=expected:
        raise ValueError("FACTORY_REFERENCE_RENDER_PLAN_DRIFT")
    return expected


def reference_soup_inputs_v1(plan, arrays, level):
    """Keep original face row IDs; the Blender worker selects actual polygons."""
    verified=verify_reference_render_plan_v1(plan,arrays)
    if type(level) is not int or not 0<=level<3:
        raise ValueError("FACTORY_REFERENCE_RENDER_LEVEL")
    job=verified["jobs"][level]
    if job["status"]!="RENDER_CANDIDATE":
        raise ValueError("FACTORY_REFERENCE_RENDER_LEVEL_WITHHELD")
    payload={k:np.asarray(arrays[k]).copy() for k in FACE_FIELDS}
    payload["rest_vertices_source_world"]=np.asarray(arrays["reference_vertices_source_world"]).copy()
    return payload,tuple(job["selected_faces"])


# Factory-only cameras. The original six-view Stage B ABI is immutable.
SUPPLEMENTAL_FIXED=(("top",0,90),("bottom",0,-90),("head",0,0),
    ("rear_right",135,0),("rear_left",225,0))+tuple(
    (f"{label}_{az}",az,el) for label,el in (("high",35),("low",-35))
    for az in (45,135,225,315))
SUPPLEMENTAL_RANDOM_COUNT=20


def build_supplemental_render_plan_v8(*,plan,arrays,head_landmarks=None,head_review_sha256=None):
    """Extra camera candidates, never new Stage B slots or source authority.

    Fit full actor once for all membership levels. Inherit the pinned front
    basis. Head crop is conditional on an independently supplied chord.
    """
    verify_reference_render_plan_v1(plan,arrays)
    base=plan["base"]
    if "actor_scope_policy" in base:
        raise ValueError("FACTORY_SUPPLEMENTAL_ACTOR_SCOPE_HOLD")
    if "native_reference_selection" not in base:
        raise ValueError("FACTORY_SUPPLEMENTAL_NATIVE_REFERENCE_REQUIRED")
    if (head_landmarks is None)!=(head_review_sha256 is None):
        raise ValueError("FACTORY_SUPPLEMENTAL_HEAD_REVIEW")
    head=None if head_landmarks is None else np.asarray(head_landmarks,dtype=np.float64)
    if head is not None and (head.shape!=(2,3) or not np.isfinite(head).all()
            or np.linalg.norm(head[1]-head[0])<=1e-12 or not _sha(head_review_sha256)):
        raise ValueError("FACTORY_SUPPLEMENTAL_HEAD_REVIEW")
    x,_=_geometry(arrays);c0=base["cameras"][0]
    frame=np.stack((c0["right"],c0["up"],-np.asarray(c0["forward"])),axis=1)
    centre=x.mean(0);v=(x-centre)@frame
    extent=float(np.max(np.ptp(v,axis=0)))
    if not np.isfinite(extent) or extent<=1e-12:
        raise ValueError("FACTORY_SUPPLEMENTAL_EXTENT")
    h,w=base["height"],base["width"]
    seed=int(sha256(("BUSTED.SupplementalCamera.v8:"+base["source_asset_sha256"]).encode()).hexdigest()[:16],16)
    rng=np.random.Generator(np.random.PCG64(seed))
    random=tuple((f"random_{i:02d}",float(a),float(np.degrees(np.arcsin(z))))
        for i,(a,z) in enumerate(zip(rng.uniform(0.,360.,SUPPLEMENTAL_RANDOM_COUNT),
                                    rng.uniform(-1.,1.,SUPPLEMENTAL_RANDOM_COUNT))))
    cameras=[];directions=[]
    for name,az,el in SUPPLEMENTAL_FIXED+random:
        if name=="head" and head is None:continue
        t,e=np.deg2rad([az,el])
        d=np.array([np.sin(t)*np.cos(e),np.sin(e),np.cos(t)*np.cos(e)])
        r=np.array([np.cos(t),0.,-np.sin(t)])
        u=np.cross(d,r);basis=np.stack((r,u,d),axis=1)
        q=v@basis;lo=q.min(0);hi=q.max(0)
        xy=(lo[:2]+hi[:2])/2
        span=max((hi[0]-lo[0])*h/w,hi[1]-lo[1])*1.08
        if name=="head":
            hp=(head-centre)@frame@basis
            xy=(hp[1]+.35*(hp[1]-hp[0]))[:2]
            span=max(float(np.linalg.norm(head[1]-head[0]))*3.5,span*.15)
        if not np.isfinite(span) or span<=1e-12:
            raise ValueError("FACTORY_SUPPLEMENTAL_EXTENT")
        distance=extent*2
        origin=centre+frame@basis@np.array([xy[0],xy[1],hi[2]+distance])
        cameras.append(dict(view=name,origin=origin.tolist(),right=(frame@r).tolist(),
            up=(frame@u).tolist(),forward=(-frame@d).tolist(),
            ortho_width=float(span*w/h),ortho_height=float(span),
            clip_start=float(distance*.5),clip_end=float(distance*1.5+hi[2]-lo[2])))
        directions.append(dict(view=name,azimuth_deg=float(az),elevation_deg=float(el)))
    _cameras(cameras,h,views=tuple(c["view"] for c in cameras),
        framing_policy=base.get("framing_policy",LEGACY_INPUT_POLICY))
    identity=dict(schema="BUSTED.NativeSupplementalRenderPlan.v8",parent_plan_sha256=plan["base_sha256"],
        source_asset_sha256=base["source_asset_sha256"],reference_program_sha256=base["reference_program_sha256"],
        height=h,width=w,head_landmarks=None if head is None else head.tolist(),
        head_review_sha256=head_review_sha256,head_status="WITHHELD_NO_REVIEWED_HEAD" if head is None else "CANDIDATE",
        seed=seed,directions=directions,cameras=cameras)
    return dict(identity=identity,plan_sha256=digest_json(identity),teacher_admission=False)


def verify_supplemental_render_plan_v8(supplemental,plan,arrays):
    i=supplemental["identity"]
    expected=build_supplemental_render_plan_v8(plan=plan,arrays=arrays,
        head_landmarks=i["head_landmarks"],head_review_sha256=i["head_review_sha256"])
    if expected!=supplemental:
        raise ValueError("FACTORY_SUPPLEMENTAL_PLAN_DRIFT")
    return expected


def select_supplemental_views_v8(*,supplemental,plan,arrays,level,visible_face_rows,
        estimated_bytes,max_bytes,min_random_area_gain):
    """Fixed extras plus greedy marginal area-hit proxy per estimated byte.

    Face-hit rows and cost estimates are external diagnostic inputs. This
    function does not certify physical visibility, opacity or storage usage.
    Budget is per level and supplemental retained channels only.
    """
    verify_supplemental_render_plan_v8(supplemental,plan,arrays)
    _,selected=reference_soup_inputs_v1(plan,arrays,level)
    names=[c["view"] for c in supplemental["identity"]["cameras"]]
    if (type(max_bytes) is not int or max_bytes<1
            or type(min_random_area_gain) not in (float,int)
            or not np.isfinite(min_random_area_gain) or not 0<=min_random_area_gain<=1
            or set(visible_face_rows)!=set(VIEWS)|set(names)
            or set(estimated_bytes)!=set(names)
            or any(type(v) is not int or v<1 for v in estimated_bytes.values())):
        raise ValueError("FACTORY_SUPPLEMENTAL_SELECTION_DOMAIN")
    x,f=_geometry(arrays);tri=x[f]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)*.5
    allowed=np.zeros(len(f),bool);allowed[list(selected)]=True
    mass=float(area[allowed].sum())
    if not np.isfinite(mass) or mass<=0:
        raise ValueError("FACTORY_SUPPLEMENTAL_AREA_HOLD")
    area/=mass;hits={}
    for name,rows in visible_face_rows.items():
        ids=np.asarray(rows)
        if (ids.ndim!=1 or (len(ids) and (ids.dtype.kind not in "iu"
                or np.any(ids<0) or np.any(ids>=len(f))))):
            raise ValueError("FACTORY_SUPPLEMENTAL_FACE_ADDRESS")
        ids=ids.astype(np.int64)
        if np.any(~allowed[ids]) or len(np.unique(ids))!=len(ids):
            raise ValueError("FACTORY_SUPPLEMENTAL_FACE_ADDRESS")
        hits[name]=ids
    union=np.zeros(len(f),bool)
    for name in VIEWS:union[hits[name]]=True
    initial=float(area[union].sum())
    fixed=[n for n in names if not n.startswith("random_")]
    cost=sum(estimated_bytes[n] for n in fixed)
    if cost>max_bytes:
        raise ValueError("FACTORY_SUPPLEMENTAL_FIXED_BUDGET_HOLD")
    kept=list(fixed)
    for name in fixed:union[hits[name]]=True
    fixed_area=float(area[union].sum())
    random=[n for n in names if n.startswith("random_")];trace=[]
    while random:
        feasible=[]
        for name in random:
            gain=float(area[hits[name][~union[hits[name]]]].sum())
            nb=estimated_bytes[name]
            if gain>0 and gain>=min_random_area_gain and cost+nb<=max_bytes:
                feasible.append((gain/nb,gain,-names.index(name),name))
        if not feasible:break
        _,gain,_,name=max(feasible)
        union[hits[name]]=True;kept.append(name);random.remove(name)
        cost+=estimated_bytes[name]
        trace.append(dict(view=name,marginal_face_area_fraction=gain,estimated_bytes=estimated_bytes[name]))
    body=dict(schema="BUSTED.NativeSupplementalViewSelection.v8",
        supplemental_plan_sha256=supplemental["plan_sha256"],level=level,
        parent_recipe_sha256=plan["jobs"][level]["recipe_sha256"],
        face_hit_sha256={k:array_digest_v1(np.sort(v)) for k,v in hits.items()},
        estimated_bytes=dict(estimated_bytes),max_bytes=max_bytes,min_random_area_gain=min_random_area_gain,
        selected_views=kept,initial_face_area_fraction=initial,fixed_face_area_fraction=fixed_area,
        selected_face_area_fraction=float(area[union].sum()),estimated_total_bytes=cost,
        random_selection_trace=trace,teacher_admission=False,visibility_qualified=False)
    return dict(body,selection_sha256=digest_json(body))
