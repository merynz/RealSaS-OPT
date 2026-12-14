"""Rebind already rendered source observations to a new native TRS chart.

The actual source-world render plan and image bytes remain authoritative.
Transport the original cameras; do not substitute approximately equal
recomputed cameras as the original renderer input. No new render receipt,
pixel-footprint truth, calibrated IRIS/TRELLIS grid or teacher admission.
"""
from pathlib import Path
from hashlib import sha256
import numpy as np
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_reference_render_plan_v1 import array_digest_v1,verify_reference_render_plan_v1
from .native_observation_camera_transport_v1 import transport_observation_cameras_v1
from .native_trs_record_v1 import verify_native_trs_source_join_v1
from .native_actor_scope_candidate_v1 import compile_native_actor_scope_candidate_v1
from .native_reference_ray_bank_v8 import replay_ray_bank_v8

SCHEMA="BUSTED.NativeTRSRetainedObservationRebindCandidate.v1"


def _need(ok,why):
    if not ok: raise ValueError("NATIVE_TRS_OBSERVATION_REBIND_"+why)


def _file_pin(p):
    h=sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def transport_retained_observation_v1(source_xyz,chart_xyz,source_cameras,chart_cameras,*,origin,rotation,scale,height,width):
    """All vertices, all six camera pixel projections, and depth similarity."""
    x=np.asarray(source_xyz,dtype=np.float64);y=np.asarray(chart_xyz,dtype=np.float64)
    _need(x.shape==y.shape and x.ndim==2 and x.shape[1]==3 and len(x)>0
        and np.isfinite(x).all() and np.isfinite(y).all(),"GEOMETRY")
    R=np.asarray(rotation,dtype=np.float64);o=np.asarray(origin,dtype=np.float64)
    cams=transport_observation_cameras_v1(source_cameras,o,R,scale)
    _need(len(cams)==len(chart_cameras)==6 and type(height) is int and type(width) is int
        and height==width and height>0,"CAMERA_COUNT")
    ge=float(np.max(np.linalg.norm((x-o)@R/scale-y,axis=1)))
    _need(ge<=2e-9,"CHART_GEOMETRY")
    cam_err=px_err=depth_err=normal_err=0.
    for a,b,c in zip(source_cameras,cams,chart_cameras):
        _need(a["view"]==b["view"]==c["view"] and set(b)==set(c),"CAMERA_ORDER")
        for k in ("origin","right","up","forward","ortho_width","ortho_height","clip_start","clip_end"):
            u=np.asarray(b[k]);v=np.asarray(c[k])
            _need(u.shape==v.shape and np.isfinite(v).all(),"CAMERA_DOMAIN")
            cam_err=max(cam_err,float(np.max(abs(u-v))))
            _need(np.allclose(u,v,atol=2e-9,rtol=0),"CAMERA_DRIFT")
        pa=x-np.asarray(a["origin"]);pb=y-np.asarray(b["origin"])
        for k,n,span in (("right",width,"ortho_width"),("up",height,"ortho_height")):
            px_err=max(px_err,float(np.max(abs(pa@np.asarray(a[k])/a[span]-pb@np.asarray(b[k])/b[span])))*n)
        depth_err=max(depth_err,float(np.max(abs(pa@np.asarray(a["forward"])/scale-pb@np.asarray(b["forward"])))))
        # Camera-space normal components are invariant under a proper rotation.
        ba=np.stack([a["right"],a["up"],-np.asarray(a["forward"])],axis=1)
        bb=np.stack([b["right"],b["up"],-np.asarray(b["forward"])],axis=1)
        normal_err=max(normal_err,float(np.max(abs(R@bb-ba))))
    _need(px_err<=1e-7 and depth_err<=2e-9 and normal_err<=1e-9,"PROJECTION_DRIFT")
    return dict(cameras=cams,chart_max_l2=ge,camera_max_abs=cam_err,
        pixel_projection_max_abs=px_err,depth_max_abs=depth_err,normal_basis_max_abs=normal_err)


def prepare_native_trs_retained_observation_rebind_candidate_v1(raw_candidate,record,*,binder_identity,
        frame_evidence,lineage,expected_lineage_sha256,structural_identity,expected_structural_sha256,
        camera_receipt,scope_review,expected_scope_review_sha256,old_plan,old_arrays,old_join,
        expected_old_plan_sha256,render_receipt,ray_receipt,render_root,ray_root):
    """Use exact prior F05/F06 source observations, not generated condition views."""
    from PIL import Image
    a,i,z,_=verify_native_trs_source_join_v1(raw_candidate,record)
    _need(digest_json(binder_identity)==record.candidate_sha256
        and digest_json(frame_evidence)==binder_identity["frame_review_sha256"]
        and frame_evidence.get("schema")=="BUSTED.NativeTRSGlobalOrientationTransportEvidence.v1"
        and frame_evidence.get("reference_pose_changed") is False
        and frame_evidence.get("source_geometry_changed") is False
        and digest_json(lineage)==expected_lineage_sha256
        and lineage["new_binder_sha256"]==record.candidate_sha256
        and lineage["frame_evidence_sha256"]==digest_json(frame_evidence)
        and lineage["old_binder_sha256"]==frame_evidence["prior_binder_sha256"]
        and lineage["new_structural_sha256"]==expected_structural_sha256
        and lineage["teacher_admission"] is False and lineage["training_admission"] is False
        and digest_json(structural_identity)==expected_structural_sha256
        and structural_identity["binder_sha256"]==record.candidate_sha256
        and structural_identity["scope_review_sha256"]==expected_scope_review_sha256,
        "LINEAGE_PIN")
    verify_reference_render_plan_v1(old_plan,old_arrays)
    base=old_plan["base"];job=old_plan["jobs"][0]
    _need(old_plan["base_sha256"]==expected_old_plan_sha256
        and digest_json(old_join)==base["reference_program_sha256"]
        and old_join["binder_sha256"]==lineage["old_binder_sha256"]
        and old_join["frame_evidence_sha256"]==frame_evidence["prior_frame_review_sha256"]
        and old_join["reference_state_id"]==record.reference_state_id
        and old_join["reference_state_index"]==record.reference_state_index
        and old_join["independent_evaluator_sha256"]==binder_identity["independent_evaluator_sha256"]
        and base["source_asset_sha256"]==record.source_asset_sha256
        and old_join["teacher_admission"] is False
        and old_join.get("observation_frame_policy")=="SOURCE_DECLARED_UP_ANATOMICAL_YAW_V1"
        and old_join["observation_camera_sha256"]==digest_json(base["cameras"])
        and job["status"]=="RENDER_CANDIDATE","OLD_SOURCE_JOIN")
    x=old_arrays["reference_vertices_source_world"]
    _need(array_digest_v1(x)==old_join["independent_xyz_sha256"],"SOURCE_XYZ_PIN")
    if record.reference_state_index!=0:
        _need(old_join["independent_xyz_sha256"]==binder_identity["selected_independent_xyz_sha256"]
            and old_join["independent_world_sha256"]==binder_identity["selected_source_world_sha256"],
            "AUTHORED_STATE_PIN")
    for k,q in (("faces","faces"),("face_owner_privileged","primitive_owner"),
            ("face_material_privileged","material_ids"),("triangle_uv","triangle_uv_gltf"),
            ("triangle_uv_valid","triangle_uv_valid")):
        _need(np.array_equal(old_arrays[k],a[q]),"SOURCE_ADDRESS_DRIFT")
    scope=compile_native_actor_scope_candidate_v1(raw_candidate,review=scope_review,
        expected_review_sha256=expected_scope_review_sha256)
    _need(scope["complete_candidate"] and np.array_equal(job["selected_faces"],scope["actor_face_ids"]),
        "ACTOR_SCOPE_DRIFT")
    cam=camera_receipt["camera_bank"]
    _need(camera_receipt["binder_sha256"]==record.candidate_sha256
        and camera_receipt["orientation_review_sha256"]==frame_evidence["orientation_review_sha256"]
        and camera_receipt["camera_bank_sha256"]==digest_json(cam)
        and camera_receipt["teacher_admission"] is False,"NEW_CAMERA_PIN")
    t=transport_retained_observation_v1(x,z["reference_xyz"],base["cameras"],cam["cameras"],
        origin=binder_identity["frame_origin"],rotation=binder_identity["frame_rotation"],
        scale=binder_identity["frame_scale"],height=base["height"],width=base["width"])
    _need(render_receipt["base_sha256"]==expected_old_plan_sha256
        and render_receipt["recipe_sha256"]==job["recipe_sha256"]
        and render_receipt["selected_faces_sha256"]==job["selected_faces_sha256"]
        and render_receipt["observation_policy_sha256"]==base["appearance_policy_sha256"]
        and render_receipt["teacher_admission"] is False
        and ray_receipt["render_receipt_sha256"]==digest_json(render_receipt)
        and ray_receipt["render_plan_sha256"]==expected_old_plan_sha256
        and ray_receipt["recipe_sha256"]==job["recipe_sha256"]
        and ray_receipt["source_asset_sha256"]==record.source_asset_sha256
        and ray_receipt["observation_policy_sha256"]==base["appearance_policy_sha256"]
        and ray_receipt["level"]==0 and ray_receipt["teacher_admission"] is False
        and len(render_receipt["views"])==len(render_receipt["normal_views"])==len(ray_receipt["views"])==6,
        "RETAINED_RENDER_PIN")
    rows=[];scale=binder_identity["frame_scale"]
    for j,c in enumerate(t["cameras"]):
        v=render_receipt["views"][j];n=render_receipt["normal_views"][j];r=ray_receipt["views"][j]
        _need(v["view"]==n["view"]==r["view"]==c["view"]
            and v["file"]==f"V{j}.png" and n["file"]==f"N{j}.png"
            and v["render_face_ids_sha256"]==n["render_face_ids_sha256"]==r["render_face_ids_sha256"],
            "IMAGE_ADDRESS")
        images=[]
        for q in (v,n):
            path=Path(render_root)/q["file"]
            _need(_file_pin(path)==q["sha256"],"IMAGE_BYTES")
            with Image.open(path) as im:
                _need(im.size==(base["width"],base["height"]) and im.mode=="RGBA","IMAGE_DOMAIN")
                images.append(np.asarray(im).copy())
        _need(np.array_equal(images[0][...,3],images[1][...,3])
            and r["rgba_normal_alpha_mismatch_pixels"]==0,"ALPHA_DRIFT")
        stacks={}
        for name in ("geometric_stack","render_stack"):
            q=r[name];fname=q["file"]
            _need(fname in (f"GEOMETRIC_{j}.npz",f"RENDER_{j}.npz"),"RAY_FILE")
            if fname not in stacks:
                path=Path(ray_root)/fname
                _need(_file_pin(path)==q["sha256"],"RAY_BYTES")
                with np.load(path,allow_pickle=False) as bank:
                    _need(set(bank.files)=={"indptr","face_ids","barycentric","depth","depth_tie","parallel_uncertain"},"RAY_FIELDS")
                    b={k:bank[k] for k in bank.files}
                _need(len(b["face_ids"])==q["hits"] and np.isin(b["face_ids"],scope["actor_face_ids"]).all(),"RAY_ADDRESS")
                b.update(height=base["height"],width=base["width"])
                b["depth"]=b["depth"]/scale
                residual=replay_ray_bank_v8(b,z["reference_xyz"],z["faces"],c)
                stacks[fname]=dict(file=fname,sha256=q["sha256"],hits=q["hits"],chart_replay_max_abs=residual)
            _need(stacks[fname]["sha256"]==q["sha256"] and stacks[fname]["hits"]==q["hits"],"RAY_ALIAS")
        rows.append(dict(view=c["view"],rgb_sha256=v["sha256"],normal_sha256=n["sha256"],
            geometric_stack=stacks[r["geometric_stack"]["file"]],render_stack=stacks[r["render_stack"]["file"]],
            alpha_mismatch_pixels=0))
    identity=dict(schema=SCHEMA,binder_sha256=record.candidate_sha256,
        structural_binding_sha256=expected_structural_sha256,lineage_sha256=expected_lineage_sha256,
        source_candidate_sha256=record.source_candidate_sha256,reference_state_id=record.reference_state_id,
        old_render_plan_sha256=expected_old_plan_sha256,old_render_receipt_sha256=digest_json(render_receipt),
        old_ray_receipt_sha256=digest_json(ray_receipt),old_join_sha256=digest_json(old_join),
        actor_scope_review_sha256=expected_scope_review_sha256,actor_faces=len(scope["actor_face_ids"]),
        camera_bank_candidate_sha256=camera_receipt["camera_bank_sha256"],
        transported_source_cameras_sha256=digest_json(t["cameras"]),
        source_depth_to_chart_factor=1./scale,views=rows,rgb_policy=render_receipt["rgb_policy"],
        normal_policy=render_receipt["normal_policy"],height=base["height"],width=base["width"],
        **{k:v for k,v in t.items() if k!="cameras"},render_reexecuted=False,
        old_render_receipt_replaced=False,pixel_footprint_qualified=False,
        iris_grid_qualified=False,teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),cameras=t["cameras"])
