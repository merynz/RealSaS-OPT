"""Renderer-defined source reference grid, not a predicted IRIS/TRELLIS teacher.

Recover the grid center and scale from the pinned physical orthographic
camera apparatus. Native mesh bounds, native hidden extent, generated
images and H never enter this calculation. Camera distance is a separate
optical-depth gauge, not image scale. No registry/admission is issued.
"""
import numpy as np
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1
from models.rss_vnext.realsas_camera_basis_policy_v1 import (
    NATIVE_CAMERA_BASIS_V1,NATIVE_VIEW_ORDER_V1,H_VIEW_ORDER_V1,
    native_reference_camera_bank_v1,require_conditioning_camera_basis_v1)


def _need(ok,why):
    if not ok:raise ValueError("NATIVE_SOURCE_REFERENCE_GRID_"+why)


def source_reference_grid_from_cameras_v1(cameras):
    _need(type(cameras) is list and len(cameras)==6
        and tuple(c["view"] for c in cameras)==NATIVE_VIEW_ORDER_V1,"ORDER")
    origin=np.asarray([c["origin"] for c in cameras],np.float64)
    axes=np.asarray([[c["right"],c["up"],c["forward"]] for c in cameras],np.float64)
    width=np.asarray([c["ortho_width"] for c in cameras],np.float64)
    height=np.asarray([c["ortho_height"] for c in cameras],np.float64)
    _need(origin.shape==(6,3) and axes.shape==(6,3,3) and width.shape==height.shape==(6,)
        and all(np.isfinite(v).all() for v in (origin,axes,width,height))
        and np.all(width>0) and np.allclose(width,height,atol=1e-9,rtol=0)
        and np.allclose(width,width[0],atol=1e-9,rtol=0),"DOMAIN")
    # The bank is a centered circular apparatus. Its front/back midpoint
    # determines the center; verify ALL other rows instead of a bbox guess.
    center=(origin[0]+origin[3])/2.
    half=float(width[0]/2.)
    adapter=CanonicalGridAdapterV1(torch.from_numpy(center.copy()),half,1.)
    normalized=adapter.to_grid(torch.from_numpy(origin)).numpy()
    rows=torch.from_numpy(np.concatenate((normalized,axes.reshape(6,9),
        (width/(2*half))[:,None]),axis=1))[None]
    require_conditioning_camera_basis_v1(rows,policy=NATIVE_CAMERA_BASIS_V1,view_order=NATIVE_VIEW_ORDER_V1)
    transverse=np.einsum("vi,vji->vj",origin-center,axes[:,:2])
    radius=-np.einsum("vi,vi->v",normalized,axes[:,2])
    _need(np.max(abs(transverse))<=1e-9*max(1.,half),"OPTICAL_CENTER")
    # The deterministic virtual trial uses identical screen geometry but
    # radius=2, not the actor-specific measured camera distance.
    virtual=native_reference_camera_bank_v1(dtype=torch.float64)
    # Prove affine projection parity over the whole chart: two linear
    # screen rows and the constant offset, in normalized screen units.
    linear=axes[:,:2]/(width[:,None,None]/2)
    virtual_linear=virtual[0,:,3:9].numpy().reshape(6,2,3)/half
    vo=virtual[0,:,:3].numpy()
    va=virtual[0,:,3:9].numpy().reshape(6,2,3)
    offset=-np.einsum("vi,vji->vj",origin,linear)
    voffset=-np.einsum("vi,vji->vj",np.broadcast_to(center,(6,3)),virtual_linear)-np.einsum("vi,vji->vj",vo,va)
    linear_error=float(np.max(abs(linear-virtual_linear)))
    offset_error=float(np.max(abs(offset-voffset)))
    _need(max(linear_error,offset_error)<=2e-9,"PROJECTION_AFFINE_DRIFT")
    order=[NATIVE_VIEW_ORDER_V1.index(v) for v in H_VIEW_ORDER_V1]
    return dict(adapter=adapter,source_cameras_native=rows,
        virtual_trial_native=virtual,virtual_trial_h=virtual[:,order].contiguous(),
        normalized_source_radius=float(radius[0]),optical_center_residual=float(np.max(abs(transverse))),
        linear_projection_max_abs=linear_error,offset_projection_max_abs=offset_error)


def prepare_native_trs_source_grid_candidate_v1(observation_identity,cameras,*,expected_observation_sha256):
    _need(type(observation_identity) is dict
        and observation_identity.get("schema")=="BUSTED.NativeTRSRetainedObservationRebindCandidate.v1"
        and digest_json(observation_identity)==expected_observation_sha256
        and observation_identity.get("transported_source_cameras_sha256")==digest_json(cameras)
        and observation_identity.get("teacher_admission") is False
        and observation_identity.get("training_admission") is False
        and observation_identity.get("iris_grid_qualified") is False
        and observation_identity.get("height")==observation_identity.get("width"),"OBSERVATION_PIN")
    return _bind_source_grid_v1(observation_identity,cameras,expected_observation_sha256)


def _bind_source_grid_v1(observation_identity,cameras,expected_observation_sha256):
    v=source_reference_grid_from_cameras_v1(cameras)
    a=v["adapter"]
    identity=dict(schema="BUSTED.NativeTRSSourceReferenceGridCandidate.v1",
        observation_binding_sha256=expected_observation_sha256,
        binder_sha256=observation_identity["binder_sha256"],
        source_candidate_sha256=observation_identity["source_candidate_sha256"],
        source_camera_sha256=digest_json(cameras),camera_basis_policy=NATIVE_CAMERA_BASIS_V1,
        grid_center=a.center.tolist(),grid_radius_inf=a.radius_inf,grid_fill=a.fill,
        source_reference_adapter_sha256=a.sha256(),
        source_normalized_camera_sha256=tensor_pin_v1(v["source_cameras_native"]),
        virtual_trial_native_sha256=tensor_pin_v1(v["virtual_trial_native"]),
        virtual_trial_h_sha256=tensor_pin_v1(v["virtual_trial_h"]),
        **{k:v[k] for k in ("normalized_source_radius","optical_center_residual",
            "linear_projection_max_abs","offset_projection_max_abs")},
        grid_authority="PINNED_RENDERER_PROJECTION_ONLY",
        actor_native_extent_used=False,virtual_trial_radius_is_depth_gauge=True,
        generated_camera_review_qualified=False,iris_grid_qualified=False,
        trellis_grid_qualified=False,teacher_admission=False,training_admission=False)
    return dict(**v,identity=identity,binding_sha256=digest_json(identity))


def prepare_native_trs_fresh_source_grid_candidate_v1(raw_candidate,record,*,binder_identity,
        prior_record,prior_binder_identity,frame_evidence,prior_frame_evidence,
        fresh_root,expected_results_byte_sha256,expected_render_commit):
    """Verify a newly executed F05/F06 source bank, never relabel it retained.

    Source-world render is pinned to the prior reference chart and transported
    into the reviewed final chart. All delivery bytes and every native ray
    address are verified before the shared optical grid owner runs.
    No pixel-footprint, generated-grid or training qualification.
    """
    from pathlib import Path
    from hashlib import sha256
    import json
    from PIL import Image
    from .native_trs_record_v1 import verify_native_trs_source_join_v1
    from .native_reference_render_plan_v1 import verify_reference_render_plan_v1,array_digest_v1
    from .native_trs_global_orientation_candidate_v1 import rotate_native_trs_arrays_v1
    from .native_trs_observation_rebind_candidate_v1 import transport_retained_observation_v1
    from .native_reference_ray_bank_v8 import replay_ray_bank_v8
    from .native_actor_scope_candidate_v1 import compile_native_actor_scope_candidate_v1
    root=Path(fresh_root)
    def file_pin(p):
        with p.open("rb") as f:return sha256(f.read()).hexdigest()
    def load(name):
        return json.loads((root/name).read_text())
    def bank(name):
        with np.load(root/name,allow_pickle=False) as z:return {k:z[k] for k in z.files}
    a,i,z,_=verify_native_trs_source_join_v1(raw_candidate,record)
    _,_,old,_=verify_native_trs_source_join_v1(raw_candidate,prior_record)
    _need(file_pin(root/"RESULTS.json")==expected_results_byte_sha256,"FRESH_RESULTS_PIN")
    result=load("RESULTS.json"); status=load("STATUS.json")
    _need(status["status"]=="PASS_FRESH_OBSERVATION_RAY_CANDIDATE_ONLY"
        and status["results_sha256"]==expected_results_byte_sha256
        and status["repository_commit"]==expected_render_commit
        and result["fresh_render"] is True
        and result["binder_sha256"]==record.candidate_sha256
        and result["prior_binder_sha256"]==prior_record.candidate_sha256
        and result["source_candidate_sha256"]==record.source_candidate_sha256
        and result["source_asset_sha256"]==record.source_asset_sha256
        and all(result[k] is False and status[k] is False for k in ("training_admission","teacher_admission","model_executed","optimizer_step_performed")),"FRESH_STATUS")
    files=result["files"]
    _need(type(files) is dict and bool(files),"FRESH_FILES")
    for name,pin in files.items():
        q=(root/name)
        _need(q.resolve().is_relative_to(root.resolve()) and q.is_file() and file_pin(q)==pin,"FRESH_FILE_PIN:"+name)
    required={"RENDER_PLAN.json","RENDER_ARRAYS.npz","SOURCE_RENDER_JOIN.json","FRESH_CAMERA_TRANSPORT.json",
        "CHART_CAMERAS.json","RENDER_RECEIPT.json","RAYS/RAY_DIAGNOSTIC.json","FRESH_OBSERVATION_ATLAS.png"}
    _need(required.issubset(files),"FRESH_REQUIRED_FILES")
    _need(digest_json(binder_identity)==record.candidate_sha256
        and digest_json(prior_binder_identity)==prior_record.candidate_sha256
        and digest_json(frame_evidence)==binder_identity["frame_review_sha256"]
        and digest_json(prior_frame_evidence)==prior_binder_identity["frame_review_sha256"]
        and frame_evidence["schema"]=="BUSTED.NativeTRSGlobalOrientationTransportEvidence.v1"
        and frame_evidence["prior_binder_sha256"]==prior_record.candidate_sha256
        and frame_evidence["prior_frame_review_sha256"]==digest_json(prior_frame_evidence)
        and frame_evidence["reference_pose_changed"] is False and frame_evidence["source_geometry_changed"] is False
        and record.reference_state_id==prior_record.reference_state_id==result["reference_state_id"]
        and record.reference_state_index==prior_record.reference_state_index
        and record.state_ids==prior_record.state_ids,"FRESH_CHART_LINEAGE")
    rotated=rotate_native_trs_arrays_v1(old,np.asarray(frame_evidence["chart_rotation"]),record.reference_state_index)
    _need(all(array_digest_v1(rotated[k])==array_digest_v1(z[k]) for k in z if k!="replay_error"),"FRESH_CHART_ARRAY_DRIFT")
    plan=load("RENDER_PLAN.json"); arrays=bank("RENDER_ARRAYS.npz"); join=load("SOURCE_RENDER_JOIN.json")
    verify_reference_render_plan_v1(plan,arrays)
    base=plan["base"]; job=plan["jobs"][0]; h,w=base["height"],base["width"]
    _need(h==w and job["status"]=="RENDER_CANDIDATE"
        and base["source_asset_sha256"]==record.source_asset_sha256
        and plan["base_sha256"]==result["source_plan_sha256"]
        and digest_json(join)==base["reference_program_sha256"]
        and join["binder_sha256"]==prior_record.candidate_sha256
        and join["frame_evidence_sha256"]==digest_json(prior_frame_evidence)
        and join["reference_state_id"]==record.reference_state_id
        and join["reference_state_index"]==record.reference_state_index
        and join["independent_evaluator_sha256"]==prior_binder_identity["independent_evaluator_sha256"]
        and join["teacher_admission"] is False,"FRESH_PLAN")
    x=arrays["reference_vertices_source_world"]
    state=prior_frame_evidence["source_state"]
    prefix="default" if record.reference_state_index==0 else "selected"
    _need(array_digest_v1(x)==join["independent_xyz_sha256"]==state[prefix+"_xyz_sha256"]
        and join["independent_world_sha256"]==state[prefix+"_world_sha256"],"FRESH_SOURCE_STATE")
    for k,q in (("faces","faces"),("face_owner_privileged","primitive_owner"),
            ("face_material_privileged","material_ids"),("triangle_uv","triangle_uv_gltf"),("triangle_uv_valid","triangle_uv_valid")):
        _need(np.array_equal(arrays[k],a[q]),"FRESH_SOURCE_ADDRESS")
    scope=compile_native_actor_scope_candidate_v1(raw_candidate,review=base["actor_scope_review"],
        expected_review_sha256=base["actor_scope_review_sha256"])
    _need(scope["complete_candidate"] and np.array_equal(job["selected_faces"],scope["actor_face_ids"]),"FRESH_SCOPE")
    cams=load("CHART_CAMERAS.json"); tr=load("FRESH_CAMERA_TRANSPORT.json")
    _need(digest_json(tr)==result["camera_transport_sha256"]
        and tr["binder_sha256"]==record.candidate_sha256 and tr["prior_binder_sha256"]==prior_record.candidate_sha256
        and tr["orientation_review_sha256"]==frame_evidence["orientation_review_sha256"]
        and tr["source_plan_sha256"]==plan["base_sha256"]
        and tr["source_cameras_sha256"]==digest_json(base["cameras"])
        and tr["chart_cameras_sha256"]==digest_json(cams),"FRESH_CAMERA_PIN")
    t=transport_retained_observation_v1(x,z["reference_xyz"],base["cameras"],cams,
        origin=binder_identity["frame_origin"],rotation=binder_identity["frame_rotation"],scale=binder_identity["frame_scale"],height=h,width=w)
    rr=load("RENDER_RECEIPT.json"); rays=load("RAYS/RAY_DIAGNOSTIC.json")
    _need(digest_json(rr)==result["render_receipt_sha256"]==rays["render_receipt_sha256"]
        and digest_json(rays)==result["ray_receipt_sha256"]
        and rr["base_sha256"]==rays["render_plan_sha256"]==plan["base_sha256"]
        and rr["recipe_sha256"]==rays["recipe_sha256"]==job["recipe_sha256"]
        and rr["selected_faces_sha256"]==job["selected_faces_sha256"]
        and rr["observation_policy_sha256"]==rays["observation_policy_sha256"]==base["appearance_policy_sha256"]
        and rays["source_asset_sha256"]==record.source_asset_sha256 and rays["level"]==0
        and rr["teacher_admission"] is False and rays["teacher_admission"] is False
        and len(rr["views"])==len(rr["normal_views"])==len(rays["views"])==len(cams)==6,"FRESH_RENDER_RAY_PIN")
    hits=0; maximum=0.
    for j,c in enumerate(cams):
        r=rays["views"][j]; v=rr["views"][j]; n=rr["normal_views"][j]
        _need(v["view"]==n["view"]==r["view"]==c["view"]
            and v["render_face_ids_sha256"]==n["render_face_ids_sha256"]==r["render_face_ids_sha256"]
            and r["rgba_normal_alpha_mismatch_pixels"]==0,"FRESH_VIEW")
        ims=[]
        for row,name in ((v,f"V{j}.png"),(n,f"N{j}.png")):
            key="FRESH_RENDER/"+name
            _need(row["file"]==name and files.get(key)==row["sha256"],"FRESH_IMAGE_PIN")
            with Image.open(root/key) as im:
                _need(im.size==(w,h) and im.mode=="RGBA","FRESH_IMAGE_DOMAIN")
                ims.append(np.asarray(im).copy())
        _need(np.array_equal(ims[0][...,3],ims[1][...,3]) and np.any(ims[0][...,3]),"FRESH_IMAGE_ALPHA")
        for name in ("geometric_stack","render_stack"):
            q=r[name]; key="RAYS/"+q["file"]
            _need(q["file"] in (f"GEOMETRIC_{j}.npz",f"RENDER_{j}.npz") and files.get(key)==q["sha256"],"FRESH_RAY_PIN")
            b=bank(key)
            _need(set(b)=={"indptr","face_ids","barycentric","depth","depth_tie","parallel_uncertain"}
                and len(b["face_ids"])==q["hits"] and np.isin(b["face_ids"],scope["actor_face_ids"]).all(),"FRESH_RAY_DOMAIN")
            b.update(height=h,width=w)
            replay_ray_bank_v8(b,x,arrays["faces"],base["cameras"][j])
            b["depth"]=b["depth"]/binder_identity["frame_scale"]
            maximum=max(maximum,replay_ray_bank_v8(b,z["reference_xyz"],a["faces"],c))
            if name=="geometric_stack":hits+=q["hits"]
    _need(hits==result["geometric_hits"] and hits>0,"FRESH_HIT_COUNT")
    observation=dict(schema="BUSTED.NativeTRSFreshObservationBindingCandidate.v1",
        binder_sha256=record.candidate_sha256,source_candidate_sha256=record.source_candidate_sha256,
        prior_binder_sha256=prior_record.candidate_sha256,source_results_byte_sha256=expected_results_byte_sha256,
        source_plan_sha256=plan["base_sha256"],render_receipt_sha256=digest_json(rr),
        ray_receipt_sha256=digest_json(rays),camera_transport_sha256=digest_json(tr),
        transported_source_cameras_sha256=digest_json(cams),height=h,width=w,
        geometric_hits=hits,chart_ray_replay_max_abs=maximum,
        chart_geometry_max_l2=t["chart_max_l2"],pixel_footprint_qualified=False,
        iris_grid_qualified=False,teacher_admission=False,training_admission=False)
    out=_bind_source_grid_v1(observation,cams,digest_json(observation))
    return dict(**out,observation_identity=observation)
