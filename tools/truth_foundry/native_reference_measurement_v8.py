"""F05 measured file producer + F06 bounded rectangular native ray bank.

Use actual RGBA and actual rendered normal images. Unknown owner/depth is
never a fabricated visible face. Normal convention and material opacity
review are independent inputs; this writer does not issue registry rows.
"""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
import json
import numpy as np
from PIL import Image
from .native_reference_render_plan_v1 import (
    verify_reference_render_plan_v1,array_digest_v1,VIEWS,
)
from .native_reference_ray_bank_v8 import (
    measure_rectangular_ray_bank_v8,replay_ray_bank_v8,opaque_pixel_candidates_v8,
)
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

SCHEMA="BUSTED.NativeReferenceMeasurementCandidate.v8"
NORMAL_POLICY="CAMERA_X_RIGHT_Y_UP_Z_TOWARD_CAMERA_GEOMETRY_TRUE_NORMAL_LINEAR_RGB_V1"


def _image(root,row,expected_file,hw):
    if row["file"]!=expected_file:raise ValueError("FACTORY_MEASURE_RENDER_ADDRESS")
    with (Path(root)/expected_file).open("rb") as f:raw=f.read(32*1024**2+1)
    if len(raw)>32*1024**2 or sha256(raw).hexdigest()!=row["sha256"]:
        raise ValueError("FACTORY_MEASURE_RENDER_BYTES_DRIFT")
    with Image.open(BytesIO(raw)) as im:
        if im.format!="PNG" or im.mode!="RGBA" or im.size!=(hw[1],hw[0]):
            raise ValueError("FACTORY_MEASURE_RENDER_IMAGE_DOMAIN")
        return np.array(im,copy=True)


def measure_reference_render_bank_v8(*,plan,arrays,level,render_root,render_receipt,
        expected_render_receipt_sha256,face_opaque,face_semantic,target_cameras,
        reviewed_measurement_binding,output,max_pairs,max_hits,tie_epsilon,
        alpha_tolerance_u8=0,anatomical_face_regions=None):
    """Produce the actual F05 pass archive and separate F06 ray evidence.

    The input review binds source geometry, candidate normal encoding,
    opaque face mask, face labels and camera tensor bytes. It does not prove
    correctness alone. Alpha comparisons are exact by default. A nonzero
    mismatch is retained as an invalid pixel, never hidden by filling valid.
    This stage may run in a disposable diagnostic directory before admission.
    """
    verify_reference_render_plan_v1(plan,arrays)
    if "actor_scope_policy" in plan["base"]:
        raise ValueError("FACTORY_MEASURE_ACTOR_SCOPE_DIAGNOSTIC_ONLY")
    if (type(level) is not int or not 0<=level<3 or plan["jobs"][level]["status"]!="RENDER_CANDIDATE"
            or digest_json(render_receipt)!=expected_render_receipt_sha256
            or render_receipt.get("teacher_admission") is not False
            or render_receipt.get("normal_policy")!=NORMAL_POLICY
            or render_receipt.get("schema")!="BUSTED.NativeReferenceRGBACandidate.v1"):
        raise ValueError("FACTORY_MEASURE_RENDER_RECEIPT")
    base=plan["base"];job=plan["jobs"][level];h,w=base["height"],base["width"]
    if any(render_receipt.get(k)!=job[k] for k in ("base_sha256","recipe_sha256","selected_faces_sha256")):
        raise ValueError("FACTORY_MEASURE_RENDER_JOB_DRIFT")
    rows=render_receipt["views"];normals=render_receipt["normal_views"]
    if tuple(r["view"] for r in rows)!=VIEWS or tuple(r["view"] for r in normals)!=VIEWS:
        raise ValueError("FACTORY_MEASURE_RENDER_VIEW_ORDER")
    v=arrays["reference_vertices_source_world"];f=arrays["faces"];m=len(f)
    opacity=np.asarray(face_opaque);sem=np.asarray(face_semantic);cam=np.asarray(target_cameras)
    expected=dict(schema="BUSTED.NativeReferenceMeasurementReview.v8",
        render_plan_sha256=plan["base_sha256"],render_receipt_sha256=expected_render_receipt_sha256,
        level=level,normal_policy=NORMAL_POLICY,face_opaque_sha256=array_digest_v1(opacity),
        face_semantic_sha256=array_digest_v1(sem),target_cameras_sha256=array_digest_v1(cam),
        camera_convention_independently_reviewed=True,normal_convention_independently_reviewed=True)
    if base.get("membership_only",False):
        expected.update(material_opacity_independently_reviewed=True,
                        physical_role_channel="NOT_SUPPLIED")
        if np.any(sem != -1):
            raise ValueError("FACTORY_MEASURE_MEMBERSHIP_ONLY_SEMANTIC_CLAIM")
    else:
        expected["material_opacity_and_semantics_independently_reviewed"]=True
    # Optional independently reviewed anatomical regions are separate from
    # physical SLR labels and from skin influence proxies.
    if anatomical_face_regions is not None:
        if ("native_reference_selection" not in base
                or not isinstance(anatomical_face_regions,dict) or not anatomical_face_regions
                or any(type(k) is not str or not k or k.startswith("semantic:") or k=="full_selected"
                    or np.asarray(a).shape!=(m,) or np.asarray(a).dtype!=np.bool_
                    for k,a in anatomical_face_regions.items())):
            raise ValueError("FACTORY_MEASURE_ANATOMICAL_REGION_DOMAIN")
        expected.update(anatomical_region_masks_sha256={k:array_digest_v1(a)
            for k,a in anatomical_face_regions.items()},anatomical_regions_independently_reviewed=True)
    elif ("anatomical_region_masks_sha256" in reviewed_measurement_binding
            or "anatomical_regions_independently_reviewed" in reviewed_measurement_binding):
        raise ValueError("FACTORY_MEASURE_ANATOMICAL_REGION_MISSING")
    if (any(reviewed_measurement_binding.get(k)!=val for k,val in expected.items())
            or opacity.shape!=(m,) or opacity.dtype!=np.bool_
            or sem.shape!=(m,) or sem.dtype.kind!="i" or np.any(sem< -1)
            or cam.shape!=(1,6,13) or cam.dtype!=np.float32 or not np.isfinite(cam).all()
            or type(alpha_tolerance_u8) is not int or not 0<=alpha_tolerance_u8<=2):
        raise ValueError("FACTORY_MEASURE_EXTERNAL_BINDING_REQUIRED")
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    fields={k:[] for k in ("normal_encoded_rgb","valid","depth","semantic","pixel_owner")}
    evidence=[]
    selected=np.zeros(len(f),dtype=bool);selected[job["selected_faces"]]=True
    neutral_regions={f"semantic:{int(k)}":sem==k for k in np.unique(sem[selected]) if k>=0}
    if anatomical_face_regions is not None:
        neutral_regions.update(anatomical_face_regions)
    neutral_owners=[]
    remaining_pairs=max_pairs;remaining_hits=max_hits
    for i,c in enumerate(base["cameras"]):
        rgba=_image(render_root,rows[i],f"V{i}.png",(h,w))
        normal=_image(render_root,normals[i],f"N{i}.png",(h,w))
        if remaining_pairs<=0 or remaining_hits<=0:raise ValueError("FACTORY_MEASURE_BANK_BUDGET_HOLD")
        ray=measure_rectangular_ray_bank_v8(v,f,job["selected_faces"],c,height=h,width=w,
            max_pairs=remaining_pairs,max_hits=remaining_hits,tie_epsilon=tie_epsilon)
        remaining_pairs-=ray["tested_pairs"];remaining_hits-=ray["geometric_hit_count"]
        error=replay_ray_bank_v8(ray,v,f,c)
        pix=opaque_pixel_candidates_v8(ray,rgba=rgba,face_opaque=opacity,face_semantic=sem)
        delta=np.abs(rgba[...,3].astype(np.int16)-normal[...,3].astype(np.int16))
        valid=delta<=alpha_tolerance_u8
        # Normal is a real linear-vector image pass, white-composited in
        # the existing Stage B RGB convention. Do not substitute normals
        # from a geometry-only first-hit heuristic.
        a=normal[...,3:4].astype(np.float32)/255
        color=normal[...,:3].astype(np.float32)/255
        fields["normal_encoded_rgb"].append((color*a+1-a).transpose(2,0,1))
        fields["valid"].append(valid[None].astype(np.float32))
        for k in ("depth","semantic","pixel_owner"):fields[k].append(pix[k])
        side=root/f"RAY_{i}.npz"
        np.savez_compressed(side,**{k:ray[k] for k in ("indptr","face_ids","barycentric","depth","depth_tie","parallel_uncertain")},
            centre_candidate_known=pix["centre_candidate_known"],background_candidate=pix["background_candidate"])
        evidence.append(dict(view=c["view"],ray_file=side.name,ray_sha256=sha256(side.read_bytes()).hexdigest(),
            tested_pairs=ray["tested_pairs"],hits=ray["geometric_hit_count"],max_hit_replay_abs=error,
            ambiguous_depth_pixels=int(ray["depth_tie"].sum()),parallel_uncertain_pixels=int(ray["parallel_uncertain"].sum()),
            owner_candidates=int((pix["pixel_owner"]>=0).sum()),unknown_pixels=int((~pix["centre_candidate_known"]).sum()),
            alpha_mismatch_pixels=int((~valid).sum()),alpha_max_delta_u8=int(delta.max()),
            geometry_only_stack=True,transmittance_measured=False))
        if base.get("native_reference_selection") is not None:
            from .native_neutral_pose_v8 import measure_neutral_ray_region_support_v8
            # An RGB/normal alpha disagreement cannot provide positive
            # neutral image support. Unknown remains in opportunity count.
            owner=np.where(valid,pix["pixel_owner"],-1)
            neutral_owners.append(owner)
            evidence[-1]["native_neutral_ray_support"]=dict(
                full_selected=measure_neutral_ray_region_support_v8(ray,owner,selected),
                reviewed_semantic_ids={str(int(k)):measure_neutral_ray_region_support_v8(
                    ray,owner,selected & (sem==k))
                    for k in np.unique(sem[selected]) if k>=0})
            if anatomical_face_regions is not None:
                evidence[-1]["native_neutral_ray_support"]["reviewed_anatomical_regions"]={
                    k:measure_neutral_ray_region_support_v8(ray,owner,selected & a)
                    for k,a in anatomical_face_regions.items()}

    payload={k:np.stack(rows)[None] for k,rows in fields.items()}
    payload["target_cameras"]=cam.copy()
    file=root/"PASSES.npz";np.savez_compressed(file,**payload)
    receipt=dict(schema=SCHEMA,render_receipt_sha256=expected_render_receipt_sha256,
        render_plan_sha256=plan["base_sha256"],recipe_sha256=job["recipe_sha256"],
        selected_faces_sha256=job["selected_faces_sha256"],level=level,
        reviewed_measurement_binding_sha256=digest_json(reviewed_measurement_binding),
        passes_sha256=sha256(file.read_bytes()).hexdigest(),pass_arrays_sha256={k:array_digest_v1(x) for k,x in payload.items()},
        rays=evidence,normal_policy=NORMAL_POLICY,alpha_tolerance_u8=alpha_tolerance_u8,
        rgb_normal_alpha_parity=bool(np.all(payload["valid"]==1)),
        source_pixel_owner_independently_qualified=False,source_transmittance_qualified=False,
        teacher_admission=False)
    if neutral_owners:
        from .native_neutral_pose_v8 import measure_neutral_surface_hit_support_v8
        receipt["native_neutral_surface_hit_support"]=measure_neutral_surface_hit_support_v8(
            v,f,job["selected_faces"],np.stack(neutral_owners),neutral_regions)
    (root/"MEASUREMENT.json").write_text(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return receipt



def measure_source_observation_rays_v8(*,plan,arrays,level,render_root,render_receipt,
        expected_render_receipt_sha256,source,output,max_pairs,max_hits,tie_epsilon):
    """R15E diagnostic bridge to the existing F06 native-address ray owner.

    Separate the complete geometric stack from the actual view-culled render
    stack. Opaque centre candidates are NOT pixel-footprint owner truth.
    Do not emit PASSES.npz, a registry row, or Stage B validity: source normal
    transport and pixel-footprint/material interventions need independent review.
    """
    from .native_reference_observation_v8 import (
        material_specs_v8, observation_view_faces_v8, _array_pin,
    )
    verify_reference_render_plan_v1(plan,arrays)
    base=plan["base"]
    identity=base.get("observation_identity")
    if (identity is None or type(level) is not int or not 0<=level<3
            or plan["jobs"][level]["status"]!="RENDER_CANDIDATE"
            or digest_json(render_receipt)!=expected_render_receipt_sha256
            or render_receipt.get("schema")!="BUSTED.NativeReferenceRGBACandidate.v1"
            or render_receipt.get("teacher_admission") is not False
            or render_receipt.get("observation_policy_sha256")!=base["appearance_policy_sha256"]
            or render_receipt.get("normal_policy")!=identity["normal_policy"]
            or render_receipt.get("rgb_policy")!=identity["rgb_policy"]):
        raise ValueError("FACTORY_OBSERVATION_RAY_RECEIPT")
    job=plan["jobs"][level]
    if any(render_receipt.get(k)!=job[k] for k in ("base_sha256","recipe_sha256","selected_faces_sha256")):
        raise ValueError("FACTORY_OBSERVATION_RAY_JOB_DRIFT")
    if (type(max_pairs) is not int or not 0<max_pairs<=96_000_000
            or type(max_hits) is not int or not 0<max_hits<=16_000_000):
        raise ValueError("FACTORY_OBSERVATION_RAY_BUDGET")
    with Path(source).open("rb") as file:
        raw=file.read(32*1024**2+1)
    if len(raw)>32*1024**2 or sha256(raw).hexdigest()!=base["source_asset_sha256"]:
        raise ValueError("FACTORY_OBSERVATION_RAY_SOURCE_DRIFT")
    specs=material_specs_v8(json.loads(raw),rgb_policy=identity["rgb_policy"],
        material_workflow_sha256=identity.get("material_workflow_sha256"))
    double_sided=np.array([m["double_sided"] for m in specs],dtype=bool)
    mat=np.asarray(arrays["face_material_privileged"])
    if np.any(mat<0) or np.any(mat>=len(specs)):
        raise ValueError("FACTORY_OBSERVATION_RAY_MATERIAL_ADDRESS")
    # Raw OPAQUE mode is a candidate rule, not independent alpha evidence.
    opaque=np.array([m["alpha_mode"]=="OPAQUE" for m in specs],dtype=bool)[mat]
    sem=np.full(len(mat),-1,dtype=np.int64)
    rows=render_receipt["views"];normals=render_receipt["normal_views"]
    if tuple(r["view"] for r in rows)!=VIEWS or tuple(r["view"] for r in normals)!=VIEWS:
        raise ValueError("FACTORY_OBSERVATION_RAY_VIEW_ORDER")
    root=Path(output);root.mkdir(parents=True,exist_ok=False)
    v=arrays["reference_vertices_source_world"];f=arrays["faces"]
    h,w=base["height"],base["width"];selected=np.asarray(job["selected_faces"],dtype=np.int64)
    remaining_pairs=max_pairs;remaining_hits=max_hits;reports=[]
    def cast(ids,c):
        nonlocal remaining_pairs,remaining_hits
        if remaining_pairs<=0 or remaining_hits<=0:
            raise ValueError("FACTORY_OBSERVATION_RAY_BUDGET_HOLD")
        bank=measure_rectangular_ray_bank_v8(v,f,ids,c,height=h,width=w,
            max_pairs=remaining_pairs,max_hits=remaining_hits,tie_epsilon=tie_epsilon)
        remaining_pairs-=bank["tested_pairs"];remaining_hits-=bank["geometric_hit_count"]
        replay=replay_ray_bank_v8(bank,v,f,c)
        return bank,replay
    def save(bank,path):
        np.savez_compressed(path,**{k:bank[k] for k in (
            "indptr","face_ids","barycentric","depth","depth_tie","parallel_uncertain")})
        return dict(file=path.name,sha256=sha256(path.read_bytes()).hexdigest(),
            tested_pairs=bank["tested_pairs"],hits=bank["geometric_hit_count"])
    for i,c in enumerate(base["cameras"]):
        rgba=_image(render_root,rows[i],f"V{i}.png",(h,w))
        normal=_image(render_root,normals[i],f"N{i}.png",(h,w))
        visible,_=observation_view_faces_v8(arrays,selected,c,double_sided)
        for row in (rows[i],normals[i]):
            if (row.get("render_face_ids_sha256")!=_array_pin(visible)
                    or row.get("render_face_count")!=len(visible)
                    or row.get("native_selected_face_count")!=len(selected)
                    or row.get("pixel_filter_type")!=identity["pixel_filter"]
                    or row.get("filter_width")!=identity["filter_width"]
                    or row.get("samples")!=identity["samples"]):
                raise ValueError("FACTORY_OBSERVATION_RAY_RENDER_SUPPORT_DRIFT")
        geometric,gerr=cast(selected,c)
        gp=save(geometric,root/f"GEOMETRIC_{i}.npz")
        gp["replay_max_abs"]=gerr
        if np.array_equal(visible,selected):
            rendered,rerr=geometric,gerr
            rp=dict(gp,identical_to_geometric=True)
        else:
            rendered,rerr=cast(visible,c)
            rp=save(rendered,root/f"RENDER_{i}.npz")
            rp.update(replay_max_abs=rerr,identical_to_geometric=False)
        pix=opaque_pixel_candidates_v8(rendered,rgba=rgba,face_opaque=opaque,face_semantic=sem)
        fg=rgba[...,3]>0
        count=np.diff(rendered["indptr"]).reshape(h,w)
        delta=np.abs(rgba[...,3].astype(np.int16)-normal[...,3].astype(np.int16))
        # A centre candidate is never renamed a qualified footprint owner.
        reports.append(dict(view=c["view"],native_selected_faces=len(selected),
            render_faces=len(visible),render_face_ids_sha256=_array_pin(visible),
            geometric_stack=gp,render_stack=rp,foreground_pixels=int(fg.sum()),
            foreground_without_render_centre_hit=int((fg&(count==0)).sum()),
            foreground_without_opaque_centre_candidate=int((fg&(pix["pixel_owner"]<0)).sum()),
            rgba_normal_alpha_mismatch_pixels=int((delta!=0).sum()),
            rgba_normal_alpha_max_delta_u8=int(delta.max()),
            centre_owner_candidates=int((pix["pixel_owner"]>=0).sum()),
            centre_candidates_are_footprint_truth=False))
    receipt=dict(schema="BUSTED.SourceObservationRayDiagnostic.v8",
        render_plan_sha256=plan["base_sha256"],recipe_sha256=job["recipe_sha256"],
        render_receipt_sha256=expected_render_receipt_sha256,level=level,
        observation_policy_sha256=base["appearance_policy_sha256"],source_asset_sha256=base["source_asset_sha256"],
        tie_epsilon=float(tie_epsilon),views=reports,
        normal_transport_independently_qualified=False,source_transmittance_qualified=False,
        source_pixel_owner_independently_qualified=False,stage_b_validity_qualified=False,
        teacher_admission=False)
    (root/"RAY_DIAGNOSTIC.json").write_text(json.dumps(receipt,sort_keys=True,indent=2,allow_nan=False)+"\n")
    return receipt


def qualify_measured_reference_ray_v8(bank,*,pixel_x,pixel_y,face_ids,barycentric,
        standalone_alpha,standalone_premultiplied_linear_rgb,measured_full_alpha,
        measured_full_premultiplied_linear_rgb,measured_removal_alpha,
        measured_removal_premultiplied_linear_rgb,measurement_tolerance,tie_epsilon,footprint_converged):
    """Reuse existing measured appearance court on exact F06 ray addresses.

    Full/standalone/removal must come from real material interventions at
    this pixel; no opaque heuristic is substituted. The caller must bind
    the actual intervention receipts to the render plan independently.
    """
    from models.iris.truth.ray_appearance_measurement_v1 import qualify_measured_ray_appearance_v1
    h,w=bank["height"],bank["width"]
    if type(pixel_x) is not int or type(pixel_y) is not int or not 0<=pixel_x<w or not 0<=pixel_y<h:
        raise ValueError("FACTORY_MEASURE_RAY_PIXEL")
    p=pixel_y*w+pixel_x;sl=slice(bank["indptr"][p],bank["indptr"][p+1])
    if (not np.array_equal(np.asarray(face_ids),bank["face_ids"][sl])
            or not np.array_equal(np.asarray(barycentric),bank["barycentric"][sl])):
        raise ValueError("FACTORY_MEASURE_INTERVENTION_ADDRESS_DRIFT")
    return qualify_measured_ray_appearance_v1(bank["depth"][sl],standalone_alpha,
        standalone_premultiplied_linear_rgb,measured_full_alpha,measured_full_premultiplied_linear_rgb,
        measured_removal_alpha,measured_removal_premultiplied_linear_rgb,
        complete=not bool(bank["parallel_uncertain"][pixel_y,pixel_x]),tie_epsilon=tie_epsilon,
        measurement_tolerance=measurement_tolerance,footprint_converged=footprint_converged)
