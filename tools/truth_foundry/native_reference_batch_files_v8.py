"""F05 file-to-existing-batch binding; independent registry remains authority.

PNG RGBA comes from actual source render jobs. Normal, validity, camera,
depth, semantic and pixel-owner arrays must come from independent render
measurement; absent passes do not become synthetic tensors. No teacher
publication. All source/render bytes are verified against external pins.
"""
from pathlib import Path
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import numpy as np
import torch
from PIL import Image
from .native_reference_render_plan_v1 import VIEWS,verify_reference_render_plan_v1,array_digest_v1
from .native_factory_actor_v1 import bind_factory_reference_batches_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json,is_membership_only_policy_v2
from models.rss_vnext.realsas_single_reference_stage_a_v1 import SingleReferenceSourceBatchV1,composite_white
from models.rss_vnext.realsas_native_stage_b_reference_v1 import stage_b_input_from_canonical_v1
from models.rss_vnext.realsas_native_stage_b_trainer_v1 import NativeStageBBatchV1
from models.rss_vnext.reference_image_supervision_v8 import (
    IMAGE_SCOPE,CAMERA_POLICY,image_only_scope_v8,require_image_supervision_review_v8,
)

PASS_KEYS={"normal_encoded_rgb","valid","target_cameras","depth","semantic","pixel_owner"}


def _read(path,pin,max_bytes):
    if type(pin) is not str or len(pin)!=64:raise ValueError("FACTORY_F05_FILE_PIN")
    with Path(path).open("rb") as s:raw=s.read(max_bytes+1)
    if len(raw)>max_bytes or sha256(raw).hexdigest()!=pin:raise ValueError("FACTORY_F05_FILE_DRIFT")
    return raw


def _rgba(path,pin,hw=None):
    with Image.open(BytesIO(_read(path,pin,32*1024**2))) as im:
        w,h=im.size
        if im.format!="PNG" or im.mode!="RGBA" or min(h,w)<8 or max(h,w)>2048 or (hw and (h,w)!=tuple(hw)):
            raise ValueError("FACTORY_F05_RGBA_DOMAIN")
        data=np.array(im,copy=True)
    return torch.from_numpy(data).permute(2,0,1)[None].float()/255.


def read_reference_rgba_bank_v8(*,plan,arrays,level,render_root,render_receipt,expected_receipt_sha256):
    verify_reference_render_plan_v1(plan,arrays)
    if (type(level) is not int or not 0<=level<3 or digest_json(render_receipt)!=expected_receipt_sha256
            or render_receipt.get("schema")!="BUSTED.NativeReferenceRGBACandidate.v1"
            or render_receipt.get("teacher_admission") is not False
            or plan["jobs"][level]["status"]!="RENDER_CANDIDATE"):
        raise ValueError("FACTORY_F05_RENDER_RECEIPT")
    job=plan["jobs"][level];base=plan["base"]
    if any(render_receipt.get(k)!=job[k] for k in ("base_sha256","recipe_sha256","selected_faces_sha256")):
        raise ValueError("FACTORY_F05_RENDER_JOB_DRIFT")
    rows=render_receipt["views"]
    if len(rows)!=6 or tuple(r["view"] for r in rows)!=VIEWS:
        raise ValueError("FACTORY_F05_VIEW_ORDER")
    rgb=[]
    for i,r in enumerate(rows):
        if r["file"]!=f"V{i}.png":raise ValueError("FACTORY_F05_VIEW_FILE_ADDRESS")
        rgb.append(_rgba(Path(render_root)/r["file"],r["sha256"],(base["height"],base["width"])))
    return torch.stack(rgb,dim=1)


def measure_source_observation_image_bank_v8(*,plan,arrays,level,render_root,render_receipt,
        expected_receipt_sha256):
    """Replay exact observed PNGs, not depth/semantic/pixel owner.
    This computes a candidate. Independent appearance, normal, alpha and
    physical camera review remain required for a source registry row.
    """
    base=plan["base"];job=plan["jobs"][level]
    identity=base.get("observation_identity")
    from models.rss_vnext.reference_framing_policy_v8 import SQUARE_INPUT_POLICY
    if (base.get("framing_policy")!=SQUARE_INPUT_POLICY or base["height"]!=base["width"]
            or not isinstance(identity,dict)
            or render_receipt.get("observation_policy_sha256")!=base["appearance_policy_sha256"]
            or render_receipt.get("normal_policy")!=identity.get("normal_policy")
            or render_receipt.get("rgb_policy")!=identity.get("rgb_policy")
            or render_receipt.get("source_scope_changed") is not False):
        raise ValueError("FACTORY_AB_IMAGE_OBSERVATION_DRIFT")
    rgba=read_reference_rgba_bank_v8(plan=plan,arrays=arrays,level=level,render_root=render_root,
        render_receipt=render_receipt,expected_receipt_sha256=expected_receipt_sha256)
    hw=(base["height"],base["width"])
    normals=render_receipt.get("normal_views",())
    if tuple(r["view"] for r in normals)!=VIEWS:
        raise ValueError("FACTORY_AB_IMAGE_NORMAL_VIEW_ORDER")
    if any(r["file"]!=f"N{i}.png" for i,r in enumerate(normals)):
        raise ValueError("FACTORY_AB_IMAGE_NORMAL_FILE_ADDRESS")
    normal=torch.stack([_rgba(Path(render_root)/r["file"],r["sha256"],hw)
                        for r in normals],dim=1)
    if normal.shape!=rgba.shape:
        raise ValueError("FACTORY_AB_IMAGE_NORMAL_FILE_ADDRESS")
    # All-valid is a *measured image-channel agreement*, not a statement
    # that every antialiased foreground pixel has one native owner.
    valid=(rgba[:,:,3:4]==normal[:,:,3:4]).float()
    if not torch.all(valid==1):
        raise ValueError("FACTORY_AB_IMAGE_ALPHA_PARITY_HOLD")
    if not torch.all((rgba[:,:,3].flatten(2).sum(-1)>0)):
        raise ValueError("FACTORY_AB_IMAGE_EMPTY_VIEW")
    cameras=np.asarray([[list(c["origin"])+list(c["right"])+list(c["up"])+
        list(c["forward"])+[c["ortho_width"]/2] for c in base["cameras"]]],dtype=np.float32)
    a=normal[:,:,3:4];norm=normal[:,:,:3]*a+1-a
    payload=dict(normal_encoded_rgb=norm.numpy(),valid=valid.numpy(),target_cameras=cameras)
    receipt=dict(schema="BUSTED.NativeReferenceImageMeasurementCandidate.v8",
        scope=IMAGE_SCOPE,render_plan_sha256=plan["base_sha256"],level=level,
        render_receipt_sha256=expected_receipt_sha256,recipe_sha256=job["recipe_sha256"],
        selected_faces_sha256=job["selected_faces_sha256"],
        rgb_policy=identity["rgb_policy"],normal_policy=identity["normal_policy"],
        physical_camera_policy=CAMERA_POLICY,rgb_normal_alpha_parity=True,
        image_arrays_sha256={k:array_digest_v1(v) for k,v in payload.items()},
        source_pixel_owner_independently_qualified=False,source_transmittance_qualified=False,
        teacher_admission=False)
    return rgba,payload,receipt


def _passes(path,pin,hw):
    raw=_read(path,pin,512*1024**2)
    with ZipFile(BytesIO(raw)) as z:
        names=z.namelist()
        if len(names)!=len(set(names)) or set(names)!={k+".npy" for k in PASS_KEYS} or sum(x.file_size for x in z.infolist())>512*1024**2:
            raise ValueError("FACTORY_F05_PASS_ARCHIVE_DOMAIN")
    with np.load(BytesIO(raw),allow_pickle=False) as z:a={k:z[k] for k in z.files}
    h,w=hw
    shapes=dict(normal_encoded_rgb=(1,6,3,h,w),valid=(1,6,1,h,w),depth=(1,6,h,w),
        semantic=(1,6,h,w),pixel_owner=(1,6,h,w),target_cameras=(1,6,13))
    for k,x in a.items():
        if x.shape!=shapes[k] or (k in ("semantic","pixel_owner") and x.dtype.kind not in "iu") or (
            k not in ("semantic","pixel_owner") and (x.dtype!=np.float32 or not np.isfinite(x).all())):
            raise ValueError("FACTORY_F05_PASS_TENSOR_DOMAIN:"+k)
    if not np.all(a["valid"]==1) or not np.all((a["normal_encoded_rgb"]>=0)&(a["normal_encoded_rgb"]<=1)):
        raise ValueError("FACTORY_F05_INCOMPLETE_NORMAL_OR_VALID")
    return a


def bind_native_reference_files_v8(*,manifest,registry,plan,arrays,levels,stage_a=None):
    """Load exact F05 files then invoke existing A/B source courts.

    levels: independently pinned existing render receipt, directory, pass
    archive and qualification key for each available level. Full front must
    come from level 0. Withheld levels are not rendered or substituted.
    stage_a: independently pinned original RGBA and actual original-valid
    file plus canonical-valid file. A targets the same canonical front.
    """
    verify_reference_render_plan_v1(plan,arrays)
    base=plan["base"];hw=(base["height"],base["width"]);asset=base["source_asset_sha256"]
    observation="observation_identity" in base
    # The original R15E diagnostic is never promoted to a ray pass archive.
    # An externally reviewed image-only route is separate and opt-in.
    banks={};passes={}
    if not isinstance(levels,dict) or 0 not in levels:raise ValueError("FACTORY_F05_FULL_FRONT_REQUIRED")
    for level,job in levels.items():
        if type(level) is not int or not 0<=level<3:raise ValueError("FACTORY_F05_LEVEL")
        key=job.get("key")
        row=registry.get(key,{}) if key is not None else registry.get((stage_a or {}).get("key"),{})
        if key is None and (level!=0 or stage_a is None):
            raise ValueError("FACTORY_F05_UNBOUND_RENDER_LEVEL")
        if observation:
            if not image_only_scope_v8(row):
                raise ValueError("FACTORY_F05_SOURCE_OBSERVATION_CONSUMER_QUALIFICATION_HOLD")
            require_image_supervision_review_v8(row,registry,stage="A" if key is None else "B")
        elif image_only_scope_v8(row):
            raise ValueError("FACTORY_AB_IMAGE_OBSERVATION_PLAN_REQUIRED")
        if (row.get("factory_render_receipt_sha256")!=job["receipt_sha256"]
                or row.get("source_asset_sha256")!=asset
                or (key is not None and (
                    (not observation and row.get("factory_render_pass_archive_sha256")!=job.get("passes_sha256"))
                    or row.get("semantic_level")!=level
                    or row.get("factory_base_render_recipe_sha256")!=plan["base_sha256"]))):
            raise ValueError("FACTORY_F05_EXTERNAL_PASS_BINDING_REQUIRED")
        if observation and key is not None:
            if any(k in job for k in ("passes_path","passes_sha256","measurement_receipt")):
                raise ValueError("FACTORY_AB_IMAGE_FOREIGN_RAY_PASSES")
            rgba,a,measured=measure_source_observation_image_bank_v8(plan=plan,arrays=arrays,level=level,
                render_root=job["root"],render_receipt=job["receipt"],expected_receipt_sha256=job["receipt_sha256"])
            if row.get("factory_image_measurement_sha256")!=digest_json(measured):
                raise ValueError("FACTORY_AB_IMAGE_MEASUREMENT_DRIFT")
            if bool(base.get("membership_only",False)) != is_membership_only_policy_v2(row.get("factory_semantic_policy")):
                raise ValueError("FACTORY_F05_MEMBERSHIP_POLICY_DRIFT")
            banks[level]=rgba;passes[level]=a
            continue
        rgba=read_reference_rgba_bank_v8(plan=plan,arrays=arrays,level=level,render_root=job["root"],
            render_receipt=job["receipt"],expected_receipt_sha256=job["receipt_sha256"])
        banks[level]=rgba
        if key is None:
            continue
        measurement=job.get("measurement_receipt")
        if measurement is not None:
            if (measurement.get("schema")!="BUSTED.NativeReferenceMeasurementCandidate.v8"
                    or row.get("factory_render_measurement_sha256")!=digest_json(measurement)
                    or measurement.get("render_receipt_sha256")!=job["receipt_sha256"]
                    or measurement.get("render_plan_sha256")!=plan["base_sha256"]
                    or measurement.get("recipe_sha256")!=plan["jobs"][level]["recipe_sha256"]
                    or measurement.get("selected_faces_sha256")!=plan["jobs"][level]["selected_faces_sha256"]
                    or measurement.get("passes_sha256")!=job["passes_sha256"]
                    or measurement.get("rgb_normal_alpha_parity") is not True
                    or measurement.get("teacher_admission") is not False):
                raise ValueError("FACTORY_F05_MEASUREMENT_BINDING_DRIFT")
        a=_passes(job["passes_path"],job["passes_sha256"],hw)
        if measurement is not None and measurement.get("pass_arrays_sha256")!={k:array_digest_v1(v) for k,v in a.items()}:
            raise ValueError("FACTORY_F05_MEASUREMENT_ARRAY_DRIFT")
        # Native owner is the original face ROW, not an inferred label.
        if bool(base.get("membership_only",False)) != is_membership_only_policy_v2(row.get("factory_semantic_policy")):
            raise ValueError("FACTORY_F05_MEMBERSHIP_POLICY_DRIFT")
        if base.get("membership_only",False) and np.any(a["semantic"] != -1):
            raise ValueError("FACTORY_F05_MEMBERSHIP_ONLY_SEMANTIC_CLAIM")
        owner=a["pixel_owner"];selected=plan["jobs"][level]["selected_faces"]
        if np.any(owner< -1) or np.any(~np.isin(owner[owner>=0],selected)):
            raise ValueError("FACTORY_F05_PIXEL_OWNER_ADDRESS_DRIFT")
        for field,key in (("depth","source_layer_depth_sha256"),("semantic","source_layer_semantic_sha256"),
                          ("pixel_owner","source_layer_pixel_owner_sha256")):
            if row.get(key)!=array_digest_v1(a[field]):raise ValueError("FACTORY_F05_PASS_RECEIPT_DRIFT:"+field)
        # Camera encoding is reviewed and bound externally. Do not infer
        # observation cameras from generated views or reinterpret the rows.
        passes[level]=a
    front=banks[0][:,0];full_front=composite_white(front)
    from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY
    crop=stage_b_input_from_canonical_v1(full_front,resolution=hw[0],policy=base.get("framing_policy",LEGACY_INPUT_POLICY))
    b=[]
    for level,job in sorted(levels.items()):
        if level not in passes:
            continue
        rgba=banks[level];a=passes[level]
        b.append(NativeStageBBatchV1(job["key"],full_front,crop,
            rgba[:,:,:3]*rgba[:,:,3:4]+(1-rgba[:,:,3:4]),torch.from_numpy(a["normal_encoded_rgb"]),
            rgba[:,:,3:4],torch.from_numpy(a["valid"]),torch.from_numpy(a["target_cameras"])))
    native_a=None
    if stage_a is not None:
        row=registry.get(stage_a["key"],{})
        if observation:
            require_image_supervision_review_v8(row,registry,stage="A")
        elif image_only_scope_v8(row):
            raise ValueError("FACTORY_AB_IMAGE_OBSERVATION_PLAN_REQUIRED")
        for field in ("source_rgba_file_sha256","source_valid_file_sha256","canonical_valid_file_sha256"):
            if row.get(field)!=stage_a[field]:raise ValueError("FACTORY_F05_STAGE_A_FILE_BINDING")
        if row.get("factory_render_receipt_sha256")!=levels[0]["receipt_sha256"]:
            raise ValueError("FACTORY_F05_STAGE_A_FRONT_BINDING")
        original=_rgba(stage_a["source_path"],stage_a["source_rgba_file_sha256"])
        def mask(path,pin,shape):
            raw=_read(path,pin,32*1024**2);a=np.load(BytesIO(raw),allow_pickle=False)
            if not isinstance(a,np.ndarray) or a.dtype!=np.float32 or a.shape!=shape or not np.all(a==1):
                raise ValueError("FACTORY_F05_STAGE_A_VALID_HOLD")
            return torch.from_numpy(a.copy())
        native_a=SingleReferenceSourceBatchV1(original,front,
            mask(stage_a["source_valid_path"],stage_a["source_valid_file_sha256"],(1,1,*original.shape[-2:])),
            mask(stage_a["canonical_valid_path"],stage_a["canonical_valid_file_sha256"],(1,1,*front.shape[-2:])),
            stage_a["key"])
    return bind_factory_reference_batches_v1(manifest=manifest,registry=registry,source_asset_sha256=asset,
        reference_program_sha256=base["reference_program_sha256"],stage_a=native_a,stage_b=tuple(b),render_plan=plan)
