"""Connect materialized native render pixels to existing A/B trainer batches.

No new trainer, renderer, receipt issuer or source authority. The existing
launcher-owned registry must already independently admit exact image family,
frame, pose, source identity, rights and tensor bytes.
"""
from __future__ import annotations
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
import io
import json
import numpy as np
import torch
from .realsas_sdxl_stage_a_source_training_v2 import SDXLSourceStageABatchV2
from .realsas_mvadapter_source_training_v2 import MVAdapterSourceStageBBatchV2
from .realsas_mvadapter_camera_bridge_v2 import fixed_sdxl_mvadapter_two_plus_six_cameras_v2
from .realsas_stageab_source_court_v2 import (
    qualify_stageab_training_source_v2, qualify_product_stageab_conditioning_v1,
    require_same_appearance_domain_v1, source_tensor_bytes_sha256_v2,
)
A="A_CANONICAL_SDXL"
B="B_PAIRED_RGB_NORMAL_MVADAPTER"

def need(ok,reason):
    if not ok:raise ValueError("RSS_NATIVE_STAGE_AB_"+reason)

def pinned(path,expected,limit):
    p=Path(path)
    need(p.is_file() and not p.is_symlink() and p.stat().st_size<=limit,"ARTIFACT_DOMAIN")
    raw=p.read_bytes()
    need(len(raw)<=limit and sha256(raw).hexdigest()==expected,"ARTIFACT_HASH")
    return raw

def review(registry,key,stage,manifest):
    r=registry.get(key)
    need(isinstance(r,Mapping) and r.get("stage")==stage and r.get("dataset_manifest_sha256")==manifest,"REGISTRY_REQUIRED")
    require_same_appearance_domain_v1(r)
    need(r.get("canonical_pose_independently_verified") is True and r.get("canonical_frame_independently_verified") is True and r.get("source_rights_independently_verified") is True,"SOURCE_QUALIFICATION_REQUIRED")
    return r

def validate(batch,stage,manifest,registry):
    qualify_stageab_training_source_v2(stage=stage,batch=batch,dataset_manifest_sha256=manifest,trusted_source_registry=registry)
    qualify_product_stageab_conditioning_v1(stage=stage,batch=batch,receipt=registry[batch.source_render_qualification_key])
    return batch

def time_ids(h,w,device):
    return torch.tensor([[h,w,0,0,h,w]],device=device,dtype=torch.float32)

@torch.no_grad()
def bind_native_stage_b_v1(*,directory,reviewed_mask_path,qualification_key,
        dataset_manifest_sha256,trusted_source_registry,prompt_embeds,pooled_text_embeds,
        empty_prompt_embeds,empty_pooled_text_embeds,device="cpu"):
    r=review(trusted_source_registry,qualification_key,B,dataset_manifest_sha256)
    root=Path(directory)
    report=json.loads(pinned(root/"REPORT.json",r.get("appearance_family_receipt_sha256"),2*1024*1024))
    need(report.get("schema")=="BUSTED.First97StageBUnlitRenderCandidate.v1"
        and report.get("angles")==[270,315,0,45,90,180] and report.get("canonical_indices")==[2,5]
        and report.get("normal_encoding")=="GEOMETRIC_WORLD_YUP_SIGNED_TO_UNIT_WHITE_BACKGROUND"
        and all(report.get(k) is False for k in ("teacher_admission","model_batch_bound","training_started"))
        and all(report.get(k)==r.get(k) for k in ("scope","source_asset_sha256","native_receipt_sha256","canonical_frame_sha256","appearance_input_domain","appearance_target_domain"))
        and report.get("manifest_sha256")==r.get("native_manifest_sha256")
        and report.get("artifact_sha256")==r.get("native_render_artifact_sha256"),"REPORT_IDENTITY")
    raw=pinned(root/"STAGE_B_RENDER_CANDIDATE.npz",r["native_render_artifact_sha256"],128*1024*1024)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        arrays={k:z[k] for k in ("canonical_rgba_u8","six_rgba_u8","normal_encoded_rgb","numeric_candidate_mask","target_cameras","trainer_mask")}
    shapes={"canonical_rgba_u8":((1,2,4,1024,1024),np.uint8),"six_rgba_u8":((1,6,4,1024,1024),np.uint8),"normal_encoded_rgb":((1,6,3,1024,1024),np.float32),"numeric_candidate_mask":((1,6,1,1024,1024),np.bool_),"target_cameras":((1,6,13),np.float32),"trainer_mask":((1,6,1,1024,1024),np.bool_)}
    need(all(arrays[k].shape==s and arrays[k].dtype==d for k,(s,d) in shapes.items()),"ARRAY_DOMAIN")
    need(np.array_equal(arrays["canonical_rgba_u8"],arrays["six_rgba_u8"][:,[2,5]]) and not arrays["trainer_mask"].any(),"CANDIDATE_AUTHORITY")
    mask=np.load(io.BytesIO(pinned(reviewed_mask_path,r.get("qualified_pixel_mask_sha256"),6*1024*1024+4096)),allow_pickle=False)
    need(isinstance(mask,np.ndarray) and mask.dtype==np.bool_ and mask.shape==shapes["numeric_candidate_mask"][0] and mask.any() and not (mask&~arrays["numeric_candidate_mask"]).any(),"REVIEW_MASK")
    _,six,controls=fixed_sdxl_mvadapter_two_plus_six_cameras_v2(1,device=str(device),dtype=torch.float32,image_size=1024)
    need(np.allclose(arrays["target_cameras"],six.cpu().numpy(),atol=1e-6,rtol=0),"CAMERA_DRIFT")
    # Use the SAME fixed bank that product inference uses; source transport
    # was checked in the materializer and again above.
    canonical=torch.from_numpy(arrays["canonical_rgba_u8"]).to(device=device,dtype=torch.float32)/255.
    rgba=torch.from_numpy(arrays["six_rgba_u8"]).to(device=device,dtype=torch.float32)/255.
    alpha=rgba[:,:,3:4]
    rgb=rgba[:,:,:3]*alpha+(1.-alpha)
    batch=MVAdapterSourceStageBBatchV2(canonical_rgba=canonical,rgb=rgb,
        normal_encoded_rgb=torch.from_numpy(arrays["normal_encoded_rgb"]).to(device),alpha=alpha,
        valid=torch.from_numpy(mask).to(device=device,dtype=torch.float32),plucker_controls=controls,
        target_cameras=six,prompt_embeds=prompt_embeds,pooled_text_embeds=pooled_text_embeds,
        empty_prompt_embeds=empty_prompt_embeds,empty_pooled_text_embeds=empty_pooled_text_embeds,
        time_ids=time_ids(1024,1024,device),source_render_qualification_key=qualification_key)
    batch.validate()
    return validate(batch,B,dataset_manifest_sha256,trusted_source_registry)

@torch.no_grad()
def bind_native_stage_a_v1(*,original_rgba,target_canonical_rgba,target_valid,
        canonical_pose_queries,vision_encoder,conditioner,prompt_embeds,pooled_text_embeds,
        qualification_key,dataset_manifest_sha256,trusted_source_registry):
    r=review(trusted_source_registry,qualification_key,A,dataset_manifest_sha256)
    need(r.get("original_pose_pair_independently_verified") is True and
        r.get("original_two_rgba_sha256")==source_tensor_bytes_sha256_v2(original_rgba),"ORIGINAL_POSE_PAIR")
    from .unified_character_model import RSSvNextFrozenDINOv2
    need(type(vision_encoder) is RSSvNextFrozenDINOv2 and not vision_encoder.training and
         all(not p.requires_grad for p in vision_encoder.parameters()),"FROZEN_DINO_REQUIRED")
    # The upstream trusted receipt owns the DINO snapshot digest. The final
    # exact token digests below additionally bind this actual encoder output.
    tokens,_=vision_encoder(original_rgba)
    tokens=tokens.to(dtype=next(conditioner.parameters()).dtype)
    h,w=target_canonical_rgba.shape[-2:]
    canonical,_,_=fixed_sdxl_mvadapter_two_plus_six_cameras_v2(1,device=str(original_rgba.device),dtype=torch.float32,image_size=h)
    need(w==h,"IMAGE_SIZE")
    batch=SDXLSourceStageABatchV2(source_tokens=tokens,
        source_token_valid=torch.ones(tokens.shape[:3],dtype=torch.bool,device=tokens.device),
        target_canonical_rgba=target_canonical_rgba,target_valid=target_valid,
        target_cameras=canonical,canonical_pose_queries=canonical_pose_queries,
        prompt_embeds=prompt_embeds,pooled_text_embeds=pooled_text_embeds,
        time_ids=time_ids(h,w,original_rgba.device),source_render_qualification_key=qualification_key)
    batch.validate(conditioner)
    return validate(batch,A,dataset_manifest_sha256,trusted_source_registry)


def read_materialized_stage_a_v1(*,directory,reviewed_mask_path,qualification_key,
        dataset_manifest_sha256,trusted_source_registry,device="cpu"):
    """Read the exact native clip -> canonical candidate after independent review.

    Review must cover original pose pair, canonical frame, rights and the
    qualified target mask. No all-true default, no self-admission.
    """
    r=review(trusted_source_registry,qualification_key,A,dataset_manifest_sha256)
    need(r.get("original_pose_pair_independently_verified") is True,"ORIGINAL_POSE_PAIR")
    root=Path(directory)
    report=json.loads(pinned(root/"REPORT.json",r.get("appearance_family_receipt_sha256"),2*1024*1024))
    need(report.get("schema")=="BUSTED.First97StageAPosedRenderCandidate.v1"
        and report.get("appearance_input_domain")=="FLAT_UNLIT"
        and report.get("appearance_target_domain")=="FLAT_UNLIT"
        and all(report.get(k) is False for k in ("teacher_admission","model_batch_bound","training_started","original_camera_conditioned","original_pose_conditioned"))
        and all(report.get(k)==r.get(k) for k in ("scope","source_asset_sha256","native_receipt_sha256","canonical_frame_sha256","appearance_input_domain","appearance_target_domain","stage_b_report_sha256","clip_sha256","clip_times_sha256","clip","chunk","row"))
        and report.get("manifest_sha256")==r.get("native_manifest_sha256")
        and report.get("artifact_sha256")==r.get("native_render_artifact_sha256")
        and report.get("max_pose_displacement",0)>1e-4,"POSE_REPORT_IDENTITY")
    raw=pinned(root/"STAGE_A_POSED_CANDIDATE.npz",r["native_render_artifact_sha256"],32*1024*1024)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        arrays={k:z[k] for k in ("original_rgba_u8","target_canonical_rgba_u8","target_numeric_candidate_mask","trainer_mask")}
    rgba_shape=(1,2,4,1024,1024);mask_shape=(1,2,1,1024,1024)
    need(all(arrays[k].shape==rgba_shape and arrays[k].dtype==np.uint8 for k in ("original_rgba_u8","target_canonical_rgba_u8"))
        and all(arrays[k].shape==mask_shape and arrays[k].dtype==np.bool_ for k in ("target_numeric_candidate_mask","trainer_mask"))
        and not arrays["trainer_mask"].any()
        and not np.array_equal(arrays["original_rgba_u8"],arrays["target_canonical_rgba_u8"]),"POSE_ARRAY_DOMAIN")
    mask=np.load(io.BytesIO(pinned(reviewed_mask_path,r.get("qualified_pixel_mask_sha256"),2*1024*1024+4096)),allow_pickle=False)
    need(isinstance(mask,np.ndarray) and mask.dtype==np.bool_ and mask.shape==mask_shape and mask.any()
        and not (mask&~arrays["target_numeric_candidate_mask"]).any(),"POSE_REVIEW_MASK")
    src=torch.from_numpy(arrays["original_rgba_u8"]).to(device=device,dtype=torch.float32)/255.
    target=torch.from_numpy(arrays["target_canonical_rgba_u8"]).to(device=device,dtype=torch.float32)/255.
    valid=torch.from_numpy(mask).to(device=device,dtype=torch.float32)
    need(r.get("original_two_rgba_sha256")==source_tensor_bytes_sha256_v2(src),"ORIGINAL_RGBA_DRIFT")
    need(r.get("target_canonical_rgba_sha256")==source_tensor_bytes_sha256_v2(target)
        and r.get("target_valid_sha256")==source_tensor_bytes_sha256_v2(valid),"CANONICAL_TARGET_DRIFT")
    return src,target,valid


def bind_materialized_stage_a_v1(*,directory,reviewed_mask_path,qualification_key,
        dataset_manifest_sha256,trusted_source_registry,vision_encoder,conditioner,
        canonical_pose_queries,prompt_embeds,pooled_text_embeds,device="cpu"):
    src,target,valid=read_materialized_stage_a_v1(directory=directory,reviewed_mask_path=reviewed_mask_path,
        qualification_key=qualification_key,dataset_manifest_sha256=dataset_manifest_sha256,
        trusted_source_registry=trusted_source_registry,device=device)
    return bind_native_stage_a_v1(original_rgba=src,target_canonical_rgba=target,target_valid=valid,
        canonical_pose_queries=canonical_pose_queries,vision_encoder=vision_encoder,conditioner=conditioner,
        prompt_embeds=prompt_embeds,pooled_text_embeds=pooled_text_embeds,qualification_key=qualification_key,
        dataset_manifest_sha256=dataset_manifest_sha256,trusted_source_registry=trusted_source_registry)
