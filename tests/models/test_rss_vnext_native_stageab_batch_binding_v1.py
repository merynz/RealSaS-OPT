"""Synthetic court of actual Stage B batch construction, not source admission."""
from hashlib import sha256
import json
import numpy as np
import pytest
import torch
from models.rss_vnext.product_native_stageab_batch_binding_v1 import bind_native_stage_b_v1,B
from models.rss_vnext.realsas_mvadapter_source_training_v2 import MVAdapterSourceStageBBatchV2
from models.rss_vnext.realsas_mvadapter_camera_bridge_v2 import fixed_sdxl_mvadapter_two_plus_six_cameras_v2
from models.rss_vnext.realsas_stageab_source_court_v2 import SCHEMA,AUTHORITY,source_stageab_tensor_digests_v2,product_stageab_extra_tensor_digests_v1

def test_binding_and_product_conditioning_firewall(tmp_path):
    # 1024px fixture exercises production shape; all authority rows synthetic.
    h=1024
    _,cams,controls=fixed_sdxl_mvadapter_two_plus_six_cameras_v2(1,device="cpu",dtype=torch.float32,image_size=h)
    rgba=np.zeros((1,6,4,h,h),np.uint8)
    rgba[:,:,0,400:500,400:500]=180;rgba[:,:,3,400:500,400:500]=255
    normal=np.ones((1,6,3,h,h),np.float32)
    normal[:,:,0:2,400:500,400:500]=.5
    mask=np.ones((1,6,1,h,h),bool);mask[:,:,0,400,400]=False
    rpath=tmp_path/"STAGE_B_RENDER_CANDIDATE.npz"
    np.savez_compressed(rpath,canonical_rgba_u8=rgba[:,[2,5]],six_rgba_u8=rgba,normal_encoded_rgb=normal,
        numeric_candidate_mask=mask,target_cameras=cams.numpy(),trainer_mask=np.zeros_like(mask))
    mp=tmp_path/"MASK.npy";np.save(mp,mask)
    digest=lambda p:sha256(p.read_bytes()).hexdigest()
    common=dict(scope="fixture",source_asset_sha256="a"*64,native_receipt_sha256="b"*64,canonical_frame_sha256="c"*64,
        appearance_input_domain="FLAT_UNLIT",appearance_target_domain="FLAT_UNLIT")
    report=dict(**common,schema="BUSTED.First97StageBUnlitRenderCandidate.v1",angles=[270,315,0,45,90,180],
        canonical_indices=[2,5],normal_encoding="GEOMETRIC_WORLD_YUP_SIGNED_TO_UNIT_WHITE_BACKGROUND",
        manifest_sha256="d"*64,artifact_sha256=digest(rpath),teacher_admission=False,model_batch_bound=False,training_started=False)
    rp=tmp_path/"REPORT.json";rp.write_text(json.dumps(report))
    rgba_t=torch.from_numpy(rgba).float()/255
    alpha=rgba_t[:,:,3:4];rgb=rgba_t[:,:,:3]*alpha+1-alpha
    text=torch.ones(1,2,2048);pool=torch.ones(1,1280)
    prompts=dict(prompt_embeds=text,pooled_text_embeds=pool,empty_prompt_embeds=torch.zeros_like(text),empty_pooled_text_embeds=torch.zeros_like(pool))
    # Exact operation ordering matches the product white-matte ABI.
    rgb=rgba_t[:,:,:3]*alpha+(1-alpha)
    expected=MVAdapterSourceStageBBatchV2(canonical_rgba=rgba_t[:,[2,5]],rgb=rgb,normal_encoded_rgb=torch.from_numpy(normal),
        alpha=alpha,valid=torch.from_numpy(mask).float(),target_cameras=cams,plucker_controls=controls,
        **prompts,time_ids=torch.tensor([[h,h,0,0,h,h]],dtype=torch.float32),source_render_qualification_key="q")
    row=dict(**common,schema=SCHEMA,admission_status=AUTHORITY,stage=B,dataset_manifest_sha256="e"*64,
        source_render_qualification_key="q",generated_model_prediction_as_teacher=False,source_3d_renders_independently_audited=True,
        original_two_rgba_sha256="f"*64,native_source_receipt_sha256="b"*64,
        canonical_pose_independently_verified=True,canonical_frame_independently_verified=True,source_rights_independently_verified=True,
        appearance_family_independently_verified=True,appearance_family_receipt_sha256=digest(rp),native_manifest_sha256="d"*64,
        native_render_artifact_sha256=digest(rpath),qualified_pixel_mask_sha256=digest(mp),
        **source_stageab_tensor_digests_v2(B,expected),**product_stageab_extra_tensor_digests_v1(B,expected))
    args=dict(directory=tmp_path,reviewed_mask_path=mp,qualification_key="q",dataset_manifest_sha256="e"*64,trusted_source_registry={"q":row},**prompts)
    actual=bind_native_stage_b_v1(**args)
    assert torch.equal(actual.valid,expected.valid)
    assert torch.equal(actual.rgb,expected.rgb)
    with pytest.raises(ValueError,match="REGISTRY_REQUIRED"):
        bind_native_stage_b_v1(**(args|{"trusted_source_registry":{}}))
    with pytest.raises(ValueError,match="PRODUCT_CONDITIONING_DRIFT"):
        bind_native_stage_b_v1(**(args|{"trusted_source_registry":{"q":row|{"time_ids_sha256":"0"*64}}}))
    with pytest.raises(ValueError,match="APPEARANCE_FAMILY_HOLD"):
        bind_native_stage_b_v1(**(args|{"trusted_source_registry":{"q":row|{"appearance_target_domain":"BEAUTY"}}}))
