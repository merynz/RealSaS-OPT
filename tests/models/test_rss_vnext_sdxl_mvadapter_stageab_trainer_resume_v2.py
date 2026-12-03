from __future__ import annotations

"""CPU smoke regression of real train/optimizer/checkpoint/sampler ABIs.

The 64px fixtures are NOT a product-quality or 300-source training claim.
"""

import torch
import pytest
from torch import nn
from types import SimpleNamespace

from tests.models.test_rss_vnext_sdxl_mvadapter_stageab_training_v2 import (
    VAE,Scheduler,FakeSDXLUnet,FakeMVUnet,FakeControl,
)
from models.rss_vnext.paired_sdxl_lora_prior_v1 import (
    RSSvNextTwoImageConditionerV1,
)
from models.rss_vnext.realsas_sdxl_stage_a_source_training_v2 import (
    SDXLCanonicalAlphaHeadV2,SDXLSourceStageABatchV2,
)
from models.rss_vnext.realsas_mvadapter_source_training_v2 import (
    MVAdapterSourceStageBBatchV2,
)
from models.rss_vnext.realsas_mvadapter_dual_reference_v2 import (
    MVAdapterRGBNormalTaskHeadsV2,
)
from models.rss_vnext.realsas_mvadapter_camera_bridge_v2 import (
    fixed_sdxl_mvadapter_two_plus_six_cameras_v2,
)
from models.rss_vnext.realsas_sdxl_mvadapter_stageab_trainer_v2 import (
    SourceSDXLStageABOptimizerV2,
)
from models.rss_vnext.realsas_sdxl_stage_a_sampler_v2 import (
    load_exact_stage_a_task_weights_v2,
    sample_trained_stage_a_canonical_v2,
)
from models.rss_vnext.realsas_mvadapter_stage_b_sampler_v2 import (
    load_exact_stage_b_task_checkpoint_v2,
    sample_stage_b_paired_rgb_normal_v2,
)


def _source_context():
    return torch.zeros(1,2,2048),torch.zeros(1,1280),torch.zeros(1,6)


def _source_registry(stage,batch):
    from models.rss_vnext.realsas_stageab_source_court_v2 import (
        SCHEMA,AUTHORITY,source_stageab_tensor_digests_v2,
    )
    key=batch.source_render_qualification_key
    return {key:{
        "schema":SCHEMA,
        "admission_status":AUTHORITY,
        "stage":stage,
        "dataset_manifest_sha256":"a"*64,
        "source_render_qualification_key":key,
        "generated_model_prediction_as_teacher":False,
        "source_3d_renders_independently_audited":True,
        "source_asset_sha256":"a"*64,
        "original_two_rgba_sha256":"b"*64,
        "native_source_receipt_sha256":"c"*64,
        **({"frozen_source_encoder_sha256":"e"*64}
           if stage=="A_CANONICAL_SDXL" else {}),
        **source_stageab_tensor_digests_v2(stage,batch),
    }}


def _stage_a():
    conditioner=RSSvNextTwoImageConditionerV1(
        source_dim=8,pose_dim=4,hidden_dim=16,output_dim=2048,
        queries=2,heads=4,
    )
    unet=FakeSDXLUnet()
    unet._rss_vnext_pretrained_sdxl_unet_sha256="b"*64
    return unet,conditioner,SDXLCanonicalAlphaHeadV2()


def _batch_a():
    canon,six,control=fixed_sdxl_mvadapter_two_plus_six_cameras_v2(
        1,device="cpu",dtype=torch.float32,image_size=64,
    )
    prompt,pooled,timeids=_source_context()
    return SDXLSourceStageABatchV2(
        source_tokens=torch.randn(1,2,4,8),
        source_token_valid=torch.ones(1,2,4,dtype=torch.bool),
        target_canonical_rgba=torch.rand(1,2,4,64,64),
        target_valid=torch.ones(1,2,1,64,64),
        target_cameras=canon,
        canonical_pose_queries=torch.zeros(1,2,4),
        prompt_embeds=prompt,pooled_text_embeds=pooled,time_ids=timeids,
        source_render_qualification_key="synthetic-regression",
    )


def _official_test_scheduler():
    # Synthetic regression only; production constructs the exact pinned
    # upstream DDPM interpolated ShiftSNR schedule (scale 8).
    from models.rss_vnext.realsas_mvadapter_shift_snr_training_v2 import (
        schedule_alphas_sha256_v1,
    )
    result=Scheduler()
    result._rss_vnext_training_shift_mode="interpolated"
    result._rss_vnext_training_shift_scale=8.0
    result._rss_vnext_shift_snr_schedule_sha256=(
        schedule_alphas_sha256_v1(result)
    )
    return result


def _stage_b():
    vae=VAE()
    vae._rss_vnext_vae_ancestor_sha256="d"*64
    # Synthetic regression witness only; production identity is minted
    # exclusively after SHA-verified upstream adapter tensor replay.
    unet=FakeMVUnet()
    unet._rss_vnext_pretrained_sdxl_unet_sha256="b"*64
    pipe=SimpleNamespace(
        unet=unet,cond_encoder=FakeControl(),
        vae=vae,scheduler=_official_test_scheduler(),
        _rss_vnext_pretrained_sdxl_unet_sha256="b"*64,
        _rss_vnext_pretrained_mv_adapter_sha256="c"*64,
    )
    return pipe,MVAdapterRGBNormalTaskHeadsV2()


def _batch_b():
    canon,six,control=fixed_sdxl_mvadapter_two_plus_six_cameras_v2(
        1,device="cpu",dtype=torch.float32,image_size=64,
    )
    prompt,pooled,timeids=_source_context()
    return MVAdapterSourceStageBBatchV2(
        canonical_rgba=torch.rand(1,2,4,64,64),
        rgb=torch.rand(1,6,3,64,64),
        normal_encoded_rgb=torch.rand(1,6,3,64,64),
        alpha=torch.rand(1,6,1,64,64),
        valid=torch.ones(1,6,1,64,64),
        target_cameras=six,plucker_controls=control,
        prompt_embeds=prompt,pooled_text_embeds=pooled,
        empty_prompt_embeds=torch.zeros_like(prompt),
        empty_pooled_text_embeds=torch.zeros_like(pooled),
        time_ids=timeids,
        source_render_qualification_key="synthetic-regression",
    )


def test_paired_stage_a_source_court_retired():
    from models.rss_vnext.realsas_stageab_source_court_v2 import source_stageab_tensor_digests_v2
    with pytest.raises(ValueError,match="TRUTH_STAGE_INVALID"):
        source_stageab_tensor_digests_v2("A_CANONICAL_SDXL",_batch_a())


def test_stage_b_task_fit_exact_native_weights_and_six_rgb_normals(tmp_path,monkeypatch):
    torch.manual_seed(31)
    pipeline,heads=_stage_b()
    batch=_batch_b()
    optimizer=SourceSDXLStageABOptimizerV2(
        stage="B_PAIRED_RGB_NORMAL_MVADAPTER",
        unet=pipeline.unet,vae=pipeline.vae,
        noise_scheduler=_official_test_scheduler(),
        source_manifest_sha256="a"*64,
        pretrained_source_sha256="b"*64,
        source_vae_sha256="d"*64,
        pretrained_mv_adapter_sha256="c"*64,
        trusted_source_registry=_source_registry("B_PAIRED_RGB_NORMAL_MVADAPTER",batch),
        mv_pipeline=pipeline,task_b_heads=heads,
        warmup_steps=2,
    )
    result=optimizer.train_step(batch)
    assert result.step==1
    assert result.normal_epsilon_loss is not None
    assert set(result.gradient_norms)=={
        "mv_adapter_row","mv_adapter_reference",
        "native_camera_encoder","rgb_normal_task_heads",
    }
    resume=tmp_path/"b-resume.pt"
    optimizer.save_resume_checkpoint(resume)
    receipt=optimizer.export_trained_task_weights(tmp_path/"trained-b.pt")
    other,other_heads=_stage_b()
    load_exact_stage_b_task_checkpoint_v2(
        pipe=other,task_heads=other_heads,receipt=receipt,
    )
    from models.rss_vnext import (
        realsas_mvadapter_stage_b_sampler_v2 as sampler_module,
    )
    actual_denoise=sampler_module.native_mv_adapter_rgb_normal_denoise_v2
    condition_receipts=[]
    def spy_native_denoiser(**kwargs):
        condition_receipts.append({
            "empty_reference":all(
                not bool(v.abs().any())
                for v in kwargs["cache"].features.values()
            ),
            "view_count":kwargs["cache"].num_views,
            "modality_count":kwargs["cache"].modalities,
        })
        return actual_denoise(**kwargs)
    monkeypatch.setattr(
        sampler_module,"native_mv_adapter_rgb_normal_denoise_v2",
        spy_native_denoiser,
    )
    sampled=sample_stage_b_paired_rgb_normal_v2(
        pipe=other,task_heads=other_heads,receipt=receipt,
        canonical_rgba=batch.canonical_rgba,
        plucker_controls=batch.plucker_controls,
        prompt_embeds=batch.prompt_embeds,
        pooled_text_embeds=batch.pooled_text_embeds,
        time_ids=batch.time_ids,
        empty_prompt_embeds=batch.empty_prompt_embeds,
        empty_pooled_text_embeds=batch.empty_pooled_text_embeds,
        steps=2,seed=7,
    )
    assert len(condition_receipts)==4 # 2 denoise steps * unconditional+conditional
    assert [r["empty_reference"] for r in condition_receipts]==[
        True,False,True,False,
    ]
    assert all(
        r["view_count"]==6 and r["modality_count"]==2
        for r in condition_receipts
    )
    assert sampled.rgba.shape==(1,6,4,64,64)
    assert sampled.normals.shape==(1,6,3,64,64)
    assert sampled.canonical_reference_count==2
    assert not sampled.observation_authority
    assert not sampled.source_teacher_authority
    with pytest.raises(RuntimeError,match="EXACT_TASK_WEIGHTS_NOT_LOADED"):
        sample_stage_b_paired_rgb_normal_v2(
            pipe=pipeline,task_heads=heads,receipt=receipt,
            canonical_rgba=batch.canonical_rgba,
            plucker_controls=batch.plucker_controls,
            prompt_embeds=batch.prompt_embeds,
            pooled_text_embeds=batch.pooled_text_embeds,
            time_ids=batch.time_ids,
        empty_prompt_embeds=batch.empty_prompt_embeds,
        empty_pooled_text_embeds=batch.empty_pooled_text_embeds,
        steps=2,seed=7,
        )
    other2,heads2=_stage_b()
    restored=SourceSDXLStageABOptimizerV2(
        stage="B_PAIRED_RGB_NORMAL_MVADAPTER",
        unet=other2.unet,vae=other2.vae,
        noise_scheduler=_official_test_scheduler(),
        source_manifest_sha256="a"*64,
        pretrained_source_sha256="b"*64,
        source_vae_sha256="d"*64,
        pretrained_mv_adapter_sha256="c"*64,
        trusted_source_registry=_source_registry("B_PAIRED_RGB_NORMAL_MVADAPTER",batch),
        mv_pipeline=other2,task_b_heads=heads2,warmup_steps=2,
    )
    restored.load_resume_checkpoint(resume)
    assert restored.step==1

def test_native_reference_unet_uses_same_dropped_text_as_guided_target(monkeypatch):
    from dataclasses import replace
    from models.rss_vnext import (
        realsas_mvadapter_source_training_v2 as training,
    )
    from models.rss_vnext.realsas_mvadapter_guidance_policy_v1 import (
        MVAdapterSubjectDropoutV1,
    )
    pipe,heads=_stage_b()
    source=_batch_b()
    source=replace(
        source,
        prompt_embeds=torch.ones_like(source.prompt_embeds)*3,
        pooled_text_embeds=torch.ones_like(source.pooled_text_embeds)*4,
    )
    actual_capture=training.capture_native_two_reference_cache_v2
    seen=[]
    def capture(**kwargs):
        seen.append((
            kwargs["prompt_embeds"].detach().clone(),
            kwargs["pooled_text_embeds"].detach().clone(),
        ))
        return actual_capture(**kwargs)
    monkeypatch.setattr(
        training,"capture_native_two_reference_cache_v2",capture,
    )
    monkeypatch.setattr(
        training,"draw_official_mvadapter_dropout_v1",
        lambda *args,**kwargs: MVAdapterSubjectDropoutV1(
            prompt=torch.tensor([True]),
            reference=torch.tensor([False]),
            joint=torch.tensor([False]),
        ),
    )
    result=training.mv_adapter_stage_b_loss_v2(
        pipe=pipe,task_heads=heads,source=source,
        noise_scheduler=_official_test_scheduler(),
    )
    assert torch.isfinite(result.total_loss)
    assert len(seen)==1
    assert torch.equal(seen[0][0],source.empty_prompt_embeds)
    assert torch.equal(seen[0][1],source.empty_pooled_text_embeds)
    assert result.prompt_dropped_subjects==1
    assert result.reference_dropped_subjects==0

