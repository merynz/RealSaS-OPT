from __future__ import annotations

"""Native V2 Shape worker routing with source-only two-image reference.

CPU mock samplers ONLY: this proves executable producer/consumer dispatch
and exact shared-H output CAS, NOT actual pretrained SDXL/MV quality.
"""
from types import SimpleNamespace
import json

import numpy as np
import pytest
import torch

from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import (
    execute_rss_vnext_shape_capability_v4,
)
from tests.compiler.test_rss_vnext_raw_product_input_shape_v4 import (
    MemoryCAS,_source,_shape_req,
)
from tests.models.test_rss_vnext_uncalibrated_neural_scene_v1 import _bundle
from models.rss_vnext.realsas_product_neural_bundle_v2 import (
    RSSvNextPinnedNativeSDXLMVBundleV2,CONSTRUCTION_ABI,
)
from models.rss_vnext.realsas_virtual_camera_policy_v1 import (
    target_canonical_and_six_cameras_v1,
)
from models.rss_vnext.realsas_two_source_construction_v1 import (
    run_two_source_neural_construction_v1,
)


class _FrozenTextForTests:
    def encode_prompt(self, **kwargs):
        assert kwargs["prompt"] == kwargs["prompt_2"] == ""
        assert kwargs["do_classifier_free_guidance"] is True
        text=torch.zeros(1,4,2048)
        pooled=torch.zeros(1,1280)
        return text,text.clone(),pooled,pooled.clone()


def test_real_shape_executor_dispatches_v2_and_emits_same_six_view_h_carrier(
    monkeypatch,tmp_path,
):
    torch.manual_seed(829)
    torch.set_num_threads(1)
    v1=_bundle(tmp_path)
    model=v1.model
    native_bundle=RSSvNextPinnedNativeSDXLMVBundleV2(
        model=model,checkpoint_sha256="b"*64,
        image_size=v1.image_size,denoise_steps=v1.denoise_steps,
        stage_a_unet=None,stage_a_vae=None,stage_a_scheduler=None,
        stage_a_conditioner=SimpleNamespace(pose_dim=32),
        stage_a_alpha_head=None,
        stage_a_receipt=SimpleNamespace(checkpoint_sha256="a"*64),
        stage_b_pipeline=_FrozenTextForTests(),
        stage_b_task_heads=None,
        stage_b_receipt=SimpleNamespace(checkpoint_sha256="c"*64),
        canonical_pose_queries=torch.zeros(1,2,32),
        pose_program_sha256="d"*64,
    )
    model._pinned_neural_bundle=native_bundle
    cas=MemoryCAS()
    original_ref,_=_source(cas)
    requested=_shape_req(original_ref)
    requested["goal_parameters"]["required_generation_backend"]=CONSTRUCTION_ABI
    recorded=[]

    def two_source_native_v2_dispatch(**kwargs):
        # Test ONLY replaces the enormous pretrained SDXL/MV inference.
        # The Shape worker, raw source CAS, actual same-H generator, scene
        # publication and independent parent receipts are all REAL.
        recorded.append({
            "source_binding":kwargs["source_binding_sha256"],
            "pose_program":kwargs["pose_program_sha256"],
            "auxiliary":kwargs["requested_auxiliary_labels"],
            "tokens":kwargs["max_topology_tokens"],
        })
        image=kwargs["observed_rgba"]
        a,s=target_canonical_and_six_cameras_v1(
            1,device=str(image.device),dtype=image.dtype,
        )
        generated=run_two_source_neural_construction_v1(
            model=model,observed_rgba=image,
            original_camera_features=None,
            source_binding_sha256=kwargs["source_binding_sha256"],
            canonical_cameras=a,six_view_cameras=s,
            canonical_sampler=v1.canonical,
            multiview_sampler=v1.multiview,
            image_size=v1.image_size,denoise_steps=v1.denoise_steps,
            canonical_seed=kwargs["stage_a_seed"],
            multiview_seed=kwargs["stage_b_seed"],
            generate_controls=True,
            max_topology_tokens=kwargs["max_topology_tokens"],
            requested_auxiliary_labels=kwargs["requested_auxiliary_labels"],
        )
        return SimpleNamespace(
            proposal=generated.proposal,
            canonical_rgba=generated.canonical_rgba,
            generated_rgba=generated.generated_rgba,
            generated_normals=generated.generated_normals,
            generated_cameras=generated.generated_cameras,
            stage_a_task_checkpoint_sha256="a"*64,
            stage_b_task_checkpoint_sha256="c"*64,
            generation_checkpoint_sha256="e"*64,
            generated_is_source_truth=False,
            inferred_source_camera=False,
            product_pass=False,
        )

    import models.rss_vnext.realsas_sdxl_mvadapter_construction_v2 as v2
    import compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 as worker
    import models.rss_vnext.inference_checkpoint_v1 as loader
    monkeypatch.setattr(v2,"construct_two_source_sdxl_mv_puppet_v2",
                        two_source_native_v2_dispatch)
    release=[{
        "family":"RSSVNEXT",
        "architecture_id":"RSS.vNext.UnifiedCharacterCompiler.v1",
        "behavior_identity_sha256":"f"*64,
        "checkpoint":{
            "artifact_type":"RealSaS.RSSvNextUnifiedInferenceCheckpoint",
            "schema_version":"v2",
            "path":str(tmp_path/"native-release.pt"),
            "content_sha256":"b"*64,
        },
    }]
    (tmp_path/"native-release.pt").write_bytes(b"TEST_ONLY_MOCKED_LOADER")
    monkeypatch.setattr(worker,"materialize_model_releases",
                        lambda **kwargs:release)
    monkeypatch.setattr(loader,"load_inference_checkpoint_v1",
                        lambda *args,**kwargs:model)
    result=execute_rss_vnext_shape_capability_v4(
        requested,read_object=cas.read_object,
        put_bytes=cas.put_bytes,test_vision_encoder_factory=lambda:object(),
    )
    assert result["status"]=="PASS"
    assert recorded and recorded[0]["tokens"]==6
    assert recorded[0]["auxiliary"] is None
    assert recorded[0]["pose_program"]=="d"*64
    receipt=json.loads(cas.read_object(result["outputs"][2]))
    assert receipt["generation_backend_abi"]==CONSTRUCTION_ABI
    assert receipt["native_stage_ab_checkpoint_pair"] is True
    assert receipt["generated_texture_cameras_are_original"] is False
    assert receipt["generated_views_as_original_source"] is False
    assert receipt["source_ray_evidence_qualified"] is False
    with np.load(
        __import__("io").BytesIO(cas.read_object(result["outputs"][1])),
        allow_pickle=False,
    ) as views:
        assert views["canonical_rgba"].shape[:3]==(1,2,4)
        assert views["generated_rgba"].shape[:3]==(1,6,4)
        assert views["generated_normals"].shape[:3]==(1,6,3)
        assert views["generated_virtual_cameras"].shape==(1,6,13)
