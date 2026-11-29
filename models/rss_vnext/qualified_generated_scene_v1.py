"""Exact source-bound six-view construction shared by training profiles."""
from __future__ import annotations
import torch
from torch import Tensor


def encode_qualified_generated_scene_v1(*,model,batch,manifest_sha256,registry,tensor_digest):
    product_fields = (
        batch.product_generated_rgba, batch.product_generated_normals,
        batch.product_generated_cameras, batch.product_source_binding_sha256,
        batch.product_canonical_checkpoint_sha256,
        batch.product_multiview_checkpoint_sha256,
        batch.product_generation_checkpoint_sha256,
        batch.product_conditioning_admission_key,
    )
    if (
        any(x is None or x == "" for x in product_fields[3:])
        or any(x is None for x in product_fields[:3])
    ):
        raise ValueError("RSS_VNEXT_TRAIN_PRODUCT_GENERATED_SCENE_REQUIRED")
    generated, normals, cameras = product_fields[:3]
    if (
        not isinstance(generated, Tensor)
        or not isinstance(normals, Tensor)
        or not isinstance(cameras, Tensor)
        or batch.rgba.ndim != 5 or batch.rgba.shape[:3] != (1, 2, 4)
        or generated.ndim != 5 or generated.shape[:3] != (1, 6, 4)
        or normals.shape != (1, 6, 3, *generated.shape[-2:])
        or cameras.shape != (1, 6, 13)
        or any(t.device != batch.rgba.device for t in (generated, normals, cameras))
    ):
        raise ValueError("RSS_VNEXT_TRAIN_PRODUCT_GENERATED_SCENE_SHAPE")
    from .realsas_virtual_camera_policy_v1 import (
        target_canonical_and_six_cameras_v1,
    )
    # The generation stage uses precisely these six virtual cameras.
    # Model inputs must never receive measured source-camera labels.
    _, fixed = target_canonical_and_six_cameras_v1(
        1, device=str(cameras.device), dtype=cameras.dtype,
    )
    if not torch.allclose(cameras, fixed, atol=1.e-6, rtol=0):
        raise ValueError("RSS_VNEXT_TRAIN_GENERATOR_CAMERA_CONTRACT_DRIFT")
    if batch.product_generation_abi not in (
        "V1_LATENT_ROW","V2_SDXL_MVADAPTER",
    ):
        raise ValueError("RSS_VNEXT_TRAIN_GENERATOR_ABI_UNKNOWN")
    if (
        batch.product_generation_abi=="V1_LATENT_ROW"
        and batch.product_pose_program_sha256
    ):
        raise ValueError("RSS_VNEXT_TRAIN_GENERATOR_V1_POSE_PIN_UNEXPECTED")
    if (
        batch.product_generation_abi=="V2_SDXL_MVADAPTER"
        and (
            type(batch.product_pose_program_sha256) is not str
            or len(batch.product_pose_program_sha256)!=64
            or any(c not in "0123456789abcdef"
                   for c in batch.product_pose_program_sha256)
        )
    ):
        raise ValueError("RSS_VNEXT_TRAIN_GENERATOR_V2_POSE_PIN_REQUIRED")
    expected = {
        "admission_status": "PINNED_GENERATOR_OUTPUT_NOT_SOURCE_TEACHER",
        "dataset_manifest_sha256": manifest_sha256,
        "source_qualification_key": batch.source_qualification_key,
        "source_observed_rgba_sha256": tensor_digest(batch.rgba),
        "original_camera_is_model_input": False,
        "generated_rgba_sha256": tensor_digest(generated),
        "generated_normals_sha256": tensor_digest(normals),
        "generated_cameras_sha256": tensor_digest(cameras),
        "source_binding_sha256": batch.product_source_binding_sha256,
        "canonical_stage_checkpoint_sha256": batch.product_canonical_checkpoint_sha256,
        "multiview_stage_checkpoint_sha256": batch.product_multiview_checkpoint_sha256,
        "combined_generation_checkpoint_sha256": batch.product_generation_checkpoint_sha256,
        "generated_views_are_observed_source": False,
    }
    if batch.product_generation_abi=="V2_SDXL_MVADAPTER":
        expected.update({
            "generator_abi":
                "RealSaS.RSSvNext.SDXLMVAdapterPairedConstruction.v2",
            "canonical_pose_program_sha256":
                batch.product_pose_program_sha256,
        })
    if any(type(v) is not str or len(v) != 64 or any(
        c not in "0123456789abcdef" for c in v
    ) for v in (
        batch.product_source_binding_sha256,
        batch.product_canonical_checkpoint_sha256,
        batch.product_multiview_checkpoint_sha256,
        batch.product_generation_checkpoint_sha256,
    )):
        raise ValueError("RSS_VNEXT_TRAIN_GENERATOR_CHECKPOINT_SHA_DOMAIN")
    if batch.product_generation_abi=="V2_SDXL_MVADAPTER":
        from .realsas_sdxl_mvadapter_construction_v2 import (
            two_stage_sdxl_mv_binding_v2,
        )
        expected_binding = two_stage_sdxl_mv_binding_v2(
            stage_a_checkpoint_sha256=batch.product_canonical_checkpoint_sha256,
            stage_b_checkpoint_sha256=batch.product_multiview_checkpoint_sha256,
            source_binding_sha256=batch.product_source_binding_sha256,
            pose_program_sha256=batch.product_pose_program_sha256,
        )
    else:
        from .realsas_two_source_construction_v1 import (
            paired_generation_binding_sha256_v1,
        )
        expected_binding = paired_generation_binding_sha256_v1(
            canonical_checkpoint_sha256=batch.product_canonical_checkpoint_sha256,
            multiview_checkpoint_sha256=batch.product_multiview_checkpoint_sha256,
            source_binding_sha256=batch.product_source_binding_sha256,
        )
    if expected_binding != batch.product_generation_checkpoint_sha256:
        raise ValueError("RSS_VNEXT_TRAIN_GENERATOR_BINDING_RECOMPUTE_DRIFT")
    receipt = registry.get(
        batch.product_conditioning_admission_key
    )
    if receipt is None or any(receipt.get(k) != v for k,v in expected.items()):
        raise ValueError("RSS_VNEXT_TRAIN_GENERATED_SCENE_RECEIPT_DRIFT")
    state = model.encode_generated_multiview(
        batch.rgba, None,
        generated_rgba=generated, generated_cameras=cameras,
        generated_normals=normals,
        generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        source_binding_sha256=batch.product_source_binding_sha256,
    )
    if (
        state.camera_features is not None
        or state.scene_conditioning_authority != "GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.source_camera_authority != "UNKNOWN_NO_ORIGINAL_CAMERA_PROJECTION"
    ):
        raise RuntimeError("RSS_VNEXT_TRAIN_GENERATED_SCENE_PRODUCT_AUTHORITY_DRIFT")
    return state
