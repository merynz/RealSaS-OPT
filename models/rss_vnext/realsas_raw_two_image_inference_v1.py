from __future__ import annotations

"""Two genuine uncalibrated uploads -> pinned generative H(x) construction.

Original files remain byte-exact in upstream CAS. This is an unqualified
neural scene and AXIS/MIRA candidates, not a calibrated source,
a source-ray replay, or a product artifact. It uses the SAME two-stage sampler and six-view IRIS
construction as calibrated RSS.vNext inference and learned S-LRM training.
"""

from dataclasses import dataclass
from hashlib import sha256

import numpy as np
import torch
from torch import Tensor

from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
    RSSvNextUncalibratedTwoImageSourceV1,
    decode_uncalibrated_two_image_source_v1,
    derive_uncalibrated_pair_conditioning_v1,
)
from .realsas_product_neural_bundle_v1 import RSSvNextPinnedNeuralBundleV1
from .realsas_product_neural_bundle_v2 import RSSvNextPinnedNativeSDXLMVBundleV2
from .realsas_two_source_construction_v1 import (
    RSSvNextTwoSourceConstructionV1,
    run_two_source_neural_construction_v1,
)
from .realsas_virtual_camera_policy_v1 import (
    target_canonical_and_six_cameras_v1,
)
from .product_hybrid_open_seed_v1 import ProductHybridOpenM0PolicyV1
from .semantic_geometry_prior import RSSvNextSemanticLayerSpec

SCHEMA = "RealSaS.RSSvNext.UncalibratedSourceToNeuralScene.v1"


@dataclass(frozen=True)
class RSSvNextUncalibratedNeuralSceneCandidateV1:
    source: RSSvNextUncalibratedTwoImageSourceV1
    source_cas_sha256: str
    source_binding_sha256: str
    derived_conditioning_sha256: str
    neural_bundle_sha256: str
    construction: RSSvNextTwoSourceConstructionV1
    generation_backend_abi: str = "RealSaS.RSSvNext.PairedTwoStageConstruction.v1"
    original_camera_features: None = None
    original_camera_observed: bool = False
    virtual_cameras_are_original: bool = False
    generated_pixels_are_original: bool = False
    source_ray_evidence_qualified: bool = False
    compiler_neural_mesh_admitted: bool = False
    product_revision_minted: bool = False
    schema: str = SCHEMA


def run_uncalibrated_two_image_neural_scene_v1(
    *, raw_cas_bytes: bytes,
    expected_raw_cas_sha256: str,
    neural_bundle: RSSvNextPinnedNeuralBundleV1 | RSSvNextPinnedNativeSDXLMVBundleV2,
    canonical_seed: int | None = None,
    multiview_seed: int | None = None,
    max_topology_tokens: int | None = None,
    flexicubes_extractor=None,
    hybrid_open_policy: ProductHybridOpenM0PolicyV1 | None = None,
    hybrid_signed_layer: RSSvNextSemanticLayerSpec | None = None,
    requested_auxiliary_labels: tuple[str,...] | None = None,
    emit_open_pin_candidate: bool = False,
) -> RSSvNextUncalibratedNeuralSceneCandidateV1:
    """Decode two raw image files and actually run both learned stages.

    No original 13D source camera is accepted or supplied; the only virtual
    cameras in this path correspond to GENERATED canonical and multiview
    images. No original source-ray or source-depth proof may be inferred.
    """
    if (
        type(raw_cas_bytes) is not bytes or type(expected_raw_cas_sha256) is not str
        or sha256(raw_cas_bytes).hexdigest() != expected_raw_cas_sha256
    ):
        raise RuntimeError("RSS_VNEXT_RAW_NEURAL_SOURCE_CAS_PIN_DRIFT")
    if (
        type(neural_bundle) not in (
            RSSvNextPinnedNeuralBundleV1,RSSvNextPinnedNativeSDXLMVBundleV2,
        )
        or neural_bundle.model.training
        or not getattr(neural_bundle.model, "construction_requires_generated_multiview", False)
        or type(neural_bundle.checkpoint_sha256) is not str
        or len(neural_bundle.checkpoint_sha256) != 64
        or any(ch not in "0123456789abcdef" for ch in neural_bundle.checkpoint_sha256)
        or (
            isinstance(neural_bundle,RSSvNextPinnedNeuralBundleV1)
            and (
                neural_bundle.canonical.checkpoint_sha256 is None
                or neural_bundle.multiview.checkpoint_sha256 is None
            )
        )
        or (
            isinstance(neural_bundle,RSSvNextPinnedNativeSDXLMVBundleV2)
            and (
                neural_bundle.stage_a_receipt.checkpoint_sha256 is None
                or neural_bundle.stage_b_receipt.checkpoint_sha256 is None
                or neural_bundle.stage_a_receipt.checkpoint_sha256
                    == neural_bundle.stage_b_receipt.checkpoint_sha256
            )
        )
    ):
        raise RuntimeError("RSS_VNEXT_RAW_NEURAL_BUNDLE_NOT_PINNED_OR_PREPARED")
    source = decode_uncalibrated_two_image_source_v1(raw_cas_bytes)
    derived = derive_uncalibrated_pair_conditioning_v1(
        source, target_square_size=neural_bundle.image_size,
    )
    device = next(neural_bundle.model.parameters()).device
    pixels = torch.from_numpy(
        np.array(derived.rgba_uint8, copy=True),
    ).to(device=device, dtype=torch.float32).div_(255.).unsqueeze(0)
    if pixels.shape != (
        1, 2, 4, neural_bundle.image_size, neural_bundle.image_size,
    ):
        raise RuntimeError("RSS_VNEXT_RAW_NEURAL_TWO_VIEW_PIXEL_DOMAIN")
    canonical_cameras, six_cameras = target_canonical_and_six_cameras_v1(
        batch_size=1, device=str(device), dtype=pixels.dtype,
    )
    def _default_seed(label: str) -> int:
        return int.from_bytes(sha256((
            source.source_binding_sha256 + neural_bundle.checkpoint_sha256 + label
        ).encode("ascii")).digest()[:8], "big") % (2**63)
    if canonical_seed is None:
        canonical_seed = _default_seed("CANONICAL")
    if multiview_seed is None:
        multiview_seed = _default_seed("MULTIVIEW")
    if (
        type(canonical_seed) is not int or not 0 <= canonical_seed < 2**63
        or type(multiview_seed) is not int or not 0 <= multiview_seed < 2**63
    ):
        raise ValueError("RSS_VNEXT_RAW_NEURAL_SEED_DOMAIN")
    if (neural_bundle.model.cfg.tessa_surface_requirement
            == "REQUIRE_SIGNED_IRIS_SURFACE"
            and flexicubes_extractor is None):
        # A production release MUST use the preinstalled, exact SHA-pinned
        # NVIDIA FlexiCubes. No fallback to old independent TESSA triangles.
        import os
        from pathlib import Path
        from models.iris.vnext.flexicubes_v1 import PinnedFlexiCubesV1
        source_root = os.environ.get("REALSAS_FLEXICUBES_ROOT", "").strip()
        deploy = os.environ.get("REALSAS_DEPLOY_ROOT", "").strip()
        if not source_root and deploy:
            source_root = str(
                Path(deploy).expanduser().resolve()
                / "foundations" / "flexicubes" / "source"
            )
        if not source_root:
            raise RuntimeError("RSS_VNEXT_V1_PINNED_FLEXICUBES_REQUIRED")
        flexicubes_extractor = PinnedFlexiCubesV1(
            source_root, device=device,
        )
    if isinstance(neural_bundle,RSSvNextPinnedNativeSDXLMVBundleV2):
        # The production ModelRelease loader has ALREADY verified exact
        # trained A LoRA, native B _ref/_mv + normal/alpha, pinned VAE and
        # upstream pretrained source. No stage-v1 sampler is constructed.
        from .realsas_sdxl_mvadapter_construction_v2 import (
            construct_two_source_sdxl_mv_puppet_v2,
        )
        from .semantic_geometry_prior import RSSvNextSemanticLayerSpec
        text,pooled,time_ids,empty_text,empty_pooled=(
            neural_bundle.prompt_conditioning()
        )
        native = construct_two_source_sdxl_mv_puppet_v2(
            model=neural_bundle.model,
            observed_rgba=pixels,
            source_binding_sha256=source.source_binding_sha256,
            pose_program_sha256=neural_bundle.pose_program_sha256,
            stage_a_unet=neural_bundle.stage_a_unet,
            stage_a_vae=neural_bundle.stage_a_vae,
            stage_a_scheduler=neural_bundle.stage_a_scheduler,
            stage_a_conditioner=neural_bundle.stage_a_conditioner,
            stage_a_alpha_head=neural_bundle.stage_a_alpha_head,
            stage_a_receipt=neural_bundle.stage_a_receipt,
            stage_b_pipeline=neural_bundle.stage_b_pipeline,
            stage_b_task_heads=neural_bundle.stage_b_task_heads,
            stage_b_receipt=neural_bundle.stage_b_receipt,
            canonical_pose_queries=neural_bundle.canonical_pose_queries,
            prompt_embeds=text,pooled_text_embeds=pooled,time_ids=time_ids,
            empty_prompt_embeds=empty_text,
            empty_pooled_text_embeds=empty_pooled,
            image_size=neural_bundle.image_size,
            stage_a_steps=neural_bundle.denoise_steps,
            stage_b_steps=neural_bundle.denoise_steps,
            stage_a_seed=canonical_seed,stage_b_seed=multiview_seed,
            flexicubes_extractor=flexicubes_extractor,
            flexicubes_layer=(
                hybrid_signed_layer if hybrid_open_policy is not None
                else RSSvNextSemanticLayerSpec(
                    "all",neural_bundle.model.cfg.semantic_role_schema().roles,
                ) if flexicubes_extractor is not None else None
            ),
            hybrid_open_policy=hybrid_open_policy,
            max_topology_tokens=max_topology_tokens,
            requested_auxiliary_labels=requested_auxiliary_labels,
            generate_controls=True,
            **({"emit_open_pin_candidate":True} if emit_open_pin_candidate else {}),
        )
        if (
            native.stage_a_task_checkpoint_sha256!=neural_bundle.stage_a_receipt.checkpoint_sha256
            or native.stage_b_task_checkpoint_sha256!=neural_bundle.stage_b_receipt.checkpoint_sha256
            or native.generated_is_source_truth
            or native.inferred_source_camera
            or native.product_pass
        ):
            raise RuntimeError("RSS_VNEXT_NATIVE_V2_GENERATION_AUTHORITY_DRIFT")
        # Internal common image/proposal transport; the true generator ABI
        # remains explicitly tagged V2 and its unique pose-bound SHA remains
        # unchanged. Downstream still sees exactly the same 6-view CAS.
        construction=RSSvNextTwoSourceConstructionV1(
            proposal=native.proposal,
            canonical_rgba=native.canonical_rgba,
            generated_rgba=native.generated_rgba,
            generated_normals=native.generated_normals,
            generated_cameras=native.generated_cameras,
            canonical_checkpoint_sha256=native.stage_a_task_checkpoint_sha256,
            multiview_checkpoint_sha256=native.stage_b_task_checkpoint_sha256,
            construction_checkpoint_binding_sha256=native.generation_checkpoint_sha256,
        )
        construction_abi="RealSaS.RSSvNext.SDXLMVAdapterPairedConstruction.v2"
    else:
        construction = run_two_source_neural_construction_v1(
            model=neural_bundle.model,
            observed_rgba=pixels,
            original_camera_features=None,
            source_binding_sha256=source.source_binding_sha256,
            canonical_cameras=canonical_cameras,
            six_view_cameras=six_cameras,
            canonical_sampler=neural_bundle.canonical,
            multiview_sampler=neural_bundle.multiview,
            image_size=neural_bundle.image_size,
            denoise_steps=neural_bundle.denoise_steps,
            canonical_seed=canonical_seed,
            multiview_seed=multiview_seed,
            max_topology_tokens=max_topology_tokens,
            generate_controls=True,
            **({"emit_open_pin_candidate":True} if emit_open_pin_candidate else {}),
            flexicubes_extractor=flexicubes_extractor,
            hybrid_open_policy=hybrid_open_policy,
            hybrid_signed_layer=hybrid_signed_layer,
            requested_auxiliary_labels=requested_auxiliary_labels,
        )
        construction_abi="RealSaS.RSSvNext.PairedTwoStageConstruction.v1"
    state = construction.proposal["state"]
    mesh = construction.proposal.get("mesh_candidate")
    if (
        state.camera_features is not None
        or state.source_camera_authority
        != "UNKNOWN_NO_ORIGINAL_CAMERA_PROJECTION"
        or state.source_view_authority != (
            "SOURCE_OBSERVED_UNCALIBRATED_0",
            "SOURCE_OBSERVED_UNCALIBRATED_1",
        )
        or construction.original_camera_calibrated
        or (mesh is not None and mesh.source_ray_evidence is not None)
        or (mesh is None and construction.proposal.get("control_event_proposal"))
        or (mesh is not None and construction.proposal.get("control_status") != (
            "UNQUALIFIED_AXISMIRA_CONTROL_CANDIDATE"
        ))
        or construction.product_revision_minted
    ):
        raise RuntimeError("RSS_VNEXT_RAW_NEURAL_FALSE_SOURCE_PROJECTION")
    return RSSvNextUncalibratedNeuralSceneCandidateV1(
        source=source,
        source_cas_sha256=expected_raw_cas_sha256,
        source_binding_sha256=source.source_binding_sha256,
        derived_conditioning_sha256=derived.conditioning_sha256,
        neural_bundle_sha256=neural_bundle.checkpoint_sha256,
        construction=construction,
        generation_backend_abi=construction_abi,
    )


__all__ = [
    "SCHEMA", "RSSvNextUncalibratedNeuralSceneCandidateV1",
    "run_uncalibrated_two_image_neural_scene_v1",
]
