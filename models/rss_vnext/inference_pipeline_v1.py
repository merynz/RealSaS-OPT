from __future__ import annotations

"""2-view -> one pinned RSS.vNext model -> sealed, replayable Compiler proposal.

This is the only permitted checkpoint-backed research inference entrypoint.
It does not skip the existing Stage19/carrier/graphics/product qualification
gates or create a playable ProductRevision merely from a model prediction.
The last-written receipt commits to the source tensor archive and proposal.
"""

from hashlib import sha256
from dataclasses import asdict
from pathlib import Path
from zipfile import ZipFile
import json
import os

import numpy as np
import torch
from torch import Tensor, nn

from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.rss_vnext_source_observation_v1 import (
    RSSvNextTwoViewSourceObservationV1,
    canonicalize_two_view_source_v1,
    MAX_BYTES as _MAX_CANONICAL_SOURCE_BYTES,
)
from compiler.realsas_compiler_core.rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1
from compiler.realsas_compiler_core.rss_vnext_inference_evidence_v1 import (
    RSSvNextInferenceEvidenceIRV1,
    validate_inference_evidence_v1,
)
from .inference_checkpoint_v1 import load_inference_checkpoint_v1
from .semantic_geometry_prior import RSSvNextSemanticLayerSpec
from .product_hybrid_open_seed_v1 import ProductHybridOpenM0PolicyV1
from .embedded_mira_decoder_v1 import (
    SCHEMA as EMBEDDED_MIRA_SCHEMA,
    encode_embedded_mira_decoder_v1,
)
from .model_config_archive_v1 import (
    encode_rss_vnext_unified_model_config_v1,
    decode_rss_vnext_unified_model_config_v1, matches_model_config_digest_v1,
)
from .neural_scene_archive_v1 import (
    SCHEMA as NEURAL_SCENE_SCHEMA,
    encode_neural_scene_carrier_v1,
    read_neural_scene_carrier_v1,
)
from .inference_evidence_export_v1 import (
    export_inference_evidence_v1, _source_tensor_digest,
)
from .inference_anchor_face_export_v1 import (
    export_rss_vnext_neural_socket_face_archive_v1,
)
from compiler.realsas_compiler_core.rss_vnext_socket_face_archive_v1 import (
    SCHEMA as NEURAL_ANCHOR_FACE_SCHEMA,
    read_rss_vnext_neural_socket_face_archive_v1,
)

_RECEIPT_SCHEMA = "RealSaS.RSSvNext.SourceToCompilerProposalReceipt.v2"
_RECEIPT_FILES = ("observed_source_tensors.npz", "neural_evidence.json", "inference_receipt.json")
_ORIGINAL_SOURCE_FILE = "original_two_view_source.npz"
_NEURAL_SCENE_FILE = "rss_vnext_neural_scene.npz"
_UNIFIED_CONFIG_FILE = "rss_vnext_unified_model_config.json"
_EMBEDDED_MIRA_FILE = "rss_vnext_embedded_mira_decoder.pt"
_ANCHOR_FACE_FILE = "rss_vnext_neural_anchor_face.json"
_MAX_SOURCE_BYTES = 128 * 1024 * 1024


def _unified_config_digest_v1(cfg) -> str:
    # Exact architecture_digest used by RSS training/checkpoint admission.
    return sha256(json.dumps(
        asdict(cfg), sort_keys=True, separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf8")).hexdigest()


def _digest_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_bytes(path: Path, value: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_bytes(value)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _source_preflight(rgba: Tensor, cameras: Tensor) -> None:
    if rgba.ndim != 5 or rgba.shape[:3] != (1, 2, 4):
        raise ValueError("RSS_VNEXT_RUN_TWO_SOURCE_RGBA_REQUIRED")
    if cameras.shape != (1, 2, 13):
        raise ValueError("RSS_VNEXT_RUN_CAMERA_13D_PAIR_REQUIRED")
    if rgba.dtype != torch.float32 or cameras.dtype != torch.float32:
        raise ValueError("RSS_VNEXT_RUN_FLOAT32_CONTRACT_REQUIRED")
    if rgba.device != cameras.device:
        raise ValueError("RSS_VNEXT_RUN_SOURCE_CAMERA_DEVICE_DRIFT")
    if rgba.shape[-1] < 14 or rgba.shape[-2] < 14:
        # DINOv2 uses 14-pixel patches; tiny test encoder can use 8x8.
        raise ValueError("RSS_VNEXT_RUN_SOURCE_RESOLUTION_TOO_SMALL")
    if rgba.shape[-1] > 2048 or rgba.shape[-2] > 2048:
        raise ValueError("RSS_VNEXT_RUN_SOURCE_RESOLUTION_TOO_LARGE")
    if not bool(torch.isfinite(rgba).all()) or not bool(torch.isfinite(cameras).all()):
        raise ValueError("RSS_VNEXT_RUN_NONFINITE_INPUT")
    if bool(((rgba < 0) | (rgba > 1)).any()):
        raise ValueError("RSS_VNEXT_RUN_RGBA_OUTSIDE_NORMALIZED_RANGE")
    if rgba.numel() * 4 + cameras.numel() * 4 > _MAX_SOURCE_BYTES:
        raise ValueError("RSS_VNEXT_RUN_SOURCE_ARCHIVE_TOO_LARGE")


@torch.no_grad()
def run_two_view_to_compiler_proposal_v1(
    *,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    vision_encoder: nn.Module,
    observed_rgba: Tensor,
    camera_features: Tensor,
    output_directory: str | Path,
    max_topology_tokens: int | None = None,
    generate_controls: bool = True,
    product_mode: bool = True,
    source_observation: RSSvNextTwoViewSourceObservationV1 | None = None,
    flexicubes_extractor=None,
    semantic_layer_specs: tuple[RSSvNextSemanticLayerSpec,...] | None = None,
    hybrid_open_policy: ProductHybridOpenM0PolicyV1 | None = None,
    hybrid_signed_layer: RSSvNextSemanticLayerSpec | None = None,
) -> dict:
    """Execute pinned checkpoint and commit the proposal with two source frames.

    ABSTAIN is a successful evidence outcome when learned topology fails.
    A successful neural output remains unqualified until existing courts pass.
    """
    _source_preflight(observed_rgba, camera_features)
    if (
        (hybrid_open_policy is None)!=(hybrid_signed_layer is None)
        or (hybrid_open_policy is not None and (
            type(hybrid_open_policy) is not ProductHybridOpenM0PolicyV1
            or type(hybrid_signed_layer) is not RSSvNextSemanticLayerSpec
            or semantic_layer_specs is not None
            or not product_mode
        ))
    ):
        raise ValueError("RSS_VNEXT_PIPELINE_HYBRID_EXPLICIT_PRODUCT_POLICY")
    if product_mode and source_observation is None:
        raise RuntimeError("RSS_VNEXT_PRODUCT_CANONICAL_SOURCE_REQUIRED")
    if source_observation is not None:
        if not isinstance(source_observation, RSSvNextTwoViewSourceObservationV1):
            raise RuntimeError("RSS_VNEXT_SOURCE_CANONICAL_TYPE_REQUIRED")
        normalized, cameras = source_observation.to_model_tensors(
            device=str(observed_rgba.device),
        )
        if not torch.equal(observed_rgba, normalized) or not torch.equal(camera_features, cameras):
            raise RuntimeError("RSS_VNEXT_SOURCE_NORMALIZATION_OR_CAMERA_DRIFT")
    target = Path(output_directory).resolve()
    target.mkdir(parents=True, exist_ok=True)
    # Refuse accidental reuse of an existing receipt: revision lineage is immutable.
    if any((target / name).exists() for name in (*_RECEIPT_FILES, _ORIGINAL_SOURCE_FILE, _NEURAL_SCENE_FILE, _UNIFIED_CONFIG_FILE, _EMBEDDED_MIRA_FILE, _ANCHOR_FACE_FILE)):
        raise RuntimeError("RSS_VNEXT_RUN_OUTPUT_REVISION_ALREADY_EXISTS")
    model = load_inference_checkpoint_v1(
        checkpoint_path,
        expected_sha256=expected_checkpoint_sha256,
        vision_encoder=vision_encoder,
        device=observed_rgba.device,
        product_mode=product_mode,
    )
    bundle = getattr(model, "_pinned_neural_bundle", None)
    if model.cfg.tessa_surface_requirement=="REQUIRE_EXPLICIT_MATERIAL":
        # Legacy calibrated evidence IR still serializes token/seed
        # topology, not material incidence+FSQ proofs. Do not silently
        # downgrade a selected material checkpoint to an older ABI.
        raise RuntimeError("MATERIAL_CALIBRATED_EXPORT_MIGRATION_REQUIRED")
    if (
        model.cfg.tessa_surface_requirement == "REQUIRE_SIGNED_IRIS_SURFACE"
        and flexicubes_extractor is None
    ):
        # Use the exact pinned source operator already installed for product
        # ShapeInference (not a new rasterizer or a second mesh generator).
        from models.iris.vnext.flexicubes_v1 import PinnedFlexiCubesV1
        source_root = os.environ.get("REALSAS_FLEXICUBES_ROOT", "").strip()
        deploy_root = os.environ.get("REALSAS_DEPLOY_ROOT", "").strip()
        if source_root:
            pinned_root = Path(source_root).expanduser().resolve()
        elif deploy_root:
            pinned_root = (
                Path(deploy_root).expanduser().resolve()
                / "foundations" / "flexicubes" / "source"
            )
        else:
            raise ValueError("RSS_VNEXT_INFERENCE_PINNED_IRIS_SURFACE_REQUIRED")
        flexicubes_extractor = PinnedFlexiCubesV1(
            pinned_root, device=observed_rgba.device,
        )
    if product_mode and bundle is None:
        raise RuntimeError("RSS_VNEXT_SHAPE_THREE_STAGE_BUNDLE_REQUIRED")
    generation = None
    if hybrid_open_policy is not None and bundle is None:
        raise RuntimeError("RSS_VNEXT_PIPELINE_HYBRID_PINNED_GENERATOR_REQUIRED")
    if bundle is not None:
        if source_observation is None:
            raise RuntimeError("RSS_VNEXT_GENERATIVE_RELEASE_REQUIRES_BOUND_ORIGINAL_SOURCE")
        from .realsas_product_neural_bundle_v1 import RSSvNextPinnedNeuralBundleV1
        from .realsas_two_source_construction_v1 import run_two_source_neural_construction_v1
        from .realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
        if type(bundle) is not RSSvNextPinnedNeuralBundleV1:
            raise RuntimeError("RSS_VNEXT_GENERATIVE_RELEASE_UNKNOWN_RUNTIME_BUNDLE")
        canonical_cameras, six_cameras = target_canonical_and_six_cameras_v1(
            1, device=str(observed_rgba.device), dtype=observed_rgba.dtype,
        )
        def _generation_seed(role: str) -> int:
            import hashlib
            digest = hashlib.sha256((
                source_observation.source_binding_sha256
                + expected_checkpoint_sha256 + role
            ).encode()).digest()
            return int.from_bytes(digest[:8], "big") % (2**63)
        generation = run_two_source_neural_construction_v1(
            model=model, observed_rgba=observed_rgba,
            original_camera_features=camera_features,
            source_binding_sha256=source_observation.source_binding_sha256,
            canonical_cameras=canonical_cameras,
            six_view_cameras=six_cameras,
            canonical_sampler=bundle.canonical,
            multiview_sampler=bundle.multiview,
            image_size=bundle.image_size,
            denoise_steps=bundle.denoise_steps,
            canonical_seed=_generation_seed("CANONICAL"),
            multiview_seed=_generation_seed("MULTIVIEW"),
            max_topology_tokens=max_topology_tokens,
            generate_controls=generate_controls,
            flexicubes_extractor=flexicubes_extractor,
            flexicubes_layers=semantic_layer_specs,
            hybrid_open_policy=hybrid_open_policy,
            hybrid_signed_layer=hybrid_signed_layer,
        )
        prediction = generation.proposal
    else:
        prediction = model.propose_teacher_free(
            observed_rgba,
            camera_features,
            max_topology_tokens=max_topology_tokens,
            generate_controls=generate_controls,
            executable_constraint_operators=(
                tuple(RIG_CONSTRAINT_OPERATOR_IDS_V1) if generate_controls else None
            ),
            # Older research checkpoint seam accepts only the original
            # proposal signature. Product checkpoints above require the
            # pinned surface, so no silent topology downgrade is possible.
            **({
                "flexicubes_extractor": flexicubes_extractor,
                "flexicubes_layer": (
                    semantic_layer_specs[0] if semantic_layer_specs is not None
                    else RSSvNextSemanticLayerSpec(
                        "all", model.cfg.semantic_role_schema().roles,
                    )
                ),
                "flexicubes_layers": semantic_layer_specs,
            } if flexicubes_extractor is not None else {}),
        )
    evidence = export_inference_evidence_v1(
        prediction,
        original_rgba=observed_rgba,
        original_camera_features=camera_features,
        checkpoint_sha256=expected_checkpoint_sha256,
    )
    validate_inference_evidence_v1(
        evidence, expected_checkpoint_sha256=expected_checkpoint_sha256,
    )
    anchor_archive = export_rss_vnext_neural_socket_face_archive_v1(
        prediction, evidence=evidence,
    )
    if anchor_archive is not None:
        _atomic_bytes(target / _ANCHOR_FACE_FILE, anchor_archive)
    # Export the actual embedded MIRA FSQ + spatial decoder weights from this
    # SAME unified checkpoint. No fake independent MIRA model release or
    # launcher-supplied codec digest is allowed to establish skin-code meaning.
    mira_decoder_bytes = encode_embedded_mira_decoder_v1(
        model, parent_unified_checkpoint_sha256=expected_checkpoint_sha256,
    )
    _atomic_bytes(target / _EMBEDDED_MIRA_FILE, mira_decoder_bytes)
    # Persist the exact codec/model architecture separately so Compiler
    # can replay TESSA and the joint region schema WITHOUT loading a second
    # checkpoint or guessing hidden training configuration.
    config_bytes = encode_rss_vnext_unified_model_config_v1(
        model.cfg, checkpoint_sha256=expected_checkpoint_sha256,
    )
    _atomic_bytes(target / _UNIFIED_CONFIG_FILE, config_bytes)
    # Persist every model-owned neural carrier field independently of the
    # canonical decision path. A legal topology ABSTAIN still carries this
    # scene so Semantic, Graphics and Mechanics never depend on Mesh success.
    carrier_bytes = encode_neural_scene_carrier_v1(
        prediction["state"], evidence=evidence,
    )
    read_neural_scene_carrier_v1(carrier_bytes, evidence=evidence)
    carrier_path = target / _NEURAL_SCENE_FILE
    _atomic_bytes(carrier_path, carrier_bytes)
    source_path, evidence_path, receipt_path = (
        target / _RECEIPT_FILES[0],
        target / _RECEIPT_FILES[1],
        target / _RECEIPT_FILES[2],
    )
    source_tmp = source_path.with_name(source_path.name + ".tmp")
    try:
        with source_tmp.open("wb") as fp:
            np.savez_compressed(
                fp,
                observed_rgba=observed_rgba.detach().cpu().numpy(),
                camera_features=camera_features.detach().cpu().numpy(),
            )
        os.replace(source_tmp, source_path)
    finally:
        source_tmp.unlink(missing_ok=True)
    payload = json.dumps(
        evidence.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    _atomic_bytes(evidence_path, payload)
    receipt = {
        "schema": _RECEIPT_SCHEMA,
        "status": evidence.mesh_status,
        "checkpoint_sha256": expected_checkpoint_sha256,
        "unified_model_config_sha256": _unified_config_digest_v1(model.cfg),
        "unified_model_config_file_sha256": _digest_file(target / _UNIFIED_CONFIG_FILE),
        "embedded_mira_decoder_schema": EMBEDDED_MIRA_SCHEMA,
        "embedded_mira_decoder_file_sha256": _digest_file(target / _EMBEDDED_MIRA_FILE),
        "embedded_mira_independent_release_required": False,
        "embedded_mira_discrete_runtime_parity_qualified": False,
        "source_archive_sha256": _digest_file(source_path),
        "evidence_file_sha256": _digest_file(evidence_path),
        "neural_scene_schema": NEURAL_SCENE_SCHEMA,
        "neural_scene_file_sha256": _digest_file(carrier_path),
        "neural_scene_retained_after_mesh_abstain": True,
        "neural_scene_product_authority": False,
        "evidence_hash": evidence.evidence_hash,
        "observed_view_count": 2,
        "product_revision_minted": False,
        "qualification_status": "COMPILER_EVIDENCE_SEALED_NOT_PRODUCT_QUALIFIED",
    }
    if anchor_archive is not None:
        receipt.update({
            "anchor_face_archive_schema": NEURAL_ANCHOR_FACE_SCHEMA,
            "anchor_face_archive_file_sha256": _digest_file(target / _ANCHOR_FACE_FILE),
            "anchor_face_archive_authority": "MODEL_SELECTED_UNQUALIFIED_ONLY",
            "anchor_face_executable_attachment_qualified": False,
        })
    if generation is not None:
        receipt["scene_construction_policy"] = "TWO_ORIGINAL_TO_CANONICAL_TO_SIX_GENERATED_RGB_NORMAL"
        receipt["generation_checkpoint_binding_sha256"] = generation.construction_checkpoint_binding_sha256
        receipt["canonical_stage_checkpoint_sha256"] = generation.canonical_checkpoint_sha256
        receipt["multiview_stage_checkpoint_sha256"] = generation.multiview_checkpoint_sha256
        receipt["generated_view_count"] = 6
        receipt["generated_source_observation"] = False
    if source_observation is not None:
        original = target / _ORIGINAL_SOURCE_FILE
        original_tmp = original.with_name(original.name + ".tmp")
        try:
            with original_tmp.open("wb") as fp:
                np.savez_compressed(
                    fp,
                    native_rgba=source_observation.native_rgba,
                    camera_features=source_observation.camera_features,
                    source_rights_claim_sha256=np.asarray(
                        [source_observation.source_rights_claim_sha256],
                    ),
                )
            os.replace(original_tmp, original)
        finally:
            original_tmp.unlink(missing_ok=True)
        receipt["canonical_source_binding_sha256"] = source_observation.source_binding_sha256
        receipt["canonical_source_file_sha256"] = _digest_file(original)
        receipt["source_rights_claim_sha256"] = source_observation.source_rights_claim_sha256
        receipt["source_rights_verified"] = False
        receipt["source_normalization"] = "RGBA_UINT8_DIV_255_FLOAT32_NO_COMPOSITE_NO_RECENTER"
    receipt["receipt_hash"] = content_sha256(receipt)
    _atomic_bytes(
        receipt_path,
        json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode("utf-8"),
    )
    return receipt


def read_compiler_proposal_receipt_v1(
    directory: str | Path,
    *,
    expected_checkpoint_sha256: str,
    _carrier_decoder_follows: bool = False,
) -> tuple[dict, RSSvNextInferenceEvidenceIRV1]:
    """Validate persisted artifacts before handing evidence to Compiler courts."""
    root = Path(directory).resolve()
    source_path, evidence_path, receipt_path = (
        root / _RECEIPT_FILES[0], root / _RECEIPT_FILES[1], root / _RECEIPT_FILES[2]
    )
    receipt = json.loads(receipt_path.read_text("utf-8"))
    if receipt.get("schema") != _RECEIPT_SCHEMA:
        raise RuntimeError("RSS_VNEXT_RECEIPT_SCHEMA_DRIFT")
    claimed = dict(receipt)
    claimed_hash = claimed.pop("receipt_hash", None)
    if claimed_hash != content_sha256(claimed):
        raise RuntimeError("RSS_VNEXT_RECEIPT_HASH_DRIFT")
    generation_keys = {
        "scene_construction_policy", "generation_checkpoint_binding_sha256",
        "canonical_stage_checkpoint_sha256", "multiview_stage_checkpoint_sha256",
        "generated_view_count", "generated_source_observation",
    }
    has_generation = generation_keys.issubset(receipt)
    if generation_keys.intersection(receipt) and not has_generation:
        raise RuntimeError("RSS_VNEXT_RECEIPT_GENERATION_FIELDS_INCOMPLETE")
    if has_generation and (
        receipt["scene_construction_policy"]
        != "TWO_ORIGINAL_TO_CANONICAL_TO_SIX_GENERATED_RGB_NORMAL"
        or receipt["generated_view_count"] != 6
        or receipt["generated_source_observation"] is not False
        or any(
            type(receipt[key]) is not str or len(receipt[key]) != 64
            or any(c not in "0123456789abcdef" for c in receipt[key])
            for key in (
                "generation_checkpoint_binding_sha256",
                "canonical_stage_checkpoint_sha256",
                "multiview_stage_checkpoint_sha256",
            )
        )
    ):
        raise RuntimeError("RSS_VNEXT_RECEIPT_GENERATION_AUTHORITY_INVALID")
    if (
        receipt.get("checkpoint_sha256") != expected_checkpoint_sha256
        or type(receipt.get("unified_model_config_sha256")) is not str
        or len(receipt["unified_model_config_sha256"]) != 64
        or any(c not in "0123456789abcdef" for c in receipt["unified_model_config_sha256"])
        or receipt.get("observed_view_count") != 2
        or receipt.get("product_revision_minted") is not False
        or receipt.get("qualification_status") != "COMPILER_EVIDENCE_SEALED_NOT_PRODUCT_QUALIFIED"
    ):
        raise RuntimeError("RSS_VNEXT_RECEIPT_AUTHORITY_DRIFT")
    if (
        _digest_file(source_path) != receipt.get("source_archive_sha256")
        or _digest_file(evidence_path) != receipt.get("evidence_file_sha256")
    ):
        raise RuntimeError("RSS_VNEXT_RECEIPT_ARTIFACT_BYTES_DRIFT")
    if (
        receipt.get("neural_scene_schema") != NEURAL_SCENE_SCHEMA
        or receipt.get("neural_scene_retained_after_mesh_abstain") is not True
        or receipt.get("neural_scene_product_authority") is not False
    ):
        raise RuntimeError("RSS_VNEXT_RECEIPT_NEURAL_CARRIER_POLICY_DRIFT")
    mira_path = root / _EMBEDDED_MIRA_FILE
    if (
        receipt.get("embedded_mira_decoder_schema") != EMBEDDED_MIRA_SCHEMA
        or receipt.get("embedded_mira_independent_release_required") is not False
        or receipt.get("embedded_mira_discrete_runtime_parity_qualified") is not False
        or not mira_path.is_file()
        or mira_path.stat().st_size > 512 * 1024 * 1024
        or _digest_file(mira_path) != receipt.get("embedded_mira_decoder_file_sha256")
    ):
        raise RuntimeError("RSS_VNEXT_RECEIPT_EMBEDDED_MIRA_PARENT_OR_BYTES_DRIFT")
    cfg_path = root / _UNIFIED_CONFIG_FILE
    if (
        not cfg_path.is_file()
        or _digest_file(cfg_path) != receipt.get("unified_model_config_file_sha256")
    ):
        raise RuntimeError("RSS_VNEXT_RECEIPT_UNIFIED_CONFIG_BYTES_DRIFT")
    decode_rss_vnext_unified_model_config_v1(
        cfg_path.read_bytes(),
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_config_sha256=receipt["unified_model_config_sha256"],
    )
    carrier_path = root / _NEURAL_SCENE_FILE
    if (
        not carrier_path.is_file()
        or carrier_path.stat().st_size > 512 * 1024 * 1024
        or _digest_file(carrier_path) != receipt.get("neural_scene_file_sha256")
    ):
        raise RuntimeError("RSS_VNEXT_RECEIPT_NEURAL_CARRIER_BYTES_DRIFT")
    raw = json.loads(evidence_path.read_text("utf-8"))
    evidence = RSSvNextInferenceEvidenceIRV1(**raw)
    validate_inference_evidence_v1(
        evidence, expected_checkpoint_sha256=expected_checkpoint_sha256,
    )
    if evidence.evidence_hash != receipt["evidence_hash"] or evidence.mesh_status != receipt["status"]:
        raise RuntimeError("RSS_VNEXT_RECEIPT_EVIDENCE_DRIFT")
    anchor_path = root / _ANCHOR_FACE_FILE
    expected_anchor_digest = receipt.get("anchor_face_archive_file_sha256")
    if expected_anchor_digest is None:
        if anchor_path.exists():
            raise RuntimeError("RSS_VNEXT_RECEIPT_UNDECLARED_ANCHOR_FACE_ARCHIVE")
    else:
        if (
            receipt.get("anchor_face_archive_schema") != NEURAL_ANCHOR_FACE_SCHEMA
            or receipt.get("anchor_face_archive_authority") != "MODEL_SELECTED_UNQUALIFIED_ONLY"
            or receipt.get("anchor_face_executable_attachment_qualified") is not False
            or not anchor_path.is_file()
            or anchor_path.stat().st_size > 2 * 1024 * 1024
            or _digest_file(anchor_path) != expected_anchor_digest
        ):
            raise RuntimeError("RSS_VNEXT_RECEIPT_ANCHOR_FACE_ARCHIVE_BYTES_DRIFT")
        read_rss_vnext_neural_socket_face_archive_v1(
            anchor_path.read_bytes(), evidence=evidence,
        )
    if not _carrier_decoder_follows:
        read_neural_scene_carrier_v1(
            carrier_path.read_bytes(), evidence=evidence,
            expected_generation_checkpoint_sha256=(
                receipt["generation_checkpoint_binding_sha256"]
                if has_generation else None
            ),
        )
    # _carrier_decoder_follows is an internal performance seam for consumers
    # that immediately run the SAME bound neural-carrier court themselves.
    # The public/default receipt reader never skips full archive validation.
    if source_path.stat().st_size > _MAX_SOURCE_BYTES:
        raise RuntimeError("RSS_VNEXT_RECEIPT_SOURCE_BUNDLE_TOO_LARGE")
    with np.load(source_path, allow_pickle=False) as archive:
        if set(archive.files) != {"observed_rgba", "camera_features"}:
            raise RuntimeError("RSS_VNEXT_RECEIPT_SOURCE_FIELDS_DRIFT")
        rgba = torch.from_numpy(archive["observed_rgba"])
        cam = torch.from_numpy(archive["camera_features"])
    _source_preflight(rgba, cam)
    canonical_fields = {
        "canonical_source_binding_sha256", "canonical_source_file_sha256",
        "source_rights_claim_sha256", "source_rights_verified",
        "source_normalization",
    }
    present = canonical_fields.intersection(receipt)
    if present and present != canonical_fields:
        raise RuntimeError("RSS_VNEXT_RECEIPT_CANONICAL_SOURCE_FIELDS_INCOMPLETE")
    original_path = root / _ORIGINAL_SOURCE_FILE
    if present:
        if receipt["source_rights_verified"] is not False:
            raise RuntimeError("RSS_VNEXT_SOURCE_RIGHTS_PREMATURE_AUTHORITY")
        if receipt["source_normalization"] != "RGBA_UINT8_DIV_255_FLOAT32_NO_COMPOSITE_NO_RECENTER":
            raise RuntimeError("RSS_VNEXT_SOURCE_NORMALIZATION_POLICY_DRIFT")
        if (
            not original_path.is_file()
            or original_path.stat().st_size > _MAX_CANONICAL_SOURCE_BYTES
            or _digest_file(original_path) != receipt["canonical_source_file_sha256"]
        ):
            raise RuntimeError("RSS_VNEXT_RECEIPT_CANONICAL_SOURCE_BYTES_DRIFT")
        # Bound decompressed NumPy entries before loading untrusted archives.
        with ZipFile(original_path) as zf:
            entries = zf.infolist()
            if (
                len(entries) != 3
                or sum(entry.file_size for entry in entries) > _MAX_CANONICAL_SOURCE_BYTES
                or any(entry.file_size > _MAX_CANONICAL_SOURCE_BYTES for entry in entries)
            ):
                raise RuntimeError("RSS_VNEXT_CANONICAL_SOURCE_ARCHIVE_LIMIT")
        with np.load(original_path, allow_pickle=False) as raw:
            if set(raw.files) != {
                "native_rgba", "camera_features", "source_rights_claim_sha256",
            }:
                raise RuntimeError("RSS_VNEXT_CANONICAL_SOURCE_ARCHIVE_FIELDS_DRIFT")
            rights = raw["source_rights_claim_sha256"]
            if rights.shape != (1,):
                raise RuntimeError("RSS_VNEXT_CANONICAL_SOURCE_RIGHTS_FIELD_INVALID")
            canonical = canonicalize_two_view_source_v1(
                raw["native_rgba"], raw["camera_features"],
                source_rights_claim_sha256=str(rights[0]),
            )
        normalized_rgba, normalized_camera = canonical.to_model_tensors()
        if (
            not torch.equal(normalized_rgba, rgba)
            or not torch.equal(normalized_camera, cam)
            or canonical.source_binding_sha256 != receipt["canonical_source_binding_sha256"]
            or canonical.source_rights_claim_sha256 != receipt["source_rights_claim_sha256"]
        ):
            raise RuntimeError("RSS_VNEXT_CANONICAL_SOURCE_OBSERVATION_BINDING_DRIFT")
    elif original_path.exists():
        raise RuntimeError("RSS_VNEXT_RECEIPT_UNDECLARED_SOURCE_ARTIFACT")
    if (
        _source_tensor_digest(rgba[0, 0]) != evidence.observed_front_sha256
        or _source_tensor_digest(rgba[0, 1]) != evidence.observed_back_sha256
        or _source_tensor_digest(cam) != evidence.camera_binding_sha256
    ):
        raise RuntimeError("RSS_VNEXT_RECEIPT_OBSERVATION_HASH_DRIFT")
    return receipt, evidence


@torch.no_grad()
def run_canonical_two_view_to_compiler_proposal_v1(
    *,
    source_observation: RSSvNextTwoViewSourceObservationV1,
    checkpoint_path: str | Path,
    expected_checkpoint_sha256: str,
    vision_encoder: nn.Module,
    output_directory: str | Path,
    max_topology_tokens: int | None = None,
    generate_controls: bool = True,
    product_mode: bool = True,
    hybrid_open_policy: ProductHybridOpenM0PolicyV1 | None = None,
    hybrid_signed_layer: RSSvNextSemanticLayerSpec | None = None,
) -> dict:
    """Only canonical source entry into production-oriented RSS.vNext inference.

    A rights *claim* and a model prediction are not qualification receipts.
    Source input is never replaced by synthetic camera or novel-view evidence.
    """
    rgba, camera = source_observation.to_model_tensors()
    return run_two_view_to_compiler_proposal_v1(
        checkpoint_path=checkpoint_path,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        vision_encoder=vision_encoder,
        observed_rgba=rgba,
        camera_features=camera,
        output_directory=output_directory,
        max_topology_tokens=max_topology_tokens,
        generate_controls=generate_controls,
        product_mode=product_mode,
        source_observation=source_observation,
        hybrid_open_policy=hybrid_open_policy,
        hybrid_signed_layer=hybrid_signed_layer,
    )


def read_compiler_neural_scene_v1(
    directory: str | Path,
    *, expected_checkpoint_sha256: str,
) -> dict[str, Tensor]:
    """Independent consumer read, verified against the SAME source+model court."""
    _, evidence = read_compiler_proposal_receipt_v1(
        directory, expected_checkpoint_sha256=expected_checkpoint_sha256,
        _carrier_decoder_follows=True,
    )
    return read_neural_scene_carrier_v1(
        (Path(directory).resolve() / _NEURAL_SCENE_FILE).read_bytes(),
        evidence=evidence,
    )


def read_compiler_expert_fanout_v1(
    directory: str | Path,
    *,
    expected_checkpoint_sha256: str,
    model_config,
):
    """Read original RSS two-view + unified scene + typed specialist evidence.

    Receipt verifies all CAS files/observations; the fan-out court decodes the
    large shared neural archive exactly ONCE. Mesh need not exist. No alternate
    IRIS V3 independent checkpoint or fixed humanoid semantic adapter.
    """
    from compiler.realsas_compiler_core.rss_vnext_expert_fanout_v1 import (
        open_rss_vnext_expert_fanout_v1,
    )
    receipt, evidence = read_compiler_proposal_receipt_v1(
        directory,
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        _carrier_decoder_follows=True,
    )
    if not matches_model_config_digest_v1(model_config,receipt["unified_model_config_sha256"]):
        raise RuntimeError("RSS_VNEXT_RECEIPT_UNIFIED_MODEL_CONFIG_DRIFT")
    return open_rss_vnext_expert_fanout_v1(
        evidence,
        (Path(directory).resolve() / _NEURAL_SCENE_FILE).read_bytes(),
        expected_checkpoint_sha256=expected_checkpoint_sha256,
        expected_model_config_sha256=receipt["unified_model_config_sha256"],
        model_config=model_config,
    )


def read_compiler_model_selected_socket_face_join_v1(
    directory: str | Path, *,
    expected_checkpoint_sha256: str,
    model_config,
):
    """Replay original model carrier and neural HELD/HOLDER as typed candidates.

    No source contact, held-object transform, canonical edit authority or
    executable PuppetRevision is granted by this reader.
    """
    from compiler.realsas_compiler_core.rss_vnext_surface_decisions_v1 import (
        compile_rss_vnext_surface_candidates_v1,
    )
    from compiler.realsas_compiler_core.rss_vnext_socket_face_archive_v1 import (
        compile_model_selected_rss_vnext_socket_face_join_v1,
    )
    fanout = read_compiler_expert_fanout_v1(
        directory, expected_checkpoint_sha256=expected_checkpoint_sha256,
        model_config=model_config,
    )
    sidecar = Path(directory).resolve() / _ANCHOR_FACE_FILE
    if not sidecar.is_file():
        return None
    archive = read_rss_vnext_neural_socket_face_archive_v1(
        sidecar.read_bytes(), evidence=fanout.evidence,
    )
    surface = compile_rss_vnext_surface_candidates_v1(fanout)
    return compile_model_selected_rss_vnext_socket_face_join_v1(
        fanout=fanout, surface=surface, archive=archive,
    )


__all__ = [
    "read_compiler_model_selected_socket_face_join_v1",
    "read_compiler_expert_fanout_v1",
    "read_compiler_neural_scene_v1",
    "run_two_view_to_compiler_proposal_v1",
    "run_canonical_two_view_to_compiler_proposal_v1",
    "read_compiler_proposal_receipt_v1",
]
