from __future__ import annotations

"""Pinned source-native diffusion teachers. No student image as ground truth.

A/B training receives frozen image tokens / source-rendered targets prepared
by the separate data foundry. This court compares actual tensor BYTES to an
independently admitted source-native registry. Generated Stage A/B predictions
do not receive this authority; they remain inference hypotheses.

A stage A receipt MUST also bind the original-two-image identity and frozen
source-encoder weights. The batch token hash alone cannot certify original
provenance; this upstream link is enforced by the separate source foundry.
"""

from hashlib import sha256
from typing import Any, Mapping
import json

import torch
from torch import Tensor

SINGLE_A="A_SINGLE_REFERENCE_CANONICALIZATION_V1"
STAGES=("A_CANONICAL_SDXL","B_PAIRED_RGB_NORMAL_MVADAPTER",SINGLE_A)
SCHEMA="RealSaS.RSSvNext.SourceQualifiedSDXLMVAdapterStageAB.v2"
AUTHORITY="QUALIFIED_INDEPENDENT_NATIVE_3D_RENDER_NOT_GENERATED"


def _hex(value:object)->bool:
    return type(value) is str and len(value)==64 and all(
        c in "0123456789abcdef" for c in value
    )


def source_tensor_bytes_sha256_v2(t:Tensor)->str:
    if not isinstance(t,Tensor) or not torch.is_floating_point(t):
        raise ValueError("RSS_VNEXT_STAGE_AB_TEACHER_TENSOR_INVALID")
    if not bool(torch.isfinite(t).all()):
        raise ValueError("RSS_VNEXT_STAGE_AB_TEACHER_NONFINITE")
    raw=t.detach().contiguous().cpu()
    head=json.dumps({
        "shape":list(raw.shape),"dtype":str(raw.dtype),
    },sort_keys=True,separators=(",",":")).encode()
    return sha256(head+b"\0"+raw.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def source_stageab_tensor_digests_v2(stage:str,batch:Any)->dict[str,str]:
    if stage not in STAGES:
        raise ValueError("RSS_VNEXT_STAGE_AB_TRUTH_STAGE_INVALID")
    if stage==SINGLE_A:
        return {k+"_sha256":source_tensor_bytes_sha256_v2(getattr(batch,k)) for k in (
            "source_rgba","target_canonical_rgba","source_valid","target_valid")}
    fields=(
        (
            "source_tokens","target_canonical_rgba","target_valid",
            "target_cameras","canonical_pose_queries",
        )
        if stage=="A_CANONICAL_SDXL" else
        (
            "canonical_rgba","rgb","normal_encoded_rgb",
            "alpha","valid","target_cameras","plucker_controls",
            "prompt_embeds","pooled_text_embeds",
            "empty_prompt_embeds","empty_pooled_text_embeds",
        )
    )
    result={
        field+"_sha256":source_tensor_bytes_sha256_v2(getattr(batch,field))
        for field in fields
    }
    if stage=="B_PAIRED_RGB_NORMAL_MVADAPTER" and getattr(batch,"semantic_level",None) is not None:
        result["time_ids_sha256"]=source_tensor_bytes_sha256_v2(batch.time_ids)
    return result


def qualify_stageab_training_source_v2(
    *,stage:str,batch:Any,
    dataset_manifest_sha256:str,
    trusted_source_registry:Mapping[str,Mapping[str,Any]],
)->str:
    """Reject unregistered/altered targets before any optimizer operation."""
    if (
        stage not in STAGES or not _hex(dataset_manifest_sha256)
        or not isinstance(trusted_source_registry,Mapping)
    ):
        raise ValueError("RSS_VNEXT_STAGE_AB_TRUTH_REGISTRY_POLICY")
    key=getattr(batch,"source_render_qualification_key",None)
    receipt=trusted_source_registry.get(key)
    if not isinstance(receipt, Mapping):
        raise ValueError("RSS_VNEXT_STAGE_AB_SOURCE_TRUTH_NOT_REGISTERED")
    required={
        "schema":SCHEMA,"admission_status":AUTHORITY,
        "stage":stage,
        "dataset_manifest_sha256":dataset_manifest_sha256,
        "source_render_qualification_key":key,
        "generated_model_prediction_as_teacher":False,
        "source_3d_renders_independently_audited":True,
        **source_stageab_tensor_digests_v2(stage,batch),
    }
    layered=stage=="B_PAIRED_RGB_NORMAL_MVADAPTER" and getattr(batch,"semantic_level",None) is not None
    if layered:
        required.update(
            semantic_level=batch.semantic_level,
            semantic_policy_sha256=batch.semantic_policy_sha256,
            canonical_reference_count=1,
            canonical_reference_is_full_front=True,
            source_layer_selection_independently_audited=True,
        )
    if stage==SINGLE_A:
        required.update(original_observed_view_count=1,canonical_reference_count=1,
            source_pose_independently_replayed=True,canonical_pose_independently_replayed=True,
            source_appearance_independently_reviewed=True,source_back_used_as_student_input=False,
            source_missing_geometry_synthesized_as_truth=False)
        if any(not _hex(receipt.get(k)) for k in (
            "source_pose_state_sha256","canonical_state_sha256","source_render_recipe_sha256",
            "canonical_render_recipe_sha256","stage_a_pretrained_graph_sha256",
            "source_asset_sha256","native_source_receipt_sha256")):
            raise ValueError("STAGE_A_NATIVE_SOURCE_RECEIPT_DRIFT")
        if any(receipt.get(k)!=v for k,v in required.items()):
            raise ValueError("STAGE_A_NATIVE_SOURCE_RECEIPT_DRIFT")
        return sha256(json.dumps(dict(receipt),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    if (
        any(receipt.get(k)!=v for k,v in required.items())
        or not _hex(receipt.get("source_asset_sha256"))
        or not _hex(receipt.get("original_front_rgba_sha256" if layered else "original_two_rgba_sha256"))
        or (layered and any(not _hex(receipt.get(k)) for k in (
            "canonical_state_sha256","source_layer_render_recipe_sha256","semantic_policy_sha256",
        )))
        or not _hex(receipt.get("native_source_receipt_sha256"))
        or (
            stage=="A_CANONICAL_SDXL" and
            not _hex(receipt.get("frozen_source_encoder_sha256"))
        )
    ):
        raise ValueError("RSS_VNEXT_STAGE_AB_NATIVE_TEACHER_RECEIPT_DRIFT")
    if layered:
        from .factory_reference_layer_bank_v1 import qualify_stage_b_factory_bank_v1
        if batch.canonical_rgba.shape[0]!=1:
            raise ValueError("FACTORY_LAYER_BANK_SINGLE_ACTOR_RECEIPT_REQUIRED")
        qualify_stage_b_factory_bank_v1(key=key,registry=trusted_source_registry)
    return sha256(json.dumps(
        dict(receipt),sort_keys=True,separators=(",",":"),
        allow_nan=False,
    ).encode()).hexdigest()


def digest_stageab_registry_v2(
    registry:Mapping[str,Mapping[str,Any]],
)->str:
    if not isinstance(registry,Mapping) or not registry:
        raise ValueError("RSS_VNEXT_STAGE_AB_EMPTY_TRUSTED_REGISTRY")
    return sha256(json.dumps({
        str(k):dict(v) for k,v in registry.items()
    },sort_keys=True,separators=(",",":"),
        allow_nan=False,
    ).encode()).hexdigest()


__all__=[
    "SCHEMA","AUTHORITY","STAGES",
    "source_tensor_bytes_sha256_v2",
    "source_stageab_tensor_digests_v2",
    "qualify_stageab_training_source_v2",
    "digest_stageab_registry_v2",
]
