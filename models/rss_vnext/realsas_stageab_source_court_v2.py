from __future__ import annotations

"""Pinned source-native diffusion teachers. No student image as ground truth.

A/B training receives frozen image tokens / source-rendered targets prepared
by the separate data foundry. This court compares actual tensor BYTES to an
independently admitted source-native registry. Generated Stage A/B predictions
do not receive this authority; they remain inference hypotheses.

Stage A binds one source image and an independently replayed canonical A-pose
on the same rig. Pose metadata is source evidence, never a student input.
"""

from hashlib import sha256
from typing import Any, Mapping
import json

import torch
from torch import Tensor

SINGLE_A="A_SINGLE_REFERENCE_CANONICALIZATION_V1"
from .reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY,reference_row_policy_v8
POSE_POLICY=LEGACY_REFERENCE_POLICY
STAGES=(SINGLE_A,"B_PAIRED_RGB_NORMAL_MVADAPTER")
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
    fields=(
        ("source_rgba","target_canonical_rgba","source_valid","target_valid")
        if stage==SINGLE_A else
        (
            "canonical_rgba","rgb","normal_encoded_rgb",
            "alpha","valid","target_cameras","plucker_controls",
            "prompt_embeds","pooled_text_embeds",
            "empty_prompt_embeds","empty_pooled_text_embeds",
        )
    )
    return {
        field+"_sha256":source_tensor_bytes_sha256_v2(getattr(batch,field))
        for field in fields
    }


def qualify_stageab_training_source_v2(
    *,stage:str,batch:Any,
    dataset_manifest_sha256:str,
    trusted_source_registry:Mapping[str,Mapping[str,Any]],
    evaluation_only:bool=False,
)->str:
    """Reject unregistered/altered targets before any optimizer operation."""
    if (
        type(evaluation_only) is not bool or (evaluation_only and stage!=SINGLE_A)
        or stage not in STAGES or not _hex(dataset_manifest_sha256)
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
    if stage==SINGLE_A:
        batch.validate()
        from .reference_image_supervision_v8 import image_only_scope_v8,require_image_supervision_review_v8
        image_only=image_only_scope_v8(receipt)
        if image_only:
            require_image_supervision_review_v8(receipt,trusted_source_registry,stage="A")
        policy=reference_row_policy_v8(receipt,trusted_source_registry)
        from .reference_framing_policy_v8 import LEGACY_INPUT_POLICY,require_square_target_v8
        require_square_target_v8(batch.target_canonical_rgba,receipt.get("canonical_input_policy",LEGACY_INPUT_POLICY))
        required.update(
            original_observed_view_count=1,canonical_reference_count=1,
            split="VAL" if evaluation_only else "TRAIN",
            pose_policy=policy,
            source_pose_independently_replayed=True,canonical_pose_independently_replayed=True,
            same_native_rig_and_actor_independently_verified=True,
            source_appearance_independently_reviewed=True,
            source_back_used_as_student_input=False,
            source_missing_geometry_synthesized_as_truth=False,
            source_pose_used_as_student_metadata=False,
        )
        fields=("source_pose_state_sha256","canonical_pose_state_sha256",
                "canonical_state_sha256","native_rig_binding_sha256",
                "canonical_pose_program_sha256","source_render_recipe_sha256",
                "canonical_render_recipe_sha256",
                "source_asset_sha256","native_source_receipt_sha256")
        # Source image truth does not depend on the choice of pretrained
        # graph. The actual optimizer seam still requires the independently
        # verified exact stage_a_pretrained_graph_sha256 (no bypass).
        if not image_only or "stage_a_pretrained_graph_sha256" in receipt:
            fields+=("stage_a_pretrained_graph_sha256",)
        if (any(receipt.get(k)!=v for k,v in required.items())
            or any(not _hex(receipt.get(k)) for k in fields)):
            raise ValueError("STAGE_A_NATIVE_SOURCE_RECEIPT_DRIFT")
        # Identity examples are explicit, never silently treated as evidence
        # that the model learns a nontrivial pose transfer.
        relation=receipt.get("source_to_canonical_pose_relation")
        equal=receipt["source_pose_state_sha256"]==receipt["canonical_pose_state_sha256"]
        if (relation not in ("NONIDENTITY_POSE_TRANSFER","CANONICAL_IDENTITY")
            or equal!=(relation=="CANONICAL_IDENTITY")
            or receipt.get("source_to_canonical_pose_relation_independently_verified") is not True):
            raise ValueError("STAGE_A_NATIVE_POSE_RELATION_DRIFT")
        return sha256(json.dumps(dict(receipt),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    if (
        any(receipt.get(k)!=v for k,v in required.items())
        or not _hex(receipt.get("source_asset_sha256"))
        or not _hex(receipt.get("original_two_rgba_sha256"))
        or not _hex(receipt.get("native_source_receipt_sha256"))
    ):
        raise ValueError("RSS_VNEXT_STAGE_AB_NATIVE_TEACHER_RECEIPT_DRIFT")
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
    "SCHEMA","AUTHORITY","STAGES","SINGLE_A","POSE_POLICY",
    "source_tensor_bytes_sha256_v2",
    "source_stageab_tensor_digests_v2",
    "qualify_stageab_training_source_v2",
    "digest_stageab_registry_v2",
]
