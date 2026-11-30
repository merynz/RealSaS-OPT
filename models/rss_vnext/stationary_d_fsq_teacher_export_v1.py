from __future__ import annotations

"""Offline targets derived from one completed D snapshot, never live E.

This exports a DERIVED token label, not independent source rig/skin truth.
D's source receipt is validated by its actual objective. E still needs its
independent rig/skin/pose receipts, with the final sequence digest.
"""
from dataclasses import replace
from math import isfinite
from typing import Mapping
import torch

from models.axis.rig_program_model_v6 import RigTokenKindV6
from .training_engine import (
    axis_teacher_sequence_sha256_v6, frozen_mira_codec_state_sha256_v6,
    source_surface_tensor_sha256, content_fields_sha256,
)

SCHEMA="RSSvNext.StationaryDFSQTeacher.v1"


@torch.no_grad()
def derive_stationary_d_fsq_teacher_v1(*,trainer,batch,
                                     d_handoff_sha256:str):
    if trainer.step<1 or not _sha(d_handoff_sha256):
        raise ValueError("RSS_VNEXT_STATIONARY_D_NOT_COMPLETED")
    # Same trained D forward, with its independently registered exact source
    # mesh/joint alignment. Do NOT pretend a native-domain encoder was fitted.
    trainer._assert_scope()
    trainer._assert_frozen_state_identity()
    result=trainer.objective(batch)
    seq=batch.axis_teacher_sequence
    kinds=seq.kind_ids[0]
    slots=torch.where(seq.attention_mask[0].bool() &
                      (kinds==int(RigTokenKindV6.SKIN_CODE)))[0]
    ids=result.token_ids.detach().reshape(-1)
    if (ids.dtype!=torch.long or len(ids)!=len(slots)
        or ids.device!=seq.skin_code_ids.device):
        raise ValueError("RSS_VNEXT_STATIONARY_D_TOKEN_DOMAIN")
    labels=seq.skin_code_ids.detach().clone()
    labels[0,slots]=ids
    final=replace(seq,skin_code_ids=labels)
    final.validate(trainer.model.axis.config)
    # Validate actual base reconstruction, but never invent a quality
    # threshold or claim that this is hierarchical product reconstruction.
    error=float(result.reconstruction_loss.detach())
    replay=float(result.hard_decoder_replay_max_abs_error)
    if not isfinite(error) or error<0 or not isfinite(replay) or not 0<=replay<=1.e-5:
        raise ValueError("RSS_VNEXT_STATIONARY_D_CODEC_REPLAY")
    source=trainer.trusted_registry[batch.admission_key]
    asset=source.get("source_asset_sha256")
    if not _sha(asset):
        raise ValueError("RSS_VNEXT_STATIONARY_D_SOURCE_ASSET_REQUIRED")
    row={
        "schema":SCHEMA,
        "dataset_manifest_sha256":trainer.dataset_manifest_sha256,
        "source_qualification_key":batch.source_qualification_key,
        "source_asset_sha256":asset,
        "source_binding_sha256":batch.source_binding_sha256,
        "d_handoff_sha256":d_handoff_sha256,
        "d_step":trainer.step,
        "mira_codec_state_sha256":frozen_mira_codec_state_sha256_v6(trainer.model),
        # Distinguish frozen D feature authority from the codec itself.
        # E may change H/AXIS; this digest is evidence, not a promise that
        # the live E encoder would reproduce these labels.
        "d_frozen_upstream_state_sha256":trainer.frozen_upstream_state_sha256,
        "input_rig_sequence_sha256":axis_teacher_sequence_sha256_v6(seq),
        "teacher_sequence_sha256":axis_teacher_sequence_sha256_v6(final),
        "source_dense_weights_sha256":source_surface_tensor_sha256(batch.source_dense_weights),
        "d_mesh_address_sha256":result.mesh_address_digest,
        "d_admission_key":batch.admission_key,
        "structural_memory_sha256":source_surface_tensor_sha256(batch.structural_memory),
        "scene_triplanes_sha256":source_surface_tensor_sha256(batch.scene.scene_triplanes),
        "combined_generation_checkpoint_sha256":batch.scene.generating_checkpoint_sha256,
        "base_reconstruction_loss":error,
        "base_hard_replay_error":replay,
        "domain":result.source_codec_domain,
        "product_skin_qualified":False,
    }
    trainer._assert_frozen_state_identity()
    return final,row


def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def bind_stationary_d_fsq_registry_v1(*,axis_registry:Mapping,
                                     stationary_registry:Mapping,
                                     d_handoff_sha256:str,
                                     dataset_manifest_sha256:str,
                                     d_step:int,
                                     native_indexed_domain:bool=False)->dict:
    """Join independently admitted E AXIS rows with frozen D label receipts.

    Caller provides a trusted offline registry; this is a content/provenance
    check, not a signature or proof of independent source review.
    Do not overwrite E's independently qualified sequence/asset fields.
    """
    if not isinstance(axis_registry,Mapping) or not axis_registry or not isinstance(stationary_registry,Mapping):
        raise ValueError("RSS_VNEXT_STATIONARY_D_REGISTRY_REQUIRED")
    bound={}
    for key,axis in axis_registry.items():
        if not isinstance(axis,Mapping):
            raise ValueError("RSS_VNEXT_STATIONARY_D_AXIS_ROW")
        source_key=axis.get("source_qualification_key")
        fixed=stationary_registry.get(source_key)
        expected={
            "schema":SCHEMA,
            "dataset_manifest_sha256":dataset_manifest_sha256,
            "d_handoff_sha256":d_handoff_sha256,
            "d_step":d_step,
            "domain":("D_QUALIFIED_NATIVE_INDEXED_H_ONLY_BASE_CODEC" if native_indexed_domain
                      else "D_QUALIFIED_TOKEN_MESH_BASE_CODEC"),
            "product_skin_qualified":False,
        }
        same=("source_qualification_key","source_asset_sha256",
              "source_binding_sha256","teacher_sequence_sha256",
              "mira_codec_state_sha256","combined_generation_checkpoint_sha256")
        if (not isinstance(fixed,Mapping)
            or any(fixed.get(k)!=v for k,v in expected.items())
            or not isinstance(source_key,str) or not source_key
            or any(fixed.get(k)!=axis.get(k) for k in same)
            or any(not _sha(fixed.get(k)) for k in same if k!="source_qualification_key")
            or axis.get("dataset_manifest_sha256")!=dataset_manifest_sha256):
            raise ValueError("RSS_VNEXT_STATIONARY_D_AXIS_BINDING_DRIFT:"+str(key))
        bound[key]={**axis,"stationary_d_fsq_teacher":dict(fixed)}
    return bound


def preflight_stationary_d_cohort_v1(*,axis_registry,source_index,codec_state_sha256):
    """Check the exact sealed E TRAIN/VAL population against joined D receipts.

    The D export is derived from source truth; it is not itself source truth.
    The per-batch tensor and registry replay remains mandatory.
    """
    if not isinstance(axis_registry,Mapping) or not _sha(codec_state_sha256):
        raise ValueError("RSS_VNEXT_STATIONARY_D_COHORT_REGISTRY")
    eligible={
        asset.source_asset_sha256:asset
        for asset in source_index.values()
        if asset.split in ("TRAIN","VAL") and "SOURCE_AXIS_SEQUENCE" in asset.teacher_families
    }
    covered=set()
    for key,axis in axis_registry.items():
        if not isinstance(axis,Mapping):
            raise ValueError("RSS_VNEXT_STATIONARY_D_COHORT_ROW:"+str(key))
        asset_sha=axis.get("source_asset_sha256")
        asset=eligible.get(asset_sha)
        if asset is None:
            raise ValueError("RSS_VNEXT_STATIONARY_D_COHORT_UNDECLARED_SOURCE:"+str(key))
        fixed=axis.get("stationary_d_fsq_teacher")
        if (not isinstance(fixed,Mapping)
            or fixed.get("source_asset_sha256")!=asset_sha
            or fixed.get("source_split")!=asset.split
            or fixed.get("source_qualification_key")!=axis.get("source_qualification_key")
            or fixed.get("teacher_sequence_sha256")!=axis.get("teacher_sequence_sha256")
            or fixed.get("mira_codec_state_sha256")!=codec_state_sha256
            or axis.get("mira_codec_state_sha256")!=codec_state_sha256):
            raise ValueError("RSS_VNEXT_STATIONARY_D_COHORT_BINDING_DRIFT:"+asset.source_id)
        covered.add(asset_sha)
    missing=sorted(asset.source_id for sha,asset in eligible.items() if sha not in covered)
    if not eligible or missing:
        raise ValueError("RSS_VNEXT_STATIONARY_D_COHORT_COVERAGE:"+",".join(missing))
