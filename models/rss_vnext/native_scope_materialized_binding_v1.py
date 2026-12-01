from __future__ import annotations

"""Independent review -> sparse field training batch, no admission issuance."""
from collections.abc import Mapping
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
from .sparse_scope_field_training_v1 import load_materialized_scope_teacher_v1,SCHEMA
from .native_face_layer_truth_v1 import tensor_sha256_v1

REVIEW_SCHEMA="RealSaS.RSSvNext.NativeScopeMaterializedInputs.v1"
REPORT_SCHEMA="BUSTED.ScopedFieldTeacherMaterialization.v1"


def _hex(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def bind_materialized_scope_batch_v1(batch,*,directory,review_key,review_registry,
        admission_key,teacher_registry,manifest_sha256,native_receipt_sha256,
        source_asset_sha256,scene_sha256,decision_sha256,canonical_frame_sha256):
    """Join separately reviewed native scope report and live conditioning.

    A candidate report, even with numeric SDF, never grants authority.
    The caller supplies separately issued immutable review and field rows.
    """
    if not all(_hex(x) for x in (manifest_sha256,native_receipt_sha256,source_asset_sha256,
            scene_sha256,decision_sha256,canonical_frame_sha256)):
        raise ValueError("NATIVE_SCOPE_BIND_IDENTITY")
    if (batch.sparse_scope_source_teacher is not None or batch.component_udf_source_teacher is not None
        or (batch.seeded_tessa_source_teacher is not None
            and batch.seeded_tessa_source_teacher.source_asset_sha256!=source_asset_sha256)):

        raise ValueError("NATIVE_SCOPE_BIND_BATCH")
    row=review_registry.get(review_key)
    field=teacher_registry.get(admission_key)
    expected=dict(schema=REVIEW_SCHEMA,admission_status="QUALIFIED_NATIVE_SCOPE_MATERIALIZED_INPUTS",
        dataset_manifest_sha256=manifest_sha256,source_asset_sha256=source_asset_sha256,
        scene_sha256=scene_sha256,decision_sha256=decision_sha256,
        source_qualification_key=batch.source_qualification_key,native_receipt_sha256=native_receipt_sha256,
        canonical_frame_sha256=canonical_frame_sha256,source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,scope_partition_independently_verified=True,
        exact_udf_independently_verified=True,source_geometry_as_encoder_input=False)
    if (not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items())
        or not all(_hex(row.get(k)) for k in ("report_sha256","targets_archive_sha256","native_component_inventory_sha256"))
        or not isinstance(field,Mapping) or field.get("schema")!=SCHEMA
        or field.get("targets_archive_sha256")!=row["targets_archive_sha256"]
        or field.get("native_component_inventory_sha256")!=row["native_component_inventory_sha256"]
        or field.get("observed_rgba_sha256")!=tensor_sha256_v1(batch.rgba)):
        raise ValueError("NATIVE_SCOPE_BIND_REVIEW_REQUIRED")
    root=Path(directory).resolve()
    raw=(root/"REPORT.json").read_bytes()
    if sha256(raw).hexdigest()!=row["report_sha256"]:
        raise ValueError("NATIVE_SCOPE_BIND_REPORT_DRIFT")
    report=json.loads(raw)
    if (report.get("schema")!=REPORT_SCHEMA or report.get("native_receipt_sha256")!=native_receipt_sha256
        or report.get("source_asset_sha256")!=source_asset_sha256 or report.get("scene_sha256")!=scene_sha256
        or report.get("decision_sha256")!=decision_sha256 or report.get("targets_sha256")!=row["targets_archive_sha256"]
        or report.get("teacher_admission") is not False or report.get("model_batch_bound") is not False):
        raise ValueError("NATIVE_SCOPE_BIND_REPORT_DOMAIN")
    review=report["review"]
    transform=np.asarray(review["canonical_from_reference_yup"],dtype=np.float64)
    if transform.shape!=(4,4) or not np.isfinite(transform).all():
        raise ValueError("NATIVE_SCOPE_BIND_FRAME")
    # Same canonical transform identity as the rig/surface materialization.
    # Identical canonical-frame digest ABI to the P0 native-rig binder,
    # without importing the not-yet-migrated AXIS tokenizer implementation.
    frame_digest=sha256(json.dumps(transform.tolist(),separators=(",",":"),allow_nan=False).encode()).hexdigest()
    if frame_digest!=canonical_frame_sha256:
        raise ValueError("NATIVE_SCOPE_BIND_FRAME_DRIFT")
    teacher=load_materialized_scope_teacher_v1(root/"SCOPED_FIELD_TARGETS.npz",
        admission_key=admission_key,registry=teacher_registry,manifest_sha256=manifest_sha256,
        source_asset_sha256=source_asset_sha256,source_qualification_key=batch.source_qualification_key,
        source_binding_sha256=batch.product_source_binding_sha256,
        generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        tensor_digest=tensor_sha256_v1,device=batch.rgba.device)
    # The exact measured scope rows must also match the reviewed partition.
    # A reviewed report is not permission to swap topology labels in NPZ.
    ids=review.get("scope_ids")
    kinds=review.get("scope_kind")
    faces=review.get("native_face_ids")
    owners=review.get("face_scope_ids")
    if (not isinstance(ids,list) or not isinstance(kinds,list)
        or not isinstance(faces,list) or not isinstance(owners,list)
        or not faces or len(faces)!=len(owners) or len(set(faces))!=len(faces)
        or any(type(x) is not int or x<0 for x in faces)
        or set(owners)!=set(ids)
        or ids!=teacher.scope_ids.tolist() or kinds!=teacher.scope_kind.tolist()
        or review.get("inventory_complete") is not teacher.inventory_complete):
        raise ValueError("NATIVE_SCOPE_BIND_PARTITION_DRIFT")
    excluded=report.get("diagnostic_only_scope_ids",[])
    active=set(teacher.scope_ids[teacher.scope_rows.unique()].tolist())
    if (not isinstance(excluded,list) or any(type(i) is not int for i in excluded)
        or len(set(excluded))!=len(excluded)
        or excluded!=row.get("diagnostic_only_scope_ids",[])
        or set(excluded)!=set(ids)-active
        or (excluded and teacher.inventory_complete)
        or any(kinds[ids.index(i)]!=-1 for i in excluded)):
        raise ValueError("NATIVE_SCOPE_BIND_DIAGNOSTIC_EXCLUSION")
    if (teacher.inventory_complete!=row.get("independently_complete_inventory")
        or bool((teacher.scope_kind>=0).any())!=row.get("known_domain_labels_independently_verified")
        or bool(teacher.sdf_mask.any())!=row.get("signed_distance_independently_verified")):
        raise ValueError("NATIVE_SCOPE_BIND_MASK_AUTHORITY")
    return replace(batch,sparse_scope_source_teacher=teacher)
