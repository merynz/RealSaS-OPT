from __future__ import annotations

"""Measured E execution exposure and E1 -> E2 qualification.

Reports are locally generated trainer evidence, not cryptographic remote
attestation or independent ProductProof. Recompute coverage from individual
asset/step rows, not caller-supplied aggregate counters.
"""
from dataclasses import asdict
from typing import Mapping
import math

SCHEMA="RealSaS.RSSvNext.E1MeasuredCurriculumEvidence.v1"
# Conservative initial pilot gates, not calibrated release quality metrics.
MIN_INDEXED_TRAIN_FRACTION=.90
MAX_VAL_REST_SURFACE=.05

def _finite(x):
    return type(x) in (int,float) and math.isfinite(x)

def measured_e_objectives_v1(result):
    """Only returned loss tensors count; configured weight != exposure."""
    import torch
    values={}
    def add(name,value):
        if value is None:
            return
        if not isinstance(value,torch.Tensor) or value.numel()!=1:
            raise ValueError("RSS_VNEXT_E_MEASURED_OBJECTIVE_NOT_SCALAR:"+name)
        x=float(value.detach().item())
        if not _finite(x):
            raise ValueError("RSS_VNEXT_E_MEASURED_OBJECTIVE_NONFINITE:"+name)
        values[name]=x
    for name in ("seeded_tessa_loss","component_udf_loss","graphics_source_rgb_loss",
                 "realsas_joint_slrm_loss","anchor_face_correspondence_loss",
                 "product_open_pin_vertex_loss","product_mstar_pose_raster_loss",
                 "product_native_layer_clearance_loss","product_native_control_intervention_loss"):
        add(name,getattr(result,name,None))
    for attr,prefix in (
        ("seeded_tessa_loss_parts","geometry."),
        ("component_udf_loss_parts","component."),
        ("product_axis_mira_parts","mechanics."),
        ("product_semantic_loss_parts","semantic."),
    ):
        for name,value in (getattr(result,attr,None) or {}).items():
            add(prefix+name,value)
    native=getattr(result,"product_native_r3_parts",None) or {}
    if "native_authored_pose" in native:
        add("mechanics.native_authored_pose",native["native_authored_pose"])
    return values

def qualify_e1_measured_rows_v1(*,source_index,train_rows,val_rows,trained_steps):
    if type(trained_steps) is not int or trained_steps<1 or len(train_rows)!=trained_steps:
        raise ValueError("RSS_VNEXT_E1_TRAIN_TRACE_INCOMPLETE")
    train_ids={k for k,v in source_index.items() if v.split=="TRAIN"}
    val_ids={k for k,v in source_index.items() if v.split=="VAL"}
    if not train_ids or not val_ids:
        raise ValueError("RSS_VNEXT_E1_SPLIT_EMPTY")
    visited=set();indexed=set();exposure={};recoveries=0
    def check(row,split):
        if not isinstance(row,Mapping) or type(row.get("source_id")) is not str:
            raise ValueError("RSS_VNEXT_E1_ROW_INVALID")
        asset=source_index.get(row["source_id"])
        if (asset is None or asset.split!=split
            or row.get("source_asset_sha256")!=asset.source_asset_sha256
            or type(row.get("indexed_mstar_loss_available")) is not bool
            or type(row.get("component_recovery_reason")) is not str
            or not _finite(row.get("total_loss"))
            or not isinstance(row.get("objectives"),dict)
            or not row["objectives"]
            or any(type(k) is not str or not _finite(v) for k,v in row["objectives"].items())
            or "component_udf_loss" not in row["objectives"]
            or row["indexed_mstar_loss_available"]!=("seeded_tessa_loss" in row["objectives"])
            or row["indexed_mstar_loss_available"]==bool(row["component_recovery_reason"])):
            raise ValueError("RSS_VNEXT_E1_ROW_SOURCE_OR_OBJECTIVE_DRIFT")
        return asset
    for step,row in enumerate(train_rows,1):
        asset=check(row,"TRAIN")
        if row.get("step")!=step or not _finite(row.get("gradient_norm")) or row["gradient_norm"]<0:
            raise ValueError("RSS_VNEXT_E1_TRAIN_STEP_OR_GRADIENT_DRIFT")
        visited.add(asset.source_id)
        if row["indexed_mstar_loss_available"]:
            indexed.add(asset.source_id)
        else:
            recoveries+=1
        for name in row["objectives"]:
            exposure.setdefault(name,set()).add(asset.source_id)
    if visited!=train_ids:
        raise ValueError("RSS_VNEXT_E1_TRAIN_SOURCE_COVERAGE_INCOMPLETE")
    if len(indexed)/len(train_ids)<MIN_INDEXED_TRAIN_FRACTION:
        raise ValueError("RSS_VNEXT_E1_INDEXED_TRAIN_COVERAGE_LOW")
    # Every declared complete component inventory must be consumed.
    if exposure.get("component_udf_loss",set())!=train_ids:
        raise ValueError("RSS_VNEXT_E1_COMPONENT_EXPOSURE_INCOMPLETE")
    if not exposure.get("component.signed_field"):
        raise ValueError("RSS_VNEXT_E1_SIGNED_FIELD_NOT_EXPOSED")
    seen=set();rest=[]
    for row in val_rows:
        asset=check(row,"VAL")
        x=row["objectives"].get("geometry.rest_surface")
        if (asset.source_id in seen or not row["indexed_mstar_loss_available"]
            or not _finite(x) or x<0 or x>MAX_VAL_REST_SURFACE):
            raise ValueError("RSS_VNEXT_E1_VAL_RECONSTRUCTION_GATE")
        seen.add(asset.source_id);rest.append(x)
    if seen!=val_ids:
        raise ValueError("RSS_VNEXT_E1_VAL_SOURCE_COVERAGE_INCOMPLETE")
    return {
        "train_unique_sources":len(visited),
        "train_indexed_unique_sources":len(indexed),
        "train_recovery_steps":recoveries,
        "objective_unique_source_counts":{k:len(v) for k,v in sorted(exposure.items())},
        "val_unique_sources":len(seen),
        "val_rest_surface_max":max(rest),
        "val_rest_surface_mean":sum(rest)/len(rest),
        "min_indexed_train_fraction":MIN_INDEXED_TRAIN_FRACTION,
        "max_val_rest_surface":MAX_VAL_REST_SURFACE,
    }

def requalify_e1_measured_validation_v1(validation,*,receipt,cohort):
    from .product_real_pilot_cohort_v1 import RealPilotAssetV1,qualify_real_pilot_cohort_v1
    ev=validation.get("measured_e1_execution")
    if (not isinstance(ev,dict) or ev.get("schema")!=SCHEMA
        or ev.get("output_checkpoint_sha256")!=receipt.output_checkpoint_sha256
        or ev.get("objective_policy_sha256")!=receipt.objective_policy_sha256
        or ev.get("trained_steps")!=receipt.trained_steps
        or receipt.trained_examples!=receipt.trained_steps
        or receipt.val_examples!=cohort.val_assets):
        raise ValueError("RSS_VNEXT_E1_MEASURED_VALIDATION_REQUIRED")
    try:
        assets=tuple(RealPilotAssetV1(**{
            **x,"teacher_families":tuple(x["teacher_families"]),
        }) for x in ev["source_manifest"])
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError("RSS_VNEXT_E1_MEASURED_MANIFEST_INVALID") from exc
    if qualify_real_pilot_cohort_v1(assets).cohort_sha256!=cohort.cohort_sha256:
        raise ValueError("RSS_VNEXT_E1_MEASURED_MANIFEST_DRIFT")
    index={x.source_id:x for x in assets}
    if any("SOURCE_COMPONENT_INVENTORY" not in x.teacher_families
           for x in assets if x.split in ("TRAIN","VAL")):
        raise ValueError("RSS_VNEXT_E1_COMPONENT_INVENTORY_COHORT_INCOMPLETE")
    stats=qualify_e1_measured_rows_v1(
        source_index=index,train_rows=ev.get("train_rows",()),
        val_rows=ev.get("val_rows",()),trained_steps=receipt.trained_steps,
    )
    if ev.get("statistics")!=stats:
        raise ValueError("RSS_VNEXT_E1_MEASURED_AGGREGATE_DRIFT")
    from .product_real_pilot_execution_v1 import _digest_json
    gradients=[(x["source_id"],x["step"],x["gradient_norm"]) for x in ev["train_rows"]]
    if _digest_json(gradients)!=receipt.audited_gradient_report_sha256:
        raise ValueError("RSS_VNEXT_E1_MEASURED_GRADIENT_TRACE_DRIFT")
    return stats
