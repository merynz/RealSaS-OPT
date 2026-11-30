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
    # A present scalar is not evidence if the source mask admitted zero
    # elements. The real result carries counters for these objective families.
    support={
        "seeded_tessa_loss":("seeded_tessa_sampled_source_point_count",),
        "component_udf_loss":("eligible_component_udf_source_components",),
        "graphics_source_rgb_loss":("eligible_graphics_source_rgb_queries",),
        "realsas_joint_slrm_loss":("eligible_realsas_joint_rays",),
        "anchor_face_correspondence_loss":("eligible_anchor_held_faces","eligible_anchor_holder_faces","eligible_anchor_negative_faces"),
        "product_open_pin_vertex_loss":("eligible_open_pin_vertex_labels",),
        "product_mstar_pose_raster_loss":("eligible_mstar_pose_raster_pixels",),
        "product_native_layer_clearance_loss":("eligible_native_layer_clearance_pose_pairs",),
        "product_native_control_intervention_loss":("eligible_native_control_intervention_vertices",),
        "semantic.patch":("eligible_semantic_patch_labels",),
        "semantic.roles":("eligible_surface_role_points",),
        "mechanics.axis":("eligible_axis_sequences",),
        "mechanics.posed":("eligible_axis_pose_count",),
    }
    def supported(name,value):
        if value is not None and name in support:
            counts=[getattr(result,k,None) for k in support[name]]
            if any(type(c) is not int or c<0 for c in counts) or not any(counts):
                raise ValueError("RSS_VNEXT_E_MEASURED_OBJECTIVE_NO_QUALIFIED_SUPPORT:"+name)
        add(name,value)
    for name in ("seeded_tessa_loss","component_udf_loss","graphics_source_rgb_loss",
                 "realsas_joint_slrm_loss","anchor_face_correspondence_loss",
                 "product_open_pin_vertex_loss","product_mstar_pose_raster_loss",
                 "product_native_layer_clearance_loss","product_native_control_intervention_loss"):
        supported(name,getattr(result,name,None))
    for attr,prefix in (
        ("seeded_tessa_loss_parts","geometry."),
        ("component_udf_loss_parts","component."),
        ("product_axis_mira_parts","mechanics."),
        ("product_semantic_loss_parts","semantic."),
    ):
        for name,value in (getattr(result,attr,None) or {}).items():
            if attr=="product_axis_mira_parts" and name in (
                "chain_skin","source_skin_kl","source_r3_skin","humanoid_aux_semantic",
                "humanoid_body_alignment","humanoid_aux_joint_owner","humanoid_aux_part_category",
            ) and value is not None:
                count=(getattr(result,"product_axis_mira_support",None) or {}).get(name)
                if type(count) is not int or count<=0:
                    raise ValueError("RSS_VNEXT_E_MEASURED_OBJECTIVE_NO_QUALIFIED_SUPPORT:"+prefix+name)
            supported(prefix+name,value)
    prefix=getattr(result,"native_axis_prefix_loss",None)
    prefix_parts=getattr(result,"native_axis_prefix_parts",None)
    if prefix is not None:
        if (not isinstance(prefix_parts,dict) or not prefix_parts
            or not {"token_kind","coordinate","pointer_a_logits","frame"}.issubset(prefix_parts)
            or "skin_code_logits" in prefix_parts
            or getattr(result,"axis_training_conditioning","")!="NATIVE_PREFIX_EXISTING_MESH_OPTIONAL_MEMORY"):
            raise ValueError("RSS_VNEXT_E_NATIVE_PREFIX_EVIDENCE_DRIFT")
        add("native_axis_prefix_loss",prefix)
        for key,value in prefix_parts.items():
            add("native_axis_prefix."+key,value)
    elif prefix_parts is not None:
        raise ValueError("RSS_VNEXT_E_NATIVE_PREFIX_EVIDENCE_DRIFT")
    early=getattr(result,"native_mira_independent_loss",None)
    early_parts=getattr(result,"native_mira_independent_parts",None)
    if early is not None:
        if (not isinstance(early_parts,dict)
            or type(early_parts.get("qualified_point_count")) is not int
            or early_parts["qualified_point_count"]<=0
            or "live_mstar_skin_observation" in early_parts):
            raise ValueError("RSS_VNEXT_E_NATIVE_MIRA_INDEPENDENT_EVIDENCE")
        add("native_mira_independent_loss",early)
        mode=early_parts.get("partial_code_replay",0)
        if type(mode) is not int or mode not in (0,1):
            raise ValueError("RSS_VNEXT_E_NATIVE_MIRA_CODE_POLICY_DRIFT")
        add("native_mira_partial_loss" if mode else "native_mira_stationary_loss",early)
        for key in ("kl","l1","chain_kl","probe_deformation","native_authored_pose","native_semantic"):
            if key in early_parts:
                add("native_mira_independent."+key,early_parts[key])
    elif early_parts is not None:
        raise ValueError("RSS_VNEXT_E_NATIVE_MIRA_INDEPENDENT_EVIDENCE")
    native=getattr(result,"product_native_r3_parts",None) or {}
    for key in ("native_authored_pose","native_semantic","native_component_part",
                "chain_kl","probe_deformation","live_mstar_observation_coverage",
                "live_mstar_skin_observation"):
        if key in native:
            counters={
                "native_authored_pose":("native_authored_pose_count","native_authored_pose_samples"),
                "native_semantic":("native_semantic_vertices",),
                "native_component_part":("native_component_count",),
                "chain_kl":("qualified_point_count",),
                "probe_deformation":("qualified_point_count",),
                "live_mstar_skin_observation":("qualified_point_count",),
            }.get(key,())
            if native[key] is not None and any(
                type(native.get(c)) is not int or native[c]<=0 for c in counters
            ):
                raise ValueError("RSS_VNEXT_E_MEASURED_OBJECTIVE_NO_QUALIFIED_SUPPORT:mechanics."+key)
            add("mechanics."+key,native[key])
    # QMAS diagnostics are coverage, not losses or source authorization.
    from .qualified_material_address_v1 import MaterialAddressStatusV1
    keys=["qmas_"+s.name.lower()+"_area_fraction" for s in MaterialAddressStatusV1]
    if any(key in native for key in keys):
        if not all(key in native and native[key] is not None for key in keys):
            raise ValueError("RSS_VNEXT_QMAS_MEASURED_PARTITION_MISSING")
        for key in keys:
            add("mechanics."+key,native[key])
        fractions=[values["mechanics."+key] for key in keys]
        coverage=values.get("mechanics.live_mstar_observation_coverage")
        if (any(not 0.<=x<=1.00001 for x in fractions)
            or abs(sum(fractions)-1.)>1.e-5 or coverage is None
            or abs(coverage-values["mechanics.qmas_inferred_local_area_fraction"])>1.e-5):
            raise ValueError("RSS_VNEXT_QMAS_MEASURED_PARTITION_DRIFT")
    return values

def measured_accumulation_size_v1(rows,trained_steps):
    if not rows or type(trained_steps) is not int or trained_steps<1:
        raise ValueError("RSS_VNEXT_E_ACCUMULATION_TRACE_INCOMPLETE")
    k=rows[0].get("accumulation_steps",1)
    if type(k) is not int or not 1<=k<=32 or len(rows)!=trained_steps*k:
        raise ValueError("RSS_VNEXT_E_ACCUMULATION_TRACE_INCOMPLETE")
    for i,row in enumerate(rows):
        if (row.get("step")!=i//k+1 or row.get("accumulation_steps",1)!=k
            or row.get("microbatch_index",1)!=i%k+1
            or (k>1 and (not _finite(row.get("optimizer_gradient_norm"))
                or row["optimizer_gradient_norm"]<0
                or row["optimizer_gradient_norm"]!=rows[i-i%k].get("optimizer_gradient_norm")))):
            raise ValueError("RSS_VNEXT_E_ACCUMULATION_TRACE_ORDER")
    return k

def measured_gradient_trace_v1(rows,*,later):
    if rows and rows[0].get("accumulation_steps",1)>1:
        return [(x["source_id"],x["step"],x["microbatch_index"],x["accumulation_steps"],
                 x["gradient_norm"],x["optimizer_gradient_norm"],x["gradient_owners"]) for x in rows]
    if later:
        return [(x["source_id"],x["step"],x["gradient_norm"],x["gradient_owners"]) for x in rows]
    return [(x["source_id"],x["step"],x["gradient_norm"]) for x in rows]

def qualify_e1_measured_rows_v1(*,source_index,train_rows,val_rows,trained_steps):
    if type(trained_steps) is not int or trained_steps<1 or not train_rows:
        raise ValueError("RSS_VNEXT_E1_TRAIN_TRACE_INCOMPLETE")
    k=measured_accumulation_size_v1(train_rows,trained_steps)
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
        if "SOURCE_SPARSE_COMPONENT_FIELDS" in getattr(asset,"teacher_families",()):
            if "component.existence" not in row["objectives"] or "component.field" not in row["objectives"]:
                raise ValueError("RSS_VNEXT_E_SPARSE_COMPONENT_EXPOSURE_REQUIRED")
            if split=="TRAIN" and "COMPONENT_CONTEXT_SEQUENCE" not in row.get("gradient_owners",()):
                raise ValueError("RSS_VNEXT_E_SPARSE_COMPONENT_GRADIENT_REQUIRED")
        return asset
    for row in train_rows:
        asset=check(row,"TRAIN")
        if not _finite(row.get("gradient_norm")) or row["gradient_norm"]<0:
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
        **({"accumulation_steps":k,"train_microbatch_count":len(train_rows)}
           if k>1 else {}),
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
        or receipt.trained_examples!=len(ev.get("train_rows",()))
        or receipt.val_examples!=cohort.val_assets):
        raise ValueError("RSS_VNEXT_E1_MEASURED_VALIDATION_REQUIRED")
    try:
        assets=tuple(RealPilotAssetV1(**{
            **x,"teacher_families":tuple(x["teacher_families"]),
        }) for x in ev["source_manifest"])
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError("RSS_VNEXT_E1_MEASURED_MANIFEST_INVALID") from exc
    if qualify_real_pilot_cohort_v1(assets,schema=cohort.schema).cohort_sha256!=cohort.cohort_sha256:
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
    gradients=measured_gradient_trace_v1(ev["train_rows"],later=False)
    if _digest_json(gradients)!=receipt.audited_gradient_report_sha256:
        raise ValueError("RSS_VNEXT_E1_MEASURED_GRADIENT_TRACE_DRIFT")
    return stats


# Stage-specific mappings. An inferred maximal chain probe is NOT independent
# SOURCE_CHAIN_PARTITION evidence. Keep these two objectives distinct.
LATER_SCHEMA="RealSaS.RSSvNext.ELaterMeasuredExecutionEvidence.v1"
VISUAL={
    "SOURCE_SLR":(("semantic.roles",),("semantic.patch",)),
    "SOURCE_GRAPHICS":(("graphics_source_rgb_loss",),("realsas_joint_slrm_loss",)),
}
MECHANICS={
    "SOURCE_AXIS_SEQUENCE":(("mechanics.axis",),),
    "SOURCE_SKIN":(("mechanics.skin",),),
    "SOURCE_NATIVE_R3_SKIN":(("mechanics.source_r3_skin",),),
    "SOURCE_NATIVE_R3_HUMANOID_SEMANTIC":(("mechanics.native_semantic",),),
    "HUMANOID_BODY_TEMPLATE":(("mechanics.humanoid_body_alignment",),),
    "HUMANOID_BODY_JOINTS":(("mechanics.humanoid_body_alignment",),),
    "HUMANOID_VERTEX_SEMANTICS":(("mechanics.humanoid_aux_semantic","mechanics.native_semantic"),),
    "HUMANOID_AUX_JOINT_LABELS":(("mechanics.humanoid_aux_joint_owner",),),
    "HUMANOID_MECHANICAL_PART_GRAPH":(("mechanics.humanoid_aux_part_category","mechanics.native_component_part"),),
    "SOURCE_CHAIN_PARTITION":(("mechanics.chain_skin",),),
}
POSE={
    "NATIVE_POSE":(("mechanics.posed","mechanics.native_authored_pose"),),
    "SOURCE_POSED_SURFACE":(("mechanics.posed",),),
    "SOURCE_NATIVE_AUTHORED_POSE":(("mechanics.native_authored_pose",),),
}
OPTIONAL_FINAL={
    "SOURCE_ANCHOR":(("anchor_face_correspondence_loss",),),
    "SOURCE_LAYER_CLEARANCE":(("product_native_layer_clearance_loss",),),
    "SOURCE_CONTROL_INTERVENTION":(("product_native_control_intervention_loss",),),
    "SOURCE_MSTAR_POSED_RASTER":(("product_mstar_pose_raster_loss",),),
    "SOURCE_PIN_SUPPORT":(("product_open_pin_vertex_loss",),),
}

def stage_exposure_requirements_v1(stage):
    if stage=="IRIS_GEOMETRY_SLR_GRAPHICS":
        return dict(VISUAL)
    if stage=="AXIS_MIRA_MSTAR_BINDING":
        return dict(MECHANICS)
    if stage=="SOURCE_POSED_CONSEQUENCE":
        return {**MECHANICS,**POSE}
    if stage=="FULL_SHARED_H_FINETUNE":
        return {**MECHANICS,**POSE,**VISUAL,**OPTIONAL_FINAL}
    raise ValueError("RSS_VNEXT_E_LATER_STAGE_INVALID")

def preflight_e_cohort_exposure_v1(*,stage,source_index,planned_optimizer_steps,accumulation_steps):
    """Reject impossible E exposure plans before the first optimizer update.

    Declared availability is not tensor/receipt validity. The execution and
    VAL courts still replay independent evidence. No split is reassigned.
    """
    from .humanoid_production_calibration_v1 import required_humanoid_cohort_truth_families_v1
    mandatory=required_humanoid_cohort_truth_families_v1(stage)
    if (type(planned_optimizer_steps) is not int or planned_optimizer_steps<1
        or type(accumulation_steps) is not int or not 1<=accumulation_steps<=32):
        raise ValueError("RSS_VNEXT_E_PREFLIGHT_STEP_POLICY")
    train_count=0
    availability={}
    for split in ("TRAIN","VAL"):
        assets=[v for v in source_index.values() if v.split==split]
        if not assets:
            raise ValueError("RSS_VNEXT_E_PREFLIGHT_SPLIT_EMPTY:"+split)
        if split=="TRAIN":
            train_count=len(assets)
        for asset in assets:
            families=set(asset.teacher_families)
            if "SOURCE_COMPONENT_INVENTORY" not in families:
                raise ValueError("RSS_VNEXT_E_PREFLIGHT_COMPONENT_INVENTORY:"+split+":"+asset.source_id)
            if stage in ("AXIS_MIRA_MSTAR_BINDING","SOURCE_POSED_CONSEQUENCE","FULL_SHARED_H_FINETUNE"):
                if ("SOURCE_NATIVE_R3_HUMANOID_SEMANTIC" in families
                    and "SOURCE_NATIVE_R3_SKIN" not in families):
                    raise ValueError("RSS_VNEXT_E_PREFLIGHT_NATIVE_SEMANTIC_REQUIRES_SKIN:"+split+":"+asset.source_id)
            if stage=="FULL_SHARED_H_FINETUNE":
                if ("SOURCE_PIN_SUPPORT" in families
                    and not {"SOURCE_ANCHOR","SOURCE_AXIS_SEQUENCE"}.issubset(families)):
                    raise ValueError("RSS_VNEXT_E_PREFLIGHT_PIN_REQUIRES_ANCHOR_AXIS:"+split+":"+asset.source_id)
                if "SOURCE_PIN_SUPPORT" in families and "SOURCE_OPEN_HEM" not in families:
                    raise ValueError("RSS_VNEXT_E_PREFLIGHT_PIN_REQUIRES_OPEN_HEM:"+split+":"+asset.source_id)
        available=set().union(*(set(v.teacher_families) for v in assets))
        availability[split]=available
        missing=sorted(mandatory-available)
        if missing:
            raise ValueError("RSS_VNEXT_E_PREFLIGHT_REQUIRED_FAMILY_SPLIT_EMPTY:"+split+":"+",".join(missing))
    # E5 optional objective coefficients are activated by TRAIN coverage.
    # A VAL-only family cannot satisfy the existing same-objective evaluator.
    if stage=="FULL_SHARED_H_FINETUNE":
        disabled=sorted(set(OPTIONAL_FINAL)&(availability["VAL"]-availability["TRAIN"]))
        if disabled:
            raise ValueError("RSS_VNEXT_E_PREFLIGHT_VAL_ONLY_DISABLED_FAMILY:"+",".join(disabled))
    if planned_optimizer_steps*accumulation_steps<train_count:
        raise ValueError("RSS_VNEXT_E_PREFLIGHT_TRAIN_EXPOSURE_BUDGET")


def qualify_later_e_measured_rows_v1(*,stage,source_index,train_rows,val_rows,trained_steps):
    # Reuse split/identity, finite objective, full TRAIN/VAL and normalized
    # geometry checks. Unlike E1, later stages forbid recovery completely.
    stats=qualify_e1_measured_rows_v1(source_index=source_index,
        train_rows=train_rows,val_rows=val_rows,trained_steps=trained_steps)
    if stats["train_recovery_steps"] or stats["train_indexed_unique_sources"]!=stats["train_unique_sources"]:
        raise ValueError("RSS_VNEXT_E_LATER_RECOVERY_FORBIDDEN")
    from .humanoid_production_calibration_v1 import required_humanoid_cohort_truth_families_v1
    mandatory=required_humanoid_cohort_truth_families_v1(stage)
    req=stage_exposure_requirements_v1(stage)
    exposed={}
    for split,rows in (("TRAIN",train_rows),("VAL",val_rows)):
        for family,groups in req.items():
            eligible={k for k,v in source_index.items()
                      if v.split==split and family in v.teacher_families}
            if not eligible:
                if family in mandatory:
                    raise ValueError("RSS_VNEXT_E_LATER_REQUIRED_FAMILY_SPLIT_EMPTY:"+split+":"+family)
                continue
            # Each independent target family declared for an asset must
            # actually appear in the objective, in at least one real step.
            observed={row["source_id"] for row in rows if row["source_id"] in eligible
                      and all(any(key in row["objectives"] for key in group) for group in groups)}
            if observed!=eligible:
                raise ValueError("RSS_VNEXT_E_LATER_FAMILY_EXPOSURE_INCOMPLETE:"+split+":"+family)
            exposed[split+":"+family]=len(observed)
    owners=set()
    for row in train_rows:
        labels=row.get("gradient_owners")
        if (type(labels) is not list or not labels
            or any(type(x) is not str or not x for x in labels)
            or len(set(labels))!=len(labels)
            or not {"IRIS","TESSA","COMPONENT_UDF"}.issubset(labels)):
            raise ValueError("RSS_VNEXT_E_LATER_GRADIENT_OWNER_TRACE")
        objectives=row["objectives"]
        for key,label in (
            ("component.signed_field","COMPONENT_SIGNED_FIELD"),
            ("mechanics.native_semantic","NATIVE_R3_SEMANTIC"),
            ("product_open_pin_vertex_loss","OPEN_PIN_VERTEX"),
            ("mechanics.axis","AXIS"),
            ("mechanics.source_r3_skin","MIRA"),
            ("mechanics.skin","MIRA"),
            ("graphics_source_rgb_loss","GRAPHICS"),
        ):
            if key in objectives and label not in labels:
                raise ValueError("RSS_VNEXT_E_LATER_GRADIENT_OWNER_MISSING:"+label)
        owners.update(labels)
    from .product_real_pilot_cohort_v1 import non_neural_evidence_coverage_v1
    stats.update(family_unique_source_counts=exposed,gradient_owners=sorted(owners),
                 non_neural_evidence_availability=non_neural_evidence_coverage_v1(source_index),
                 runtime_physics_qualified=False,
                 mechanics_quality_calibrated=False,
                 gate_scope="MEASURED_EXECUTION_EXPOSURE_AND_GEOMETRY_NOT_PRODUCT_QUALITY")
    return stats

def requalify_later_e_measured_validation_v1(validation,*,receipt,cohort):
    from .product_real_pilot_cohort_v1 import RealPilotAssetV1,qualify_real_pilot_cohort_v1
    from .product_real_pilot_execution_v1 import _digest_json
    ev=validation.get("measured_later_e_execution")
    if (not isinstance(ev,dict) or ev.get("schema")!=LATER_SCHEMA
        or ev.get("stage")!=receipt.stage[2:]
        or ev.get("output_checkpoint_sha256")!=receipt.output_checkpoint_sha256
        or ev.get("objective_policy_sha256")!=receipt.objective_policy_sha256
        or ev.get("trained_steps")!=receipt.trained_steps
        or receipt.trained_examples!=len(ev.get("train_rows",()))
        or receipt.val_examples!=cohort.val_assets):
        raise ValueError("RSS_VNEXT_E_LATER_MEASURED_VALIDATION_REQUIRED")
    try:
        assets=tuple(RealPilotAssetV1(**{**x,"teacher_families":tuple(x["teacher_families"])})
                     for x in ev["source_manifest"])
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError("RSS_VNEXT_E_LATER_MEASURED_MANIFEST_INVALID") from exc
    if qualify_real_pilot_cohort_v1(assets,schema=cohort.schema).cohort_sha256!=cohort.cohort_sha256:
        raise ValueError("RSS_VNEXT_E_LATER_MEASURED_MANIFEST_DRIFT")
    if any("SOURCE_COMPONENT_INVENTORY" not in x.teacher_families
           for x in assets if x.split in ("TRAIN","VAL")):
        raise ValueError("RSS_VNEXT_E_LATER_COMPONENT_INVENTORY_COHORT_INCOMPLETE")
    stats=qualify_later_e_measured_rows_v1(stage=ev["stage"],
        source_index={x.source_id:x for x in assets},
        train_rows=ev.get("train_rows",()),val_rows=ev.get("val_rows",()),
        trained_steps=receipt.trained_steps)
    if ev.get("statistics")!=stats:
        raise ValueError("RSS_VNEXT_E_LATER_MEASURED_AGGREGATE_DRIFT")
    gradients=measured_gradient_trace_v1(ev["train_rows"],later=True)
    if _digest_json(gradients)!=receipt.audited_gradient_report_sha256:
        raise ValueError("RSS_VNEXT_E_LATER_MEASURED_GRADIENT_TRACE_DRIFT")
    return stats
