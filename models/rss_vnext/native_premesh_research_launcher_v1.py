from __future__ import annotations

"""Research-only native mechanics arm from an authenticated stationary D handoff.

No E1/E2 M* success is required to ask whether H and pre-mesh AXIS can learn
native mechanics. No result of this launcher can complete a production E phase.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from .product_real_pilot_cohort_v1 import (
    RESEARCH_SCHEMA, RealPilotAssetV1, RealPilotCohortReceiptV1,
    qualify_real_pilot_cohort_v1,
)
from .product_real_pilot_execution_v1 import (
    PilotLedgerV1, requalify_pilot_ledger_artifacts_v1, _file_digest,
    run_source_qualified_pilot_updates_v1,
)
from .product_real_pilot_structural_launcher_v1 import (
    activate_real_pilot_e_training_mode_v1, select_busted_product_e_mode_v2,
)
from .product_seeded_phase_ownership_v1 import ProductSeededPhaseOwnerPolicyV1
from .product_multitask_curriculum_v1 import ProductSeededCurriculumV1
from .product_axis_mira_seeded_training_v1 import native_premesh_research_weights_v1
from .stationary_d_fsq_teacher_export_v1 import bind_stationary_d_fsq_registry_v1
from .training_engine import RSSvNextStructuralTrainer
from .unified_character_model import RSSvNextUnifiedCharacterModel

POLICY = "NATIVE_PREMESH_RESEARCH_FROM_STATIONARY_D_V1"


@dataclass(frozen=True)
class PreparedNativePreMeshResearchV1:
    trainer: RSSvNextStructuralTrainer
    cohort_sha256: str
    d_checkpoint_sha256: str
    stage: str
    policy: str = POLICY
    product_stage_completion_allowed: bool = False


def build_native_premesh_research_v1(
    *, model: RSSvNextUnifiedCharacterModel,
    cohort: RealPilotCohortReceiptV1,
    source_index: Mapping[str, RealPilotAssetV1],
    ledger: PilotLedgerV1,
    d_handoff_file: str | Path,
    source_trainer_kwargs: Mapping[str, Any],
    stationary_d_fsq_registry: Mapping[str, Mapping[str, object]],
    include_authored_pose: bool = False,
    structural_precision_mode: str = "FP32",
    joint_realization: bool = False,
    include_visual: bool = False,
) -> PreparedNativePreMeshResearchV1:
    """Independent training arm; identical actual D bytes, not a fake E ledger."""
    if (type(model) is not RSSvNextUnifiedCharacterModel
        or type(cohort) is not RealPilotCohortReceiptV1
        or cohort.schema != RESEARCH_SCHEMA or not cohort.source_evidence_bytes_verified
        or not isinstance(source_index, Mapping)
        or any(type(v) is not RealPilotAssetV1 or k != v.source_id for k,v in source_index.items())
        or qualify_real_pilot_cohort_v1(tuple(source_index.values()),schema=RESEARCH_SCHEMA).cohort_sha256 != cohort.cohort_sha256
        or not isinstance(source_trainer_kwargs,Mapping)
        or type(include_authored_pose) is not bool or type(joint_realization) is not bool
        or type(include_visual) is not bool):
        raise ValueError("RSS_VNEXT_PREMESH_RESEARCH_LAUNCH_NOT_ADMITTED")
    requalify_pilot_ledger_artifacts_v1(ledger,cohort=cohort)
    d_rows=[row for row in ledger.completed if row.stage=="D_EMBEDDED_MIRA_CODEC"]
    if len(d_rows)!=1:
        raise ValueError("RSS_VNEXT_PREMESH_RESEARCH_STATIONARY_D_REQUIRED")
    d=d_rows[0]
    source=Path(d_handoff_file).expanduser()
    if (source.is_symlink() or source.resolve()!=Path(d.output_checkpoint_path).expanduser().resolve()
        or _file_digest(source)!=d.output_checkpoint_sha256):
        raise ValueError("RSS_VNEXT_PREMESH_RESEARCH_D_BYTES_DRIFT")
    select_busted_product_e_mode_v2(model.cfg,True)
    # The native pose objective does not require a candidate posed surface.
    # E3 ownership is sufficient and no E4 curriculum completion is claimed.
    stage="AXIS_MIRA_MSTAR_BINDING"
    reserved={"dataset_manifest_sha256","training_profile","scene_conditioning_policy",
              "axis_training_policy","product_curriculum","product_seeded_owner_policy",
              "product_gradient_route_policy","structural_precision_mode","gradient_accumulation_steps",
              "managed_sampler_seed","research_native_premesh_cohort",
              "research_native_premesh_source_index","research_native_premesh_joint",
              "research_native_premesh_visual","phase_contract"}
    if reserved.intersection(source_trainer_kwargs):
        raise ValueError("RSS_VNEXT_PREMESH_RESEARCH_RESERVED_TRAINER_FIELD")
    configured=dict(source_trainer_kwargs)
    from .product_semantic_supervision_v1 import ProductSemanticWeightsV1
    visual={
        "product_semantic_weights":ProductSemanticWeightsV1(patch_axes=.5,surface_roles=1.) if include_visual else ProductSemanticWeightsV1(),
        "product_graphics_rgb_weight":1. if include_visual else 0.,
        "product_joint_ray_weight":1. if include_visual else 0.,
    }
    for key,value in visual.items():
        if configured.get(key,value)!=value:
            raise ValueError("RSS_VNEXT_NATIVE_FIRST_VISUAL_PROFILE_DRIFT:"+key)
        configured[key]=value
    if include_visual:
        required={"SOURCE_NATIVE_R3_SKIN","SOURCE_AXIS_SEQUENCE","SOURCE_COMPONENT_INVENTORY"}
        for split in ("TRAIN","VAL"):
            eligible=[x for x in source_index.values() if x.split==split and required.issubset(x.teacher_families)]
            for family in ("SOURCE_SLR","SOURCE_GRAPHICS"):
                if not any(family in x.teacher_families for x in eligible):
                    raise ValueError("RSS_VNEXT_NATIVE_FIRST_VISUAL_COHORT_COVERAGE:"+split+":"+family)
    weights,learning_rate=native_premesh_research_weights_v1(model.cfg,
        native_skin_registry=configured.get("trusted_native_skin_registry"),
        include_authored_pose=include_authored_pose)
    if configured.get("product_axis_mira_weights",weights)!=weights:
        raise ValueError("RSS_VNEXT_PREMESH_RESEARCH_OBJECTIVE_DRIFT")
    configured["product_axis_mira_weights"]=weights
    if configured.get("allow_sparse_qualified_source_batches",True) is not True:
        raise ValueError("RSS_VNEXT_PREMESH_RESEARCH_SPARSE_POLICY")
    configured["allow_sparse_qualified_source_batches"]=True
    configured["trusted_axis_teacher_registry"]=bind_stationary_d_fsq_registry_v1(
        axis_registry=configured.get("trusted_axis_teacher_registry"),
        stationary_registry=stationary_d_fsq_registry,
        native_indexed_domain=True,d_handoff_sha256=d.output_checkpoint_sha256,
        dataset_manifest_sha256=cohort.cohort_sha256,d_step=d.trained_steps,
    )
    owner=ProductSeededPhaseOwnerPolicyV1.standard(stage,adapt_spatial_decoder=True)
    owner.activate_before_optimizer_v1(model)
    activate_real_pilot_e_training_mode_v1(model)
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
        lr=float(learning_rate),betas=(.9,.999),weight_decay=.01)
    trainer=RSSvNextStructuralTrainer(
        model,optimizer,dataset_manifest_sha256=cohort.cohort_sha256,
        training_profile="PRODUCT_SEEDED_IRIS_TESSA_V1",
        scene_conditioning_policy="PRODUCT_GENERATED_SIX_VIEW",
        axis_training_policy="PRODUCT_MESH_MATCHED_REQUIRED",
        product_curriculum=ProductSeededCurriculumV1(stage),
        product_seeded_owner_policy=owner,
        structural_precision_mode=structural_precision_mode,
        research_native_premesh_cohort=cohort,
        research_native_premesh_source_index=source_index,
        research_native_premesh_joint=joint_realization,
        research_native_premesh_visual=include_visual,
        **configured,
    )
    imported=trainer.import_phase_handoff(
        source,expected_source_kind="MIRA_CODEC",
        expected_source_objective_policy_sha256=d.objective_policy_sha256,
        expected_source_optimizer_binding_sha256=d.optimizer_ownership_sha256,
    )
    if (imported.source_global_step!=d.trained_steps
        or imported.dataset_manifest_sha256!=cohort.cohort_sha256
        or trainer.global_step!=0 or optimizer.state):
        raise RuntimeError("RSS_VNEXT_PREMESH_RESEARCH_D_HANDOFF_DRIFT")
    from .stationary_d_fsq_teacher_export_v1 import preflight_stationary_d_cohort_v1
    from .training_engine import frozen_mira_codec_state_sha256_v6
    preflight_stationary_d_cohort_v1(axis_registry=trainer.trusted_axis_teacher_registry,
        source_index=source_index,codec_state_sha256=frozen_mira_codec_state_sha256_v6(model))
    return PreparedNativePreMeshResearchV1(trainer,cohort.cohort_sha256,
        d.output_checkpoint_sha256,stage,
        policy=(("NATIVE_FIRST_CONDITIONAL_REALIZATION_V1" if joint_realization else POLICY)
                +("_WITH_SOURCE_VISUAL" if include_visual else "")))


def run_native_premesh_research_v1(*,phase,cohort,source_index,staged_examples,max_steps):
    if (type(phase) is not PreparedNativePreMeshResearchV1
        or phase.product_stage_completion_allowed
        or phase.cohort_sha256!=cohort.cohort_sha256
        or cohort.schema!=RESEARCH_SCHEMA
        or not phase.trainer.research_native_premesh):
        raise ValueError("RSS_VNEXT_PREMESH_RESEARCH_EXECUTION_DOMAIN")
    return run_source_qualified_pilot_updates_v1(
        trainer=phase.trainer,staged_examples=staged_examples,
        source_index=source_index,cohort=cohort,max_steps=max_steps,
    )
