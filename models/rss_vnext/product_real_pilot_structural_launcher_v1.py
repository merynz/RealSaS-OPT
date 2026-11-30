from __future__ import annotations

"""Live RSS.vNext E1–E5 structural phase launcher for a user-split pilot.

This binds the already built product-seeded trainer, curriculum, source-only
registries, same-H trainable-parameter ownership and exact weights-only
handoff into one ordered execution entry. Unlike a "plan" or a dataclass-only
gate, it constructs a REAL optimizer and a REAL structural trainer and can
execute source-qualified training batches through that trainer.

No source is selected/reassigned here. The caller supplies its own cohort,
manifest and independently authorized source receipts. No training runs at
module import or during launcher construction.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping
import math

import torch

from .product_real_pilot_resume_v1 import (
    PilotDEPhaseResumeIdentityV1,
    pilot_phase_plan_sha256_v1,
    read_pilot_de_resume_v1, write_pilot_de_resume_v1,
)
from .product_real_pilot_cohort_v1 import (
    RealPilotAssetV1, RealPilotCohortReceiptV1,
)
from .product_real_pilot_execution_v1 import (
    STAGES, PilotLedgerV1, RealPilotTrainingEnvelopeV1,
    run_source_qualified_pilot_updates_v1, _file_digest,
    requalify_pilot_ledger_artifacts_v1,
)
from .product_seeded_phase_ownership_v1 import (
    ProductSeededPhaseOwnerPolicyV1, PHASES,
)
from .product_multitask_curriculum_v1 import ProductSeededCurriculumV1
from .humanoid_production_calibration_v1 import (
    qualify_humanoid_production_e_launch_v1,
    select_humanoid_mode_from_checkpoint_v1,
)
from .product_multitask_gradient_control_v1 import (
    ProductMultitaskGradientPolicyV1, MODES,
)
from .unified_character_model import RSSvNextUnifiedCharacterModel
from .training_engine import RSSvNextStructuralTrainer

TRAINING_PROFILE = "PRODUCT_SEEDED_IRIS_TESSA_V1"
STAGE_KINDS = {"D_EMBEDDED_MIRA_CODEC":"MIRA_CODEC",
               **{stage:"STRUCTURAL" for stage in STAGES if stage.startswith("E_")}}


@dataclass(frozen=True)
class PilotStructuralEPhasePlanV1:
    stage:str
    planned_optimizer_steps:int
    learning_rate:float
    gradient_mode:str="WEIGHTED_SUM"
    gradient_projection_strength:float=0.5
    cagrad_conflict_aversion:float=0.5
    structural_precision_mode:str="FP32"
    gradient_accumulation_steps:int=1
    managed_sampler_seed:int|None=None

    def validate(self)->None:
        if (type(self.gradient_accumulation_steps) is not int
            or not 1<=self.gradient_accumulation_steps<=32
            or (self.gradient_accumulation_steps>1 and self.gradient_mode!="WEIGHTED_SUM")):
            raise ValueError("RSS_VNEXT_PILOT_E_ACCUMULATION_POLICY")
        if self.managed_sampler_seed is not None and (
            type(self.managed_sampler_seed) is not int or not 0<=self.managed_sampler_seed<2**63
        ):
            raise ValueError("RSS_VNEXT_MANAGED_E_SAMPLER_POLICY")
        from .structural_precision_policy_v1 import MODES as PRECISION_MODES
        if (
            type(self.structural_precision_mode) is not str
            or self.structural_precision_mode not in PRECISION_MODES
            or (self.structural_precision_mode!="FP32" and self.stage not in (
                "AXIS_MIRA_MSTAR_BINDING","SOURCE_POSED_CONSEQUENCE","FULL_SHARED_H_FINETUNE",
            ))
        ):
            raise ValueError("RSS_VNEXT_PILOT_E_PRECISION_POLICY")
        if (
            self.stage not in PHASES
            or type(self.planned_optimizer_steps) is not int
            or not 1 <= self.planned_optimizer_steps <= 10_000_000
            or type(self.learning_rate) not in (int,float)
            or not math.isfinite(self.learning_rate)
            or not 1e-8<=self.learning_rate<=1e-2
            or self.gradient_mode not in MODES
            or type(self.gradient_projection_strength) not in (int,float)
            or not math.isfinite(self.gradient_projection_strength)
            or not 0<=self.gradient_projection_strength<=1
            or type(self.cagrad_conflict_aversion) not in (int,float)
            or not math.isfinite(self.cagrad_conflict_aversion)
            or not 0<=self.cagrad_conflict_aversion<1
        ):
            raise ValueError("RSS_VNEXT_PILOT_E_PHASE_POLICY_INVALID")


@dataclass(frozen=True)
class PreparedPilotStructuralPhaseV1:
    stage:str
    plan:PilotStructuralEPhasePlanV1
    trainer:RSSvNextStructuralTrainer
    phase_owner_sha256:str
    initial_optimizer_binding_sha256:str
    incoming_handoff_model_sha256:str
    source_cohort_sha256:str
    verified_resume_step:int|None=None
    verified_resume_cursor:int=0
    humanoid_calibration_sha256:str|None=None


def activate_real_pilot_e_training_mode_v1(model:RSSvNextUnifiedCharacterModel)->None:
    """D's codec-first trainer uses model.eval; E MUST reactivate shared H.

    Vision and FSQ codec remain frozen/eval. The spatial decoder stays in
    deterministic eval mode even when its weights are explicitly trainable
    under the humanoid E3-E5 owner policy (eval does not disable autograd).
    Other active heads train in their selected E phase.
    """
    if not isinstance(model,torch.nn.Module):
        raise TypeError("RSS_VNEXT_PILOT_E_TRAIN_MODE_MODEL_REQUIRED")
    model.train()
    for module in (
        model.vision,
        model.mira.codec,
        model.mira.spatial_decoder,
    ):
        module.eval()
    if (
        not model.training or model.vision.training
        or model.mira.codec.training or model.mira.spatial_decoder.training
    ):
        raise RuntimeError("RSS_VNEXT_PILOT_E_FROZEN_EVAL_MODE_DRIFT")


def select_busted_product_e_mode_v2(config, requested:bool|None)->bool:
    """Production E uses V2 by default; old model only via explicit opt-out.

    This is invoked by the actual E launcher before the optimizer exists,
    not by an offline architecture-proposal module.
    """
    if requested is None:
        if config.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
            raise ValueError(
                "BUSTED_PRODUCT_E_DEFAULT_REQUIRES_HUMANOID_V2_CHECKPOINT"
            )
        requested=True
    enabled=select_humanoid_mode_from_checkpoint_v1(config,requested)
    if enabled and config.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
        from .busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2
        if config!=make_broad_humanoid_config_v2(config):
            raise ValueError("BUSTED_PRODUCT_E_V2_CHECKPOINT_ARCHITECTURE_DRIFT")
    return enabled


def build_real_pilot_structural_e_phase_v1(
    *,model:RSSvNextUnifiedCharacterModel,
    cohort:RealPilotCohortReceiptV1,
    ledger:PilotLedgerV1,
    plan:PilotStructuralEPhasePlanV1,
    prior_handoff_file:str|Path,
    source_trainer_kwargs:Mapping[str,Any],
    humanoid_v1:bool|None=None,
    stationary_d_fsq_registry:Mapping[str,Mapping[str,object]]|None=None,
    partial_native_mira_registry:Mapping[str,Mapping[str,object]]|None=None,
)->PreparedPilotStructuralPhaseV1:
    """Construct a REAL seeded structural trainer after exact phase handoff.

    Requires an already completed audited D or E stage with the actual
    weights-only handoff file as its ledger output. C/D architecture handoff
    remains a separate existing trainer implementation; neither is faked here.

    The source_trainer_kwargs are the *qualified caller-supplied* teacher
    registries, signed/Open layer policy, loss weights and source masks.
    No default teacher or synthetic placeholder is injected.
    """
    plan.validate()
    ledger.validate()
    if (
        type(model) is not RSSvNextUnifiedCharacterModel
        or not isinstance(source_trainer_kwargs,Mapping)
        or not cohort.source_evidence_bytes_verified
        or cohort.cohort_sha256!=ledger.cohort_sha256
        or ledger.next_stage!="E_"+plan.stage
        or not ledger.completed
    ):
        raise ValueError("RSS_VNEXT_PILOT_E_PHASE_LAUNCH_NOT_ADMITTED")
    requalify_pilot_ledger_artifacts_v1(ledger,cohort=cohort)
    prior=ledger.completed[-1]
    if prior.stage not in STAGE_KINDS:
        raise ValueError("RSS_VNEXT_PILOT_E_PHASE_PREVIOUS_STAGE_NOT_READY")
    prior.validate()
    # The only allowed handoff is the prior stage's sealed artifact, never
    # a differently sourced model whose tensors merely have same shapes.
    source=Path(prior_handoff_file).expanduser().resolve()
    expected=Path(prior.output_checkpoint_path).expanduser().resolve()
    if (
        source!=expected or source.is_symlink() or not source.is_file()
        or _file_digest(source)!=prior.output_checkpoint_sha256
    ):
        raise ValueError("RSS_VNEXT_PILOT_E_PHASE_HANDOFF_PATH_OR_BYTES_DRIFT")
    forbidden={
        "dataset_manifest_sha256","training_profile",
        "scene_conditioning_policy","axis_training_policy",
        "product_seeded_owner_policy","product_curriculum",
        "product_gradient_route_policy","structural_precision_mode","gradient_accumulation_steps","managed_sampler_seed",
    }
    if set(source_trainer_kwargs).intersection(forbidden):
        raise ValueError("RSS_VNEXT_PILOT_E_PHASE_RESERVED_TRAINER_FIELD")
    humanoid_v1=select_busted_product_e_mode_v2(model.cfg,humanoid_v1)
    if model.cfg.component_signed_field_enabled and (
        cohort.teacher_family_coverage_train.get("SOURCE_COMPONENT_INVENTORY",0)!=cohort.train_assets
    ):
        raise ValueError("RSS_VNEXT_PILOT_E_COMPLETE_COMPONENT_INVENTORY_REQUIRED")
    sparse_count=cohort.teacher_family_coverage_train.get("SOURCE_SPARSE_COMPONENT_FIELDS",0)
    if (model.cfg.component_context_sequence_enabled and sparse_count!=cohort.train_assets
        or not model.cfg.component_context_sequence_enabled and sparse_count):
        raise ValueError("RSS_VNEXT_PILOT_SPARSE_COMPONENT_ABI_COVERAGE")
    # In the humanoid product launch, merely declaring E3/E4/E5 does not
    # activate any TailorRig body/aux/skin loss. Pin the actual source
    # objective and checkpoint ABI HERE, before constructing the optimizer.
    # Preserve the original generic/legacy runner when explicitly unselected.
    configured=dict(source_trainer_kwargs)
    humanoid_profile=None
    if humanoid_v1:
        humanoid_profile,configured=qualify_humanoid_production_e_launch_v1(
            model_config=model.cfg,stage=plan.stage,
            source_trainer_kwargs=configured,
            train_teacher_coverage=cohort.teacher_family_coverage_train,
        )
        if configured.get("allow_sparse_qualified_source_batches",True) is not True:
            raise ValueError("BUSTED_HUMANOID_V1_SPARSE_SOURCE_POLICY_DRIFT")
        configured["allow_sparse_qualified_source_batches"]=True
        if plan.learning_rate!=humanoid_profile.learning_rate:
            raise ValueError("BUSTED_HUMANOID_V1_LEARNING_RATE_PROFILE_DRIFT")
    from .product_seeded_phase_ownership_v1 import ADAPTIVE_SPATIAL_STAGES
    # D learns a base decoder on the qualified source token mesh. E must
    # adapt that decoder to the actual seeded mechanics-H and hierarchy;
    # only the discrete FSQ encoder/codebook remains immutable.
    adapt_spatial=(
        humanoid_v1 and plan.stage in ADAPTIVE_SPATIAL_STAGES
        and model.cfg.skin_decoder_mode=="POINT_QUERY_CROSS_ATTENTION"
    )
    if humanoid_v1 and plan.stage in ADAPTIVE_SPATIAL_STAGES:
        from .stationary_d_fsq_teacher_export_v1 import bind_stationary_d_fsq_registry_v1
        d_rows=[row for row in ledger.completed if row.stage=="D_EMBEDDED_MIRA_CODEC"]
        if len(d_rows)!=1:
            raise ValueError("RSS_VNEXT_PILOT_E_STATIONARY_D_HANDOFF_REQUIRED")
        d=d_rows[0]
        configured["trusted_axis_teacher_registry"]=bind_stationary_d_fsq_registry_v1(
            axis_registry=configured.get("trusted_axis_teacher_registry"),
            stationary_registry=stationary_d_fsq_registry,
            native_indexed_domain=model.cfg.component_signed_field_enabled,
            d_handoff_sha256=d.output_checkpoint_sha256,
            dataset_manifest_sha256=cohort.cohort_sha256,d_step=d.trained_steps,
        )
    prefix_weight=configured.get("native_axis_prefix_weight",0.)
    if (type(prefix_weight) not in (int,float)
        or not math.isfinite(prefix_weight) or prefix_weight<0):
        raise ValueError("RSS_VNEXT_PILOT_NATIVE_PREFIX_WEIGHT")
    if prefix_weight>0:
        # The caller must supply the independently measured cohort coverage.
        # Do not auto-enable prefix training from mere registry presence.
        from .native_axis_prefix_objective_v1 import ADMISSION as PREFIX_ADMISSION
        from .product_seeded_phase_ownership_v1 import PREFIX_STAGES
        prefix_registry=configured.get("trusted_axis_teacher_registry")
        if (plan.stage not in PREFIX_STAGES
            or cohort.teacher_family_coverage_train.get("SOURCE_NATIVE_AXIS_PREFIX",0)!=cohort.train_assets
            or not isinstance(prefix_registry,Mapping)
            or not any(isinstance(row,Mapping) and row.get("admission_status")==PREFIX_ADMISSION
                       for row in prefix_registry.values())):
            raise ValueError("RSS_VNEXT_PILOT_NATIVE_PREFIX_COVERAGE_REQUIRED")
    native_weight=configured.get("native_mira_independent_weight",0.)
    if type(native_weight) not in (int,float) or not math.isfinite(native_weight) or native_weight<0:
        raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_WEIGHT")
    if partial_native_mira_registry and native_weight<=0:
        raise ValueError("RSS_VNEXT_PILOT_UNUSED_PARTIAL_MIRA_REGISTRY")
    if native_weight>0:
        from .native_mira_independent_objective_v1 import PARTIAL_SCHEMA,PARTIAL_CODE_POLICY
        from .stationary_d_fsq_teacher_export_v1 import SCHEMA as D_SCHEMA
        from .mira_embedded_codec_source_training_v1 import NATIVE_DOMAIN
        d_rows=[row for row in ledger.completed if row.stage=="D_EMBEDDED_MIRA_CODEC"]
        coverage=cohort.teacher_family_coverage_train.get("SOURCE_NATIVE_INDEPENDENT_MIRA",0)
        partial_coverage=cohort.teacher_family_coverage_train.get("SOURCE_NATIVE_PARTIAL_MIRA",0)
        if (prefix_weight<=0 or not model.cfg.component_signed_field_enabled
            or len(d_rows)!=1 or coverage+partial_coverage<=0
            or (coverage>0 and not isinstance(stationary_d_fsq_registry,Mapping))
            or (partial_coverage>0 and not isinstance(partial_native_mira_registry,Mapping))):
            raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_COVERAGE_REQUIRED")
        d=d_rows[0]
        registry=dict(configured.get("trusted_native_skin_registry") or {})
        rows={}
        for key,fixed in (stationary_d_fsq_registry or {}).items():
            if not isinstance(fixed,Mapping) or fixed.get("domain")!=NATIVE_DOMAIN:
                continue
            r3=registry.get(key+":native_r3",registry.get(key))
            if not isinstance(r3,Mapping):
                continue
            if (fixed.get("schema")!=D_SCHEMA or fixed.get("source_qualification_key")!=key
                or fixed.get("dataset_manifest_sha256")!=cohort.cohort_sha256
                or fixed.get("d_handoff_sha256")!=d.output_checkpoint_sha256
                or fixed.get("d_step")!=d.trained_steps
                or fixed.get("source_asset_sha256")!=r3.get("source_asset_sha256")
                or fixed.get("teacher_sequence_sha256")!=r3.get("axis_teacher_sequence_sha256")):
                raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_D_LINEAGE_DRIFT")
            rows[key+":native_independent_d"]=dict(fixed)
        if len(rows)<coverage or set(rows).intersection(registry):
            raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_D_REGISTRY_COVERAGE")
        partial_rows={}
        for key,policy in (partial_native_mira_registry or {}).items():
            r3=registry.get(key+":native_r3",registry.get(key))
            if (not isinstance(key,str) or not key or not isinstance(policy,Mapping)
                or not isinstance(r3,Mapping) or key+":native_independent_d" in rows
                or policy.get("schema")!=PARTIAL_SCHEMA
                or policy.get("code_policy")!=PARTIAL_CODE_POLICY
                or policy.get("source_qualification_key")!=key
                or policy.get("dataset_manifest_sha256")!=cohort.cohort_sha256
                or policy.get("d_handoff_sha256")!=d.output_checkpoint_sha256
                or policy.get("d_step")!=d.trained_steps
                or policy.get("source_asset_sha256")!=r3.get("source_asset_sha256")
                or policy.get("input_rig_sequence_sha256")!=r3.get("axis_teacher_sequence_sha256")
                or policy.get("native_r3_teacher_receipt_sha256")!=r3.get("teacher_receipt_sha256")
                or r3.get("native_skin_coverage_policy")!="QUALIFIED_VERTEX_AND_TRIANGLE_MASK_V1"
                or policy.get("stationary_source_codes_qualified") is not False
                or policy.get("product_skin_qualified") is not False):
                raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_PARTIAL_LINEAGE_DRIFT")
            partial_rows[key+":native_independent_partial"]=dict(policy)
        if len(partial_rows)<partial_coverage or set(partial_rows).intersection(registry):
            raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_PARTIAL_REGISTRY_COVERAGE")
        if any(k.endswith((":native_independent_d",":native_independent_partial")) for k in registry):
            raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_RESERVED_REGISTRY_KEYS")
        configured["trusted_native_skin_registry"]={**registry,**rows,**partial_rows}
    from .surface_base_color_phase_v1 import BaseColorPhaseV1
    appearance=BaseColorPhaseV1(stage="E_STRUCTURAL",manifest_sha256=cohort.cohort_sha256,
        weight=configured.get("native_base_color_weight",0.),
        registry=configured.get("trusted_native_base_color_registry"))
    if appearance.enabled and (plan.gradient_mode!="WEIGHTED_SUM"
        or not model.cfg.surface_base_color_enabled or model.graphics_base_color is None):
        raise ValueError("RSS_VNEXT_PILOT_E_BASE_COLOR_WEIGHTED_SUM_POLICY")
    owner=ProductSeededPhaseOwnerPolicyV1.standard(
        plan.stage,adapt_spatial_decoder=bool(adapt_spatial),
        native_axis_prefix=prefix_weight>0,native_mira=native_weight>0,
        base_color_enabled=appearance.enabled,
    )
    from .structural_precision_policy_v1 import validate_structural_precision_v1
    validate_structural_precision_v1(plan.structural_precision_mode,model)
    owner.activate_before_optimizer_v1(model)
    activate_real_pilot_e_training_mode_v1(model)
    optimizer=torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(plan.learning_rate),betas=(.9,.999),
        weight_decay=.01,
    )
    binding=owner.assert_qualified_optimizer(model,optimizer)
    grad_policy=ProductMultitaskGradientPolicyV1(
        mode=plan.gradient_mode,
        projection_strength=plan.gradient_projection_strength,
        cagrad_conflict_aversion=plan.cagrad_conflict_aversion,
    )
    grad_policy.validate()
    trainer=RSSvNextStructuralTrainer(
        model,optimizer,
        dataset_manifest_sha256=cohort.cohort_sha256,
        training_profile=TRAINING_PROFILE,
        scene_conditioning_policy="PRODUCT_GENERATED_SIX_VIEW",
        axis_training_policy="PRODUCT_MESH_MATCHED_REQUIRED",
        product_seeded_owner_policy=owner,
        product_curriculum=ProductSeededCurriculumV1(plan.stage),
        product_gradient_route_policy=grad_policy,
        structural_precision_mode=plan.structural_precision_mode,
        gradient_accumulation_steps=plan.gradient_accumulation_steps,
        managed_sampler_seed=plan.managed_sampler_seed,
        **configured,
    )
    imported=trainer.import_phase_handoff(
        source,
        expected_source_kind=STAGE_KINDS[prior.stage],
        expected_source_objective_policy_sha256=prior.objective_policy_sha256,
        expected_source_optimizer_binding_sha256=prior.optimizer_ownership_sha256,
    )
    if (
        imported.source_global_step!=prior.trained_steps
        or imported.dataset_manifest_sha256!=cohort.cohort_sha256
        or trainer.global_step!=0
        or optimizer.state
    ):
        raise RuntimeError("RSS_VNEXT_PILOT_E_PHASE_HANDOFF_RESTART_DRIFT")
    return PreparedPilotStructuralPhaseV1(
        stage=plan.stage,plan=plan,trainer=trainer,
        phase_owner_sha256=owner.digest,
        initial_optimizer_binding_sha256=binding,
        incoming_handoff_model_sha256=imported.model_state_sha256,
        source_cohort_sha256=cohort.cohort_sha256,
        humanoid_calibration_sha256=(
            None if humanoid_profile is None
            else humanoid_profile.policy_sha256
        ),
    )


def _structural_pilot_resume_identity_v1(
    phase:PreparedPilotStructuralPhaseV1,
)->PilotDEPhaseResumeIdentityV1:
    return PilotDEPhaseResumeIdentityV1(
        stage="E_"+phase.stage,
        cohort_sha256=phase.source_cohort_sha256,
        plan_sha256=pilot_phase_plan_sha256_v1(phase.plan),
        incoming_model_state_sha256=phase.incoming_handoff_model_sha256,
        optimizer_binding_sha256=phase.initial_optimizer_binding_sha256,
        objective_policy_sha256=phase.trainer.objective_policy_sha256,
    )


def save_real_pilot_structural_e_resume_v1(
    phase:PreparedPilotStructuralPhaseV1,
    *,checkpoint_path:str|Path,sampler_cursor:int,
)->Path:
    """Save real E optimizer+model+RNG and bind phase plan/source receipt."""
    current=phase.trainer.global_step
    if not 0<=current<=phase.plan.planned_optimizer_steps:
        raise RuntimeError("RSS_VNEXT_PILOT_E_RESUME_PROGRESS_INVALID")
    identity=_structural_pilot_resume_identity_v1(phase)
    identity.validate()
    phase.trainer.save_checkpoint(checkpoint_path,sampler_cursor=sampler_cursor)
    return write_pilot_de_resume_v1(
        checkpoint_path,identity=identity,step=current,
        sampler_cursor=sampler_cursor,
    )


def load_real_pilot_structural_e_resume_v1(
    phase:PreparedPilotStructuralPhaseV1,
    *,checkpoint_path:str|Path,
)->PreparedPilotStructuralPhaseV1:
    """Do not import E AdamW moments until lineage, stage and plan match."""
    if phase.trainer.global_step!=0 or phase.trainer.optimizer.state:
        raise RuntimeError("RSS_VNEXT_PILOT_E_RESUME_DESTINATION_NOT_FRESH")
    expected,cursor=read_pilot_de_resume_v1(
        checkpoint_path,identity=_structural_pilot_resume_identity_v1(phase),
        max_steps=phase.plan.planned_optimizer_steps,
    )
    restored_cursor=phase.trainer.load_checkpoint(checkpoint_path)
    if phase.trainer.global_step!=expected or restored_cursor!=cursor:
        raise RuntimeError("RSS_VNEXT_PILOT_E_RESUME_STEP_OR_CURSOR_DRIFT")
    return replace(
        phase,verified_resume_step=expected,verified_resume_cursor=cursor,
    )


def export_real_pilot_structural_e_handoff_v1(
    phase:PreparedPilotStructuralPhaseV1, *,path:str|Path,
):
    """No partial E1..E5 checkpoint may seed the next E stage."""
    if phase.trainer.global_step!=phase.plan.planned_optimizer_steps:
        raise RuntimeError("RSS_VNEXT_PILOT_E_UNFINISHED_PHASE_HANDOFF")
    phase.trainer._assert_accumulation_boundary_v1()
    if phase.plan.managed_sampler_seed is not None:
        from .structural_resume_state_v1 import validate_managed_progress_v1
        validate_managed_progress_v1(phase.trainer.managed_progress,
            seed=phase.plan.managed_sampler_seed,step=phase.trainer.global_step,
            k=phase.plan.gradient_accumulation_steps,
            cursor=phase.trainer.global_step*phase.plan.gradient_accumulation_steps)
    return phase.trainer.export_phase_handoff(path,target_kind="STRUCTURAL")


def preflight_sparse_component_population_v1(*,enabled,registry,source_index,cohort_sha256):
    """Exact TRAIN/VAL population for the context ABI, not teacher admission.

    Full E curriculum still requires complete qualified component inventory.
    Partial field-only teachers are allowed in standalone/E1 recovery,
    but cannot be declared complete here. Actual tensors are replayed by
    the trainer; a registry row alone does not qualify geometry.
    """
    from .sparse_scope_field_training_v1 import SCHEMA
    assets=[a for a in source_index.values() if a.split in ("TRAIN","VAL")]
    selected=[a for a in assets if "SOURCE_SPARSE_COMPONENT_FIELDS" in a.teacher_families]
    if not enabled:
        if selected:
            raise ValueError("RSS_VNEXT_PILOT_SPARSE_COMPONENT_ABI_COVERAGE")
        return
    if (not assets or len(selected)!=len(assets)
        or any("SOURCE_COMPONENT_INVENTORY" not in a.teacher_families for a in assets)):
        raise ValueError("RSS_VNEXT_PILOT_SPARSE_COMPONENT_ABI_COVERAGE")
    expected={a.source_asset_sha256 for a in assets}
    if (not isinstance(registry,Mapping) or len(registry)!=len(expected)
        or len(expected)!=len(assets)):
        raise ValueError("RSS_VNEXT_PILOT_SPARSE_COMPONENT_POPULATION")
    seen=set()
    for row in registry.values():
        if (not isinstance(row,Mapping)
            or row.get("schema")!=SCHEMA
            or row.get("admission_status")!="QUALIFIED_SPARSE_GEOMETRIC_SCOPE_FIELDS"
            or row.get("dataset_manifest_sha256")!=cohort_sha256
            or row.get("source_asset_sha256") not in expected
            or row.get("source_asset_sha256") in seen
            or row.get("independently_complete_inventory") is not True
            or row.get("geometric_scope_addresses_independently_verified") is not True
            or row.get("exact_udf_independently_verified") is not True
            or row.get("known_domain_labels_independently_verified") is not True
            or row.get("source_geometry_as_encoder_input") is not False):
            raise ValueError("RSS_VNEXT_PILOT_SPARSE_COMPONENT_POPULATION")
        seen.add(row["source_asset_sha256"])
    if seen!=expected:
        raise ValueError("RSS_VNEXT_PILOT_SPARSE_COMPONENT_POPULATION")


def _preflight_e_input_population_v1(phase,source_index):
    """Necessary source/registry coverage, without executing a model forward."""
    if not phase.trainer.model.cfg.component_signed_field_enabled:
        return
    preflight_sparse_component_population_v1(
        enabled=phase.trainer.model.cfg.component_context_sequence_enabled,
        registry=phase.trainer.trusted_component_udf_registry,source_index=source_index,
        cohort_sha256=phase.source_cohort_sha256)
    from .product_e_execution_evidence_v1 import preflight_e_cohort_exposure_v1
    preflight_e_cohort_exposure_v1(stage=phase.stage,source_index=source_index,
        planned_optimizer_steps=phase.plan.planned_optimizer_steps,
        accumulation_steps=phase.plan.gradient_accumulation_steps)
    if phase.trainer.native_mira_independent_weight>0:
        from .training_engine import frozen_mira_codec_state_sha256_v6
        codec=frozen_mira_codec_state_sha256_v6(phase.trainer.model)
        total=0
        for family,suffix in (("SOURCE_NATIVE_INDEPENDENT_MIRA",":native_independent_d"),
                              ("SOURCE_NATIVE_PARTIAL_MIRA",":native_independent_partial")):
            expected={a.source_asset_sha256 for a in source_index.values()
                      if a.split in ("TRAIN","VAL") and family in a.teacher_families}
            rows=[r for k,r in phase.trainer.trusted_native_skin_registry.items()
                  if k.endswith(suffix)]
            total+=len(rows)
            if ({r.get("source_asset_sha256") for r in rows}!=expected
                or len(rows)!=len(expected) or any(r.get("mira_codec_state_sha256")!=codec for r in rows)):
                raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_POPULATION_DRIFT:"+family)
        if not total:
            raise ValueError("RSS_VNEXT_PILOT_NATIVE_MIRA_POPULATION_DRIFT")
    from .product_seeded_phase_ownership_v1 import ADAPTIVE_SPATIAL_STAGES
    if phase.stage in ADAPTIVE_SPATIAL_STAGES:
        from .stationary_d_fsq_teacher_export_v1 import preflight_stationary_d_cohort_v1
        from .training_engine import frozen_mira_codec_state_sha256_v6
        preflight_stationary_d_cohort_v1(
            axis_registry=phase.trainer.trusted_axis_teacher_registry,
            source_index=source_index,
            codec_state_sha256=frozen_mira_codec_state_sha256_v6(phase.trainer.model),
        )


def evaluate_real_pilot_structural_validation_v1(
    phase:PreparedPilotStructuralPhaseV1,*,examples:Iterable[RealPilotTrainingEnvelopeV1],
    source_index:Mapping[str,RealPilotAssetV1],cohort:RealPilotCohortReceiptV1,
    train_rows:list[dict],handoff_path:str|Path,
)->dict:
    """Evaluate final E weights on every sealed VAL asset, no optimizer.

    Teacher-conditioned objective evidence is not free-running inference
    quality. Caller retains the full TRAIN trace across resumes.
    """
    from dataclasses import asdict
    from .product_real_pilot_cohort_v1 import qualify_real_pilot_cohort_v1
    from .product_real_pilot_execution_v1 import _digest_json
    from .training_phase_handoff_v1 import _model_state_digest
    from .product_e_execution_evidence_v1 import (
        SCHEMA,LATER_SCHEMA,measured_e_objectives_v1,
        qualify_e1_measured_rows_v1,qualify_later_e_measured_rows_v1,
        measured_gradient_trace_v1,measured_accumulation_size_v1,
    )
    t=phase.trainer
    if (phase.stage not in PHASES
        or not t.model.cfg.component_signed_field_enabled
        or t.global_step!=phase.plan.planned_optimizer_steps
        or not cohort.source_evidence_bytes_verified
        or phase.source_cohort_sha256!=cohort.cohort_sha256
        or any(type(x) is not RealPilotAssetV1 or k!=x.source_id for k,x in source_index.items())
        or qualify_real_pilot_cohort_v1(tuple(source_index.values()),schema=cohort.schema).cohort_sha256!=cohort.cohort_sha256
        or any("SOURCE_COMPONENT_INVENTORY" not in x.teacher_families
               for x in source_index.values() if x.split in ("TRAIN","VAL"))):
        raise ValueError("RSS_VNEXT_E1_VALIDATION_NOT_ADMITTED")
    _preflight_e_input_population_v1(phase,source_index)
    if phase.plan.managed_sampler_seed is not None:
        from .structural_resume_state_v1 import validate_managed_progress_v1,verify_managed_source_prefix_v1
        validate_managed_progress_v1(t.managed_progress,seed=phase.plan.managed_sampler_seed,
            step=t.global_step,k=phase.plan.gradient_accumulation_steps,
            cursor=t.global_step*phase.plan.gradient_accumulation_steps)
        if train_rows!=t.managed_progress["rows"]:
            raise ValueError("RSS_VNEXT_MANAGED_E_VALIDATION_TRACE_DRIFT")
        verify_managed_source_prefix_v1(train_rows,source_index,seed=phase.plan.managed_sampler_seed)
    digest=_file_digest(handoff_path)
    state_sha=_model_state_digest(dict(t.model.state_dict()))
    payload=torch.load(handoff_path,map_location="cpu",weights_only=True)
    rec=payload["receipt"]
    if (rec.get("model_state_sha256")!=state_sha
        or _model_state_digest(payload["model"])!=state_sha
        or rec.get("source_kind")!="STRUCTURAL"
        or rec.get("source_global_step")!=t.global_step
        or rec.get("dataset_manifest_sha256")!=cohort.cohort_sha256
        or rec.get("source_objective_policy_sha256")!=t.objective_policy_sha256):
        raise ValueError("RSS_VNEXT_E1_VALIDATION_HANDOFF_DRIFT")
    del payload
    modes=[(m,m.training) for m in t.model.modules()]
    devices=sorted({p.device.index for p in t.model.parameters() if p.is_cuda})
    rows=[]
    seen=set()
    try:
        t.model.eval()
        with torch.random.fork_rng(devices=devices),torch.no_grad():
            for env in examples:
                if type(env) is not RealPilotTrainingEnvelopeV1:
                    raise ValueError("RSS_VNEXT_E1_VALIDATION_ENVELOPE")
                item=source_index.get(env.source_id)
                if (item is None or item.split!="VAL" or item.source_id in seen
                    or item.source_asset_sha256!=env.source_asset_sha256
                    or env.batch.flexicubes_high_resolution_training):
                    raise ValueError("RSS_VNEXT_E1_VALIDATION_SOURCE_OR_RESOLUTION")
                t.assert_pilot_batch_source_asset_v1(env.batch,item.source_asset_sha256)
                # Any extraction failure aborts evaluation; never count
                # field-only recovery as a successful indexed VAL mesh.
                result=t.validation_objective_v1(env.batch)
                seen.add(item.source_id)
                rows.append(dict(source_id=item.source_id,source_asset_sha256=item.source_asset_sha256,
                    total_loss=float(result.total_loss.detach().item()),
                    objectives=measured_e_objectives_v1(result),
                    indexed_mstar_loss_available=result.seeded_tessa_loss is not None,
                    component_recovery_reason=result.component_recovery_reason))
    finally:
        for module,mode in modes:
            module.training=mode
    if (_model_state_digest(dict(t.model.state_dict()))!=state_sha
        or _file_digest(handoff_path)!=digest or t.global_step!=phase.plan.planned_optimizer_steps):
        raise RuntimeError("RSS_VNEXT_E1_VALIDATION_MUTATED_TRAINING_STATE")
    kwargs=dict(source_index=source_index,train_rows=train_rows,val_rows=rows,
                trained_steps=t.global_step)
    early=phase.stage=="MSTAR_GEOMETRY_BOOTSTRAP"
    if measured_accumulation_size_v1(train_rows,t.global_step)!=phase.plan.gradient_accumulation_steps:
        raise ValueError("RSS_VNEXT_E_VALIDATION_ACCUMULATION_PLAN_DRIFT")
    if early:
        stats=qualify_e1_measured_rows_v1(**kwargs)
        gradients=measured_gradient_trace_v1(train_rows,later=False)
    else:
        stats=qualify_later_e_measured_rows_v1(stage=phase.stage,**kwargs)
        gradients=measured_gradient_trace_v1(train_rows,later=True)
    evidence=dict(schema=SCHEMA if early else LATER_SCHEMA,output_checkpoint_sha256=digest,
        objective_policy_sha256=t.objective_policy_sha256,trained_steps=t.global_step,
        source_manifest=[asdict(x) for x in sorted(source_index.values(),key=lambda x:x.source_id)],
        train_rows=train_rows,val_rows=rows,statistics=stats)
    if not early:
        evidence["stage"]=phase.stage
    return dict(stage="E_"+phase.stage,cohort_sha256=cohort.cohort_sha256,
        status="PASS",evaluation_split="VAL",val_examples=len(rows),
        gradient_audit_sha256=_digest_json(gradients),
        **{"measured_e1_execution" if early else "measured_later_e_execution":evidence})


def evaluate_real_pilot_e1_validation_v1(phase,**kwargs):
    if phase.stage!="MSTAR_GEOMETRY_BOOTSTRAP":
        raise ValueError("RSS_VNEXT_E1_VALIDATION_WRONG_STAGE")
    return evaluate_real_pilot_structural_validation_v1(phase,**kwargs)


def execute_real_pilot_structural_e_phase_v1(
    phase:PreparedPilotStructuralPhaseV1,*,
    examples:Iterable[RealPilotTrainingEnvelopeV1],
    source_index:Mapping[str,RealPilotAssetV1],
    cohort:RealPilotCohortReceiptV1,
    resume_sampler_cursor:int|None=None,
)->list[dict[str,object]]:
    """Runs actual PyTorch optimizer steps, but ONLY on user's TRAIN split."""
    if phase.plan.managed_sampler_seed is not None:
        raise ValueError("RSS_VNEXT_MANAGED_E_USE_MANAGED_EXECUTOR")
    current=phase.trainer.global_step
    if (
        phase.source_cohort_sha256!=cohort.cohort_sha256
        or not 0<=current<phase.plan.planned_optimizer_steps
        or (current>0 and (
            phase.verified_resume_step!=current
            or type(resume_sampler_cursor) is not int
            or resume_sampler_cursor!=phase.verified_resume_cursor
        ))
        or (current==0 and resume_sampler_cursor not in (None,0))
    ):
        raise ValueError("RSS_VNEXT_PILOT_E_STAGE_RESUME_EXPECTS_CHECKPOINT")
    _preflight_e_input_population_v1(phase,source_index)
    outcome=run_source_qualified_pilot_updates_v1(
        trainer=phase.trainer,staged_examples=examples,
        source_index=source_index,cohort=cohort,
        max_steps=phase.plan.planned_optimizer_steps-current,
    )
    if phase.trainer.global_step!=phase.plan.planned_optimizer_steps:
        raise RuntimeError("RSS_VNEXT_PILOT_E_STAGE_OPTIMIZER_STEP_DRIFT")
    return outcome


def execute_managed_real_pilot_structural_e_v1(
    phase:PreparedPilotStructuralPhaseV1,*,source_index:Mapping[str,RealPilotAssetV1],
    cohort:RealPilotCohortReceiptV1,load_batch,checkpoint_directory:str|Path,
    checkpoint_every_steps:int=100,max_steps:int|None=None,
)->list[dict]:
    """Own the source order, resume cursor and measured trace for E.

    load_batch(asset, loader_seed) returns an actual independently admitted
    batch. No random worker/augmentation state is inferred or certified.
    Each checkpoint uses a new step-addressed file, leaving earlier pairs
    intact if a later write is interrupted.
    """
    from .structural_resume_state_v1 import (
        train_epoch_order_v1,loader_seed_v1,validate_managed_progress_v1,
        verify_managed_source_prefix_v1,
    )
    from .product_real_pilot_cohort_v1 import qualify_real_pilot_cohort_v1
    t=phase.trainer
    seed=phase.plan.managed_sampler_seed
    k=phase.plan.gradient_accumulation_steps
    current=t.global_step
    if (seed is None or not callable(load_batch)
        or phase.source_cohort_sha256!=cohort.cohort_sha256
        or not cohort.source_evidence_bytes_verified
        or any(type(v) is not RealPilotAssetV1 or i!=v.source_id for i,v in source_index.items())
        or qualify_real_pilot_cohort_v1(tuple(source_index.values()),schema=cohort.schema).cohort_sha256!=cohort.cohort_sha256
        or type(checkpoint_every_steps) is not int or checkpoint_every_steps<1
        or not 0<=current<phase.plan.planned_optimizer_steps):
        raise ValueError("RSS_VNEXT_MANAGED_E_EXECUTION_POLICY")
    _preflight_e_input_population_v1(phase,source_index)
    remaining=phase.plan.planned_optimizer_steps-current
    count=remaining if max_steps is None else max_steps
    if type(count) is not int or not 1<=count<=remaining:
        raise ValueError("RSS_VNEXT_MANAGED_E_STEP_BUDGET")
    cursor=current*k
    validate_managed_progress_v1(t.managed_progress,seed=seed,step=current,k=k,cursor=cursor)
    rows=t.managed_progress["rows"]
    verify_managed_source_prefix_v1(rows,source_index,seed=seed)
    directory=Path(checkpoint_directory)
    directory.mkdir(parents=True,exist_ok=True)
    def examples():
        order=()
        for i in range(cursor,cursor+count*k):
            if not order or i%len(order)==0:
                n=cohort.train_assets
                order=train_epoch_order_v1(source_index,seed=seed,epoch=i//n)
            asset=source_index[order[i%len(order)]]
            batch=load_batch(asset,loader_seed_v1(seed,i,asset.source_id))
            yield RealPilotTrainingEnvelopeV1(asset.source_id,asset.source_asset_sha256,batch)
    def save():
        path=directory/("E_%s_step_%09d.pt"%(phase.stage,t.global_step))
        if path.exists() or path.is_symlink() or Path(str(path)+".pilot-resume.json").exists():
            raise FileExistsError("RSS_VNEXT_MANAGED_E_CHECKPOINT_EXISTS:"+str(path))
        save_real_pilot_structural_e_resume_v1(phase,checkpoint_path=path,sampler_cursor=len(rows))
    def record(window):
        start=len(rows)
        for i,row in enumerate(window,start):
            rows.append({**row,"sampler_cursor":i,
                         "loader_seed":loader_seed_v1(seed,i,row["source_id"])})
        if len(rows)!=t.global_step*k:
            raise RuntimeError("RSS_VNEXT_MANAGED_E_TRACE_STEP_DRIFT")
        if t.global_step%checkpoint_every_steps==0 or t.global_step==current+count:
            save()
    try:
        run_source_qualified_pilot_updates_v1(trainer=t,staged_examples=examples(),
            source_index=source_index,cohort=cohort,max_steps=count,
            on_completed_window=record,retain_reports=False)
    except BaseException:
        t._accumulation_failed=True
        raise
    return list(rows)


__all__=[
    "TRAINING_PROFILE","STAGE_KINDS",
    "activate_real_pilot_e_training_mode_v1",
    "PilotStructuralEPhasePlanV1",
    "PreparedPilotStructuralPhaseV1",
    "build_real_pilot_structural_e_phase_v1",
    "execute_real_pilot_structural_e_phase_v1",
    "execute_managed_real_pilot_structural_e_v1",
    "evaluate_real_pilot_e1_validation_v1",
    "evaluate_real_pilot_structural_validation_v1",
    "save_real_pilot_structural_e_resume_v1",
    "load_real_pilot_structural_e_resume_v1",
    "export_real_pilot_structural_e_handoff_v1",
]
