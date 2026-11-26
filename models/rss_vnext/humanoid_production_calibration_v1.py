from __future__ import annotations

"""BUSTED humanoid production training weights and admission requirements.

These are EXPLICIT INITIAL calibration candidates, not reported optimal
TailorRig/StdGEN paper weights. The published papers do not prescribe
a validated single set for BUSTED's normalized native objectives.
Unverified source teachers, empty taxonomy or source rights must never
be bypassed by selecting this profile.

The macro training order remains A canonical -> B multiview -> C SLRM ->
D embedded FSQ codec -> E seeded joint reconstruction. These profiles
select only nested product-seeded E phases; they do not redefine A-D.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json

from .product_axis_mira_seeded_training_v1 import (
    ProductSeededAXISMIRAWeightsV1,
)
from .product_multitask_curriculum_v1 import ProductSeededCurriculumV1


SCHEMA="BUSTED.HumanoidTailorRigProductionCalibration.v1"  # archived digest ABI
CURRENT_SCHEMA="BUSTED.HumanoidProductionCalibration.v2"
PROFILES=(
    "GEOMETRY_BOOTSTRAP",
    "GEOMETRY_SLR_GRAPHICS",
    "BODY_AND_SEMANTICS_WARMUP",
    "AUXILIARY_CHAIN_SKIN",
    "POSED_HUMANOID_GARMENT",
    "JOINT_STDGEN_TAILORRIG_FINETUNE",  # archived stage identity
    "JOINT_SHARED_FINETUNE",
)


@dataclass(frozen=True)
class HumanoidProductionCalibrationV1:
    stage_name: str
    curriculum_stage: str
    axis_mira: ProductSeededAXISMIRAWeightsV1
    optimizer: str = "ADAMW"
    learning_rate: float = 1.e-5
    weight_decay: float = 0.01
    clip_gradient_norm: float = 1.0
    batch_source_authority: str = "INDEPENDENT_VERIFIED_NATIVE_MSTAR"
    initialization_status: str = "UNVERIFIED_CALIBRATION_CANDIDATE_NOT_SCIENTIFIC_OPTIMUM"
    training_admission: bool = False
    checkpoint_release_admission: bool = False

    def validate(self)->None:
        import math
        if (
            self.stage_name not in PROFILES
            or self.curriculum_stage not in (
                "MSTAR_GEOMETRY_BOOTSTRAP","IRIS_GEOMETRY_SLR_GRAPHICS",
                "AXIS_MIRA_MSTAR_BINDING","SOURCE_POSED_CONSEQUENCE",
                "FULL_SHARED_H_FINETUNE",
            )
            or self.optimizer!="ADAMW"
            or not all(type(v) in (float,int) and math.isfinite(v) and v>0
                for v in (
                    self.learning_rate,self.weight_decay,
                    self.clip_gradient_norm,
                ))
            or self.batch_source_authority!="INDEPENDENT_VERIFIED_NATIVE_MSTAR"
            or self.initialization_status != (
                "UNVERIFIED_CALIBRATION_CANDIDATE_NOT_SCIENTIFIC_OPTIMUM"
            )
            or self.training_admission or self.checkpoint_release_admission
        ):
            raise ValueError("BUSTED_HUMANOID_CALIBRATION_ADMISSION_INVALID")
        early = {
            "GEOMETRY_BOOTSTRAP":"MSTAR_GEOMETRY_BOOTSTRAP",
            "GEOMETRY_SLR_GRAPHICS":"IRIS_GEOMETRY_SLR_GRAPHICS",
        }
        if self.stage_name in early:
            self.axis_mira.validate()
            if self.curriculum_stage!=early[self.stage_name] or self.axis_mira.enabled:
                raise ValueError("BUSTED_HUMANOID_EARLY_STAGE_MECHANICS_FORBIDDEN")
            return
        if self.curriculum_stage in early.values():
            raise ValueError("BUSTED_HUMANOID_EARLY_STAGE_PROFILE_DRIFT")
        # Stage-specific drift is an admission-level error; report it
        # before generic field-dependency failures, while still validating
        # every individual nonnegative loss coefficient below.
        if (
            self.axis_mira.axis_program<=0
            or self.axis_mira.source_skin<=0
            or self.axis_mira.humanoid_body_alignment<=0
            or self.axis_mira.humanoid_aux_semantic<=0
            or self.axis_mira.source_skin_kl<=0
        ):
            raise ValueError("BUSTED_HUMANOID_CORE_LOSS_FAMILY_MISSING")
        if self.stage_name=="BODY_AND_SEMANTICS_WARMUP":
            if (
                self.curriculum_stage!="AXIS_MIRA_MSTAR_BINDING"
                or self.axis_mira.chain_skin>0
                or self.axis_mira.humanoid_aux_joint_owner>0
                or self.axis_mira.posed_surface>0
            ):
                raise ValueError("BUSTED_HUMANOID_BODY_WARMUP_STAGE_DRIFT")
        elif self.stage_name=="AUXILIARY_CHAIN_SKIN":
            if (
                self.curriculum_stage!="AXIS_MIRA_MSTAR_BINDING"
                or self.axis_mira.chain_skin<=0
                or self.axis_mira.humanoid_aux_joint_owner<=0
                or self.axis_mira.humanoid_aux_part_category<=0
                or self.axis_mira.posed_surface>0
            ):
                raise ValueError("BUSTED_HUMANOID_AUX_STAGE_DRIFT")
        elif self.stage_name=="POSED_HUMANOID_GARMENT":
            if (
                self.curriculum_stage!="SOURCE_POSED_CONSEQUENCE"
                or self.axis_mira.chain_skin<=0
                or self.axis_mira.posed_surface<=0
            ):
                raise ValueError("BUSTED_HUMANOID_POSE_STAGE_DRIFT")
        elif self.stage_name in ("JOINT_STDGEN_TAILORRIG_FINETUNE","JOINT_SHARED_FINETUNE"):
            if (
                self.curriculum_stage!="FULL_SHARED_H_FINETUNE"
                or self.axis_mira.posed_surface<=0
                or self.axis_mira.hard_skin<=0
                or self.axis_mira.humanoid_aux_joint_owner<=0
                or self.axis_mira.humanoid_aux_part_category<=0
            ):
                raise ValueError("BUSTED_HUMANOID_JOINT_STAGE_DRIFT")
        self.axis_mira.validate()

    @property
    def policy_sha256(self)->str:
        self.validate()
        return sha256(json.dumps({
            "schema":SCHEMA,**asdict(self),
        },sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

    def source_contract(self):
        """Source requirements only, NOT an auto-generated admission grant."""
        from types import SimpleNamespace
        early_geometry=self.curriculum_stage=="MSTAR_GEOMETRY_BOOTSTRAP"
        early=self.curriculum_stage in EARLY_PRODUCTION_E_PROFILE
        visual=0. if early_geometry else 1.
        return ProductSeededCurriculumV1(
            stage=self.curriculum_stage,
        ).required_source_teacher_families(
            semantic_weights=SimpleNamespace(
                patch_axes=visual,patch_risk=0.,surface_roles=visual,
                region_pairs=0.,typed_relations=0.,
            ),
            axis_mira_weights=self.axis_mira,
            graphics_rgb_weight=visual,graphics_joint_ray_weight=visual,
            component_udf_weight=1.,anchor_face_weight=0. if early else 1.,
        )


@dataclass(frozen=True)
class HumanoidProductionCalibrationV2(HumanoidProductionCalibrationV1):
    """BUSTED identity; historical V1 profile digests remain unchanged."""
    @property
    def policy_sha256(self)->str:
        self.validate()
        return sha256(json.dumps({
            "schema":CURRENT_SCHEMA,**asdict(self),
        },sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _current_profile_v2(config,profile):
    if config.skin_group_mixture_policy!="HUMANOID_RECIPROCAL_GEODESIC_V1":
        return profile
    from dataclasses import fields
    data={f.name:getattr(profile,f.name) for f in fields(profile)}
    if data["stage_name"]=="JOINT_STDGEN_TAILORRIG_FINETUNE":
        data["stage_name"]="JOINT_SHARED_FINETUNE"
    result=HumanoidProductionCalibrationV2(**data)
    result.validate()
    return result


def humanoid_calibration_profiles_v1()->tuple[HumanoidProductionCalibrationV1,...]:
    def weights(**updates):
        base={
            "axis_program":1.,
            "axis_student_coordinate_prefix_mix":0.25,
            "source_skin":1.,
            "source_skin_kl":0.25,
            "posed_surface":0.,
            "dynamic_surface":0.,
            "hard_skin":0.,
            "chain_skin":0.,
            "humanoid_aux_semantic":0.5,
            "humanoid_body_alignment":1.,
            "humanoid_aux_joint_owner":0.,
            "humanoid_aux_part_category":0.,
        }
        base.update(updates)
        return ProductSeededAXISMIRAWeightsV1(**base)
    result=(
        HumanoidProductionCalibrationV1(
            "BODY_AND_SEMANTICS_WARMUP","AXIS_MIRA_MSTAR_BINDING",
            weights(),
        ),
        HumanoidProductionCalibrationV1(
            "AUXILIARY_CHAIN_SKIN","AXIS_MIRA_MSTAR_BINDING",
            weights(chain_skin=1.,humanoid_aux_joint_owner=0.5,
                humanoid_aux_part_category=0.5),
        ),
        HumanoidProductionCalibrationV1(
            "POSED_HUMANOID_GARMENT","SOURCE_POSED_CONSEQUENCE",
            weights(
                chain_skin=1.,humanoid_aux_joint_owner=0.5,
                humanoid_aux_part_category=0.5,
                posed_surface=1.,hard_skin=0.25,
            ),
        ),
        HumanoidProductionCalibrationV1(
            "JOINT_STDGEN_TAILORRIG_FINETUNE","FULL_SHARED_H_FINETUNE",
            weights(
                chain_skin=1.,humanoid_aux_joint_owner=0.5,
                humanoid_aux_part_category=0.5,
                posed_surface=1.,hard_skin=0.5,dynamic_surface=0.25,
            ),
        ),
    )
    for profile in result:
        profile.validate()
    return result


# One E phase per cohort-ledger transition. The BODY-only profile is an
# optional within-E3 ablation, NOT a hidden fourth production phase that the
# pilot ledger cannot ever execute.
# Keep the published E3-E5 profile map stable for existing calibration
# callers; E1/E2 are explicit product phases, not mechanics ablations.
EARLY_PRODUCTION_E_PROFILE={
    "MSTAR_GEOMETRY_BOOTSTRAP":"GEOMETRY_BOOTSTRAP",
    "IRIS_GEOMETRY_SLR_GRAPHICS":"GEOMETRY_SLR_GRAPHICS",
}
PRODUCTION_E_PROFILE={
    "AXIS_MIRA_MSTAR_BINDING":"AUXILIARY_CHAIN_SKIN",
    "SOURCE_POSED_CONSEQUENCE":"POSED_HUMANOID_GARMENT",
    "FULL_SHARED_H_FINETUNE":"JOINT_STDGEN_TAILORRIG_FINETUNE",
}


def select_humanoid_production_e_profile_v1(config,stage:str):
    """Fail closed if the actual D->E runner lacks the humanoid production architecture.

    An inert calibration dataclass plus green unit tests cannot launch the
    intended system. The complete pretrained C/D network must have the
    checkpoint-pinned class vocabulary, locked body template and explicit
    one-MIRA 4+8 hierarchical skin path BEFORE enabling source-native E.
    """
    from .contracts import RSSvNextConfig
    if not isinstance(config,RSSvNextConfig) or stage not in (
        set(PRODUCTION_E_PROFILE)|set(EARLY_PRODUCTION_E_PROFILE)
    ):
        raise ValueError("BUSTED_HUMANOID_V1_UNSUPPORTED_PRODUCTION_STAGE")
    config.validate()
    if (
        not config.humanoid_body_template_sha256
        or not config.humanoid_auxiliary_taxonomy_sha256
        or not any(
            kind=="BODY" for kind in config.humanoid_auxiliary_class_kinds
        )
        or not any(
            kind=="AUXILIARY" for kind in config.humanoid_auxiliary_class_kinds
        )
        or config.axis_mechanical_part_policy!=(
            "EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1"
        )
        or not config.uses_reciprocal_skin
        or config.skin_decoder_mode!="POINT_QUERY_CROSS_ATTENTION"
    ):
        raise ValueError("BUSTED_HUMANOID_V1_RECIPROCAL_SKIN_ARCHITECTURE_UNSELECTED")
    if stage in EARLY_PRODUCTION_E_PROFILE:
        result=HumanoidProductionCalibrationV1(
            EARLY_PRODUCTION_E_PROFILE[stage],stage,
            ProductSeededAXISMIRAWeightsV1(),
        )
        result.validate()
        return _current_profile_v2(config,result)
    return _current_profile_v2(config,next(
        p for p in humanoid_calibration_profiles_v1()
        if p.stage_name==PRODUCTION_E_PROFILE[stage]
    ))


def select_humanoid_registered_e_profile_v1(config,stage:str,*,native_skin_registry):
    """Identical objective identity at launcher and direct trainer gate.

    Registry presence permits the native extension; external cohort coverage
    is checked independently by the launcher and individual receipts by the
    actual objective. Neither this helper nor its caller mints source truth.
    """
    from collections.abc import Mapping
    from dataclasses import replace
    from .native_source_skin_field_v1 import SCHEMA as R3_SCHEMA, ADMISSION as R3_ADMISSION
    profile=select_humanoid_production_e_profile_v1(config,stage)
    if stage in PRODUCTION_E_PROFILE and isinstance(native_skin_registry,Mapping) and any(
        isinstance(row,Mapping) and row.get("schema")==R3_SCHEMA
        and row.get("admission_status")==R3_ADMISSION
        for row in native_skin_registry.values()
    ):
        from .native_indexed_authored_pose_v1 import SCHEMA as POSE_SCHEMA,ADMISSION as POSE_ADMISSION
        actual_pose=(stage in ("SOURCE_POSED_CONSEQUENCE","FULL_SHARED_H_FINETUNE")
            and any(isinstance(row,Mapping) and row.get("schema")==POSE_SCHEMA
                    and row.get("admission_status")==POSE_ADMISSION
                    for row in native_skin_registry.values()))
        profile=replace(profile,axis_mira=replace(profile.axis_mira,
            source_r3_skin=1.,native_authored_pose=1. if actual_pose else 0.,
            native_rollout_skin=.1 if stage=="FULL_SHARED_H_FINETUNE" else 0.,
            native_rollout_pose=.1 if actual_pose and stage=="FULL_SHARED_H_FINETUNE" else 0.))
        profile.validate()
    return profile


def select_humanoid_mode_from_checkpoint_v1(config,requested:bool|None)->bool:
    """Production trainer family comes from checkpoint shape, never a bool default."""
    from .contracts import RSSvNextConfig
    if not isinstance(config,RSSvNextConfig):
        raise TypeError("BUSTED_HUMANOID_CHECKPOINT_CONFIG_REQUIRED")
    if requested is not None and type(requested) is not bool:
        raise TypeError("BUSTED_HUMANOID_PILOT_SWITCH_TYPE_INVALID")
    pinned=bool(config.humanoid_body_template_joint_names)
    if pinned and requested is False:
        raise ValueError("BUSTED_HUMANOID_V1_GENERIC_TRAINER_FALLBACK_FORBIDDEN")
    if not pinned and requested is True:
        raise ValueError("BUSTED_HUMANOID_V1_CHECKPOINT_TEMPLATE_REQUIRED")
    return pinned


def required_humanoid_cohort_truth_families_v1(stage:str)->frozenset[str]:
    """Minimum *nonzero* eligible TRAIN coverage before allocating the GPU.

    Eligibility per sample is still verified against exact source-native
    teacher registries inside the structural trainer. A corpus count does not
    grant source rights, manufacture an UNKNOWN label, or replace a loss mask.
    """
    if stage in EARLY_PRODUCTION_E_PROFILE:
        return frozenset(("NATIVE_MESH",)) if stage=="MSTAR_GEOMETRY_BOOTSTRAP" else frozenset((
            "NATIVE_MESH","SOURCE_SLR","SOURCE_GRAPHICS",
        ))
    if stage not in PRODUCTION_E_PROFILE:
        raise ValueError("BUSTED_HUMANOID_COHORT_STAGE_INVALID")
    source={
        "SOURCE_AXIS_SEQUENCE","SOURCE_SKIN",
        "HUMANOID_BODY_TEMPLATE","HUMANOID_BODY_JOINTS",
        "HUMANOID_VERTEX_SEMANTICS",
        "HUMANOID_AUX_JOINT_LABELS",
        "HUMANOID_MECHANICAL_PART_GRAPH",
        "SOURCE_CHAIN_PARTITION",
    }
    if stage in ("SOURCE_POSED_CONSEQUENCE","FULL_SHARED_H_FINETUNE"):
        source.update(("NATIVE_POSE","SOURCE_POSED_SURFACE"))
    if stage=="FULL_SHARED_H_FINETUNE":
        source.update(("SOURCE_SLR","SOURCE_GRAPHICS"))
    return frozenset(source)


def qualify_humanoid_production_e_launch_v1(
    *,model_config,stage:str,source_trainer_kwargs,
    train_teacher_coverage,
):
    """Called by the real source-backed runner, not just offline tests."""
    from collections.abc import Mapping
    if (not isinstance(source_trainer_kwargs,Mapping)
        or not isinstance(train_teacher_coverage,Mapping)):
        raise TypeError("BUSTED_HUMANOID_V1_LAUNCH_REGISTRY_DOMAIN")
    profile=select_humanoid_registered_e_profile_v1(
        model_config,stage,native_skin_registry=source_trainer_kwargs.get("trusted_native_skin_registry"))
    native_count=train_teacher_coverage.get("SOURCE_NATIVE_R3_SKIN",0)
    if type(native_count) is not int or native_count<0:
        raise ValueError("BUSTED_HUMANOID_NATIVE_R3_COVERAGE_DOMAIN")
    if stage in PRODUCTION_E_PROFILE:
        if native_count>0 and profile.axis_mira.source_r3_skin<=0:
            raise ValueError("BUSTED_HUMANOID_NATIVE_R3_REGISTRY_REQUIRED")
        if native_count==0 and profile.axis_mira.source_r3_skin>0:
            raise ValueError("BUSTED_HUMANOID_NATIVE_R3_COHORT_COVERAGE_REQUIRED")
    sem_count=train_teacher_coverage.get("SOURCE_NATIVE_R3_HUMANOID_SEMANTIC",0)
    if type(sem_count) is not int or sem_count<0 or sem_count>native_count:
        raise ValueError("BUSTED_HUMANOID_NATIVE_R3_SEMANTIC_COVERAGE_DOMAIN")
    if stage in PRODUCTION_E_PROFILE and sem_count>0:
        from .native_indexed_semantic_part_v1 import SEMANTIC_SCHEMA,SEMANTIC_ADMISSION
        if not any(isinstance(row,Mapping) and row.get("schema")==SEMANTIC_SCHEMA
                   and row.get("admission_status")==SEMANTIC_ADMISSION
                   for row in source_trainer_kwargs["trusted_native_skin_registry"].values()):
            raise ValueError("BUSTED_HUMANOID_NATIVE_R3_SEMANTIC_REGISTRY_REQUIRED")
    missing=sorted(
        family for family in required_humanoid_cohort_truth_families_v1(
            stage
        ) if type(train_teacher_coverage.get(family,0)) is not int
        or train_teacher_coverage.get(family,0)<=0
    )
    if missing:
        raise ValueError(
            "BUSTED_HUMANOID_V1_COHORT_NATIVE_TRUTH_MISSING:"
            +",".join(missing)
        )
    configured=dict(source_trainer_kwargs)
    existing=configured.get("product_axis_mira_weights")
    if existing is not None and existing!=profile.axis_mira:
        raise ValueError(
            "BUSTED_HUMANOID_V1_SOURCE_OBJECTIVE_PROFILE_DRIFT"
        )
    configured["product_axis_mira_weights"]=profile.axis_mira
    if stage in EARLY_PRODUCTION_E_PROFILE:
        from .product_semantic_supervision_v1 import ProductSemanticWeightsV1
        visual=stage=="IRIS_GEOMETRY_SLR_GRAPHICS"
        pinned={
            "product_semantic_weights":ProductSemanticWeightsV1(
                patch_axes=.5 if visual else 0.,surface_roles=1. if visual else 0.,
            ),
            "product_graphics_rgb_weight":1. if visual else 0.,
            "product_joint_ray_weight":1. if visual else 0.,
            "product_anchor_face_weight":0.,
            "product_native_layer_clearance_weight":0.,
            "product_native_control_intervention_weight":0.,
            "product_mstar_pose_raster_weight":0.,
            "product_open_pin_vertex_weight":0.,
        }
        for name,value in pinned.items():
            if configured.get(name,value)!=value:
                raise ValueError("BUSTED_HUMANOID_EARLY_STAGE_OBJECTIVE_DRIFT:"+name)
            configured[name]=value
        return profile,configured
    if stage=="FULL_SHARED_H_FINETUNE":
        # StdGEN-style SLR/Graphics objectives must be active in the SAME
        # E5 optimizer as AXIS/MIRA. A nominal "FULL" stage with only
        # geometry/rig losses is NOT a completed joint architecture.
        # Source-specific weights can later be re-calibrated by a *versioned*
        # product recipe, never silently overridden through runtime kwargs.
        from .product_semantic_supervision_v1 import ProductSemanticWeightsV1
        full_stage={
            "product_semantic_weights":ProductSemanticWeightsV1(
                patch_axes=0.5,surface_roles=1.,
            ),
            "product_graphics_rgb_weight":1.,
            "product_joint_ray_weight":1.,
        }
        for name,expected in full_stage.items():
            existing=configured.get(name,expected)
            if existing!=expected:
                raise ValueError(
                    "BUSTED_SHARED_JOINT_PROFILE_DRIFT:"+name
                )
            configured[name]=expected
        # Optional source-native mechanics/graphics work is CONDITALLY
        # enabled from independent cohort coverage (never by garment names
        # or role labels). The real trainer still validates EACH full source
        # receipt; sparse examples without that family remain UNKNOWN.
        conditional={
            "SOURCE_ANCHOR":("product_anchor_face_weight",0.5),
            "SOURCE_LAYER_CLEARANCE":(
                "product_native_layer_clearance_weight",0.5,
            ),
            "SOURCE_CONTROL_INTERVENTION":(
                "product_native_control_intervention_weight",0.5,
            ),
            "SOURCE_MSTAR_POSED_RASTER":(
                "product_mstar_pose_raster_weight",0.5,
            ),
        }
        for family,(name,enabled_weight) in conditional.items():
            count=train_teacher_coverage.get(family,0)
            if type(count) is not int or count<0:
                raise ValueError(
                    "BUSTED_HUMANOID_OPTIONAL_SOURCE_COVERAGE_INVALID:"+family
                )
            expected=enabled_weight if count>0 else 0.
            existing=configured.get(name,expected)
            if existing!=expected:
                raise ValueError(
                    "BUSTED_HUMANOID_CONDITIONAL_OBJECTIVE_DRIFT:"+name
                )
            configured[name]=expected
        pin_support=all(
            train_teacher_coverage.get(family,0)>0
            for family in ("SOURCE_OPEN_HEM","SOURCE_PIN_SUPPORT","SOURCE_ANCHOR")
        )
        expected_pin=0.5 if pin_support else 0.
        name="product_open_pin_vertex_weight"
        if configured.get(name,expected_pin)!=expected_pin:
            raise ValueError(
                "BUSTED_HUMANOID_CONDITIONAL_OBJECTIVE_DRIFT:"+name
            )
        configured[name]=expected_pin
    return profile,configured


__all__=[
    "SCHEMA","CURRENT_SCHEMA","PROFILES","HumanoidProductionCalibrationV1","HumanoidProductionCalibrationV2",
    "humanoid_calibration_profiles_v1",
    "PRODUCTION_E_PROFILE","select_humanoid_production_e_profile_v1",
    "select_humanoid_mode_from_checkpoint_v1",
    "select_humanoid_registered_e_profile_v1",
    "required_humanoid_cohort_truth_families_v1",
    "qualify_humanoid_production_e_launch_v1",
]
