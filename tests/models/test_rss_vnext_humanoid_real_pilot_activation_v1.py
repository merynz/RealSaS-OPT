from __future__ import annotations

from dataclasses import replace
import pytest

from models.rss_vnext import RSSvNextConfig
from models.rss_vnext.humanoid_body_template_alignment_v1 import (
    template_identity_v1,
)
from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
    humanoid_taxonomy_sha256_v1,
)
from models.rss_vnext.humanoid_production_calibration_v1 import (
    PRODUCTION_E_PROFILE,
    qualify_humanoid_production_e_launch_v1,
    required_humanoid_cohort_truth_families_v1,
    select_humanoid_mode_from_checkpoint_v1,
)
from models.rss_vnext.product_axis_mira_seeded_training_v1 import (
    ProductSeededAXISMIRAWeightsV1,
)


def _config():
    names=("pelvis","spine","head")
    parents=(-1,0,1)
    ref=((0.,-.3,0.),(0.,0.,0.),(0.,.6,0.))
    labels=("torso","wing","cape")
    kinds=("BODY","AUXILIARY","AUXILIARY")
    return replace(
        RSSvNextConfig.tiny_for_test(),
        humanoid_body_template_joint_names=names,
        humanoid_body_template_parents=parents,
        humanoid_body_template_reference_xyz=ref,
        humanoid_body_template_sha256=template_identity_v1(
            names,parents,ref,
        ),
        humanoid_auxiliary_class_labels=labels,
        humanoid_auxiliary_class_kinds=kinds,
        humanoid_auxiliary_taxonomy_sha256=humanoid_taxonomy_sha256_v1(
            labels,kinds,
        ),
        skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION",
        skin_group_mixture_policy="HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1",
        axis_mechanical_part_policy="EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1",
    )


def _coverage(stage):
    return {k:1 for k in required_humanoid_cohort_truth_families_v1(stage)}


@pytest.mark.parametrize("stage,expected",tuple(PRODUCTION_E_PROFILE.items()))
def test_actual_pilot_e_stage_selects_nonzero_humanoid_source_skin_and_aux_loss(
    stage,expected,
):
    cfg=_config()
    cfg.validate()
    profile,kw=qualify_humanoid_production_e_launch_v1(
        model_config=cfg,stage=stage,
        source_trainer_kwargs={"product_graphics_rgb_weight":1.},
        train_teacher_coverage=_coverage(stage),
    )
    assert profile.stage_name==expected
    assert kw["product_axis_mira_weights"]==profile.axis_mira
    assert kw["product_axis_mira_weights"].source_skin_kl>0.
    assert kw["product_axis_mira_weights"].humanoid_body_alignment>0.
    assert kw["product_axis_mira_weights"].humanoid_aux_semantic>0.
    assert kw["product_axis_mira_weights"].humanoid_aux_joint_owner>0.
    assert kw["product_axis_mira_weights"].chain_skin>0.
    assert kw["product_graphics_rgb_weight"]==1.
    if stage=="FULL_SHARED_H_FINETUNE":
        assert kw["product_semantic_weights"].patch_axes>0.
        assert kw["product_semantic_weights"].surface_roles>0.
        assert kw["product_joint_ray_weight"]>0.
    assert not profile.training_admission


def test_default_chain_mixture_does_not_pass_as_tailorrig_production():
    stage="AXIS_MIRA_MSTAR_BINDING"
    with pytest.raises(ValueError,match="ARCHITECTURE_UNSELECTED"):
        qualify_humanoid_production_e_launch_v1(
            model_config=replace(
                _config(),skin_group_mixture_policy=(
                    "AXIS_CAUSAL_CHAIN_LEARNED_MIXTURE_V1"
                ),
            ),
            stage=stage,source_trainer_kwargs={},
            train_teacher_coverage=_coverage(stage),
        )


@pytest.mark.parametrize("missing",[
    "HUMANOID_BODY_JOINTS",
    "HUMANOID_VERTEX_SEMANTICS",
    "HUMANOID_AUX_JOINT_LABELS",
    "HUMANOID_MECHANICAL_PART_GRAPH",
    "SOURCE_CHAIN_PARTITION",
    "SOURCE_AXIS_SEQUENCE",
    "SOURCE_SKIN",
])
def test_no_source_authority_is_minted_for_absent_humanoid_teacher(missing):
    stage="AXIS_MIRA_MSTAR_BINDING"
    coverage=_coverage(stage)
    coverage[missing]=0
    with pytest.raises(ValueError,match=missing):
        qualify_humanoid_production_e_launch_v1(
            model_config=_config(),stage=stage,
            source_trainer_kwargs={},
            train_teacher_coverage=coverage,
        )


def test_reject_override_that_silently_disables_humanoid_supervision():
    stage="FULL_SHARED_H_FINETUNE"
    with pytest.raises(ValueError,match="PROFILE_DRIFT"):
        qualify_humanoid_production_e_launch_v1(
            model_config=_config(),stage=stage,
            source_trainer_kwargs={
                "product_axis_mira_weights":ProductSeededAXISMIRAWeightsV1()
            },
            train_teacher_coverage=_coverage(stage),
        )


def test_full_stage_cannot_silently_disable_stdgen_slr_or_joint_rays():
    stage="FULL_SHARED_H_FINETUNE"
    with pytest.raises(ValueError,match="JOINT_PROFILE_DRIFT"):
        qualify_humanoid_production_e_launch_v1(
            model_config=_config(),stage=stage,
            source_trainer_kwargs={"product_joint_ray_weight":0.},
            train_teacher_coverage=_coverage(stage),
        )


def test_checkpoint_automatically_selects_humanoid_and_rejects_generic_fallback():
    assert select_humanoid_mode_from_checkpoint_v1(_config(),None) is True
    assert select_humanoid_mode_from_checkpoint_v1(_config(),True) is True
    with pytest.raises(ValueError,match="GENERIC_TRAINER_FALLBACK_FORBIDDEN"):
        select_humanoid_mode_from_checkpoint_v1(_config(),False)
    cfg=RSSvNextConfig.tiny_for_test()
    assert select_humanoid_mode_from_checkpoint_v1(cfg,None) is False
    with pytest.raises(ValueError,match="CHECKPOINT_TEMPLATE_REQUIRED"):
        select_humanoid_mode_from_checkpoint_v1(cfg,True)


def test_optional_source_qualified_physics_graphics_terms_are_never_silent():
    stage="FULL_SHARED_H_FINETUNE"
    coverage=_coverage(stage)
    for family in ("SOURCE_ANCHOR","SOURCE_LAYER_CLEARANCE",
                   "SOURCE_CONTROL_INTERVENTION",
                   "SOURCE_MSTAR_POSED_RASTER",
                   "SOURCE_OPEN_HEM","SOURCE_PIN_SUPPORT"):
        coverage[family]=3
    profile,kwargs=qualify_humanoid_production_e_launch_v1(
        model_config=_config(),stage=stage,
        source_trainer_kwargs={},train_teacher_coverage=coverage,
    )
    assert profile.stage_name=="JOINT_STDGEN_TAILORRIG_FINETUNE"
    for name in ("product_anchor_face_weight",
                 "product_native_layer_clearance_weight",
                 "product_native_control_intervention_weight",
                 "product_mstar_pose_raster_weight",
                 "product_open_pin_vertex_weight"):
        assert kwargs[name]==0.5
    coverage["SOURCE_PIN_SUPPORT"]=0
    _,kwargs=qualify_humanoid_production_e_launch_v1(
        model_config=_config(),stage=stage,
        source_trainer_kwargs={},train_teacher_coverage=coverage,
    )
    assert kwargs["product_open_pin_vertex_weight"]==0.
    with pytest.raises(ValueError,match="CONDITIONAL_OBJECTIVE_DRIFT"):
        qualify_humanoid_production_e_launch_v1(
            model_config=_config(),stage=stage,
            source_trainer_kwargs={"product_anchor_face_weight":0.},
            train_teacher_coverage=coverage,
        )


def test_pose_and_slr_coverage_are_stage_scoped_not_invented():
    a=required_humanoid_cohort_truth_families_v1(
        "AXIS_MIRA_MSTAR_BINDING"
    )
    b=required_humanoid_cohort_truth_families_v1(
        "SOURCE_POSED_CONSEQUENCE"
    )
    c=required_humanoid_cohort_truth_families_v1(
        "FULL_SHARED_H_FINETUNE"
    )
    assert "NATIVE_POSE" not in a
    assert "NATIVE_POSE" in b
    assert "SOURCE_GRAPHICS" not in b
    assert "SOURCE_GRAPHICS" in c and "SOURCE_SLR" in c


@pytest.mark.parametrize("stage,visual",[
    ("MSTAR_GEOMETRY_BOOTSTRAP",False),
    ("IRIS_GEOMETRY_SLR_GRAPHICS",True),
])
def test_real_v2_early_e_phases_keep_network_and_only_train_stage_losses(stage,visual):
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2
    from models.rss_vnext.product_real_pilot_structural_launcher_v1 import select_busted_product_e_mode_v2
    from models.rss_vnext.product_multitask_curriculum_v1 import ProductSeededCurriculumV1
    cfg=make_broad_humanoid_config_v2(RSSvNextConfig.tiny_for_test())
    assert select_busted_product_e_mode_v2(cfg,None)
    p,kw=qualify_humanoid_production_e_launch_v1(
        model_config=cfg,stage=stage,source_trainer_kwargs={},
        train_teacher_coverage=_coverage(stage),
    )
    assert not p.axis_mira.enabled
    assert not p.training_admission
    assert bool(kw["product_semantic_weights"].surface_roles)==visual
    assert bool(kw["product_graphics_rgb_weight"])==visual
    ProductSeededCurriculumV1(stage).validate(
        seeded_mode=True,semantic_weights=kw["product_semantic_weights"],
        axis_mira_weights=kw["product_axis_mira_weights"],
        graphics_rgb_weight=kw["product_graphics_rgb_weight"],
        graphics_joint_ray_weight=kw["product_joint_ray_weight"],
        component_udf_weight=1.,anchor_face_weight=kw["product_anchor_face_weight"],
    )
    with pytest.raises(ValueError,match="PROFILE_DRIFT"):
        qualify_humanoid_production_e_launch_v1(
            model_config=cfg,stage=stage,
            source_trainer_kwargs={"product_axis_mira_weights":ProductSeededAXISMIRAWeightsV1(axis_program=1.)},
            train_teacher_coverage=_coverage(stage),
        )
    missing=_coverage(stage)
    missing["NATIVE_MESH"]=0
    with pytest.raises(ValueError,match="NATIVE_MESH"):
        qualify_humanoid_production_e_launch_v1(
            model_config=cfg,stage=stage,source_trainer_kwargs={},train_teacher_coverage=missing,
        )


def test_real_pilot_hybrid_native_field_activated_only_with_external_registry():
    from models.rss_vnext.native_source_skin_field_v1 import SCHEMA,ADMISSION
    stage="AXIS_MIRA_MSTAR_BINDING"
    coverage=_coverage(stage)
    coverage["SOURCE_NATIVE_R3_SKIN"]=10
    with pytest.raises(ValueError,match="NATIVE_R3_REGISTRY_REQUIRED"):
        qualify_humanoid_production_e_launch_v1(model_config=_config(),stage=stage,
            source_trainer_kwargs={},train_teacher_coverage=coverage)
    registry={"asset:native_r3":{"schema":SCHEMA,"admission_status":ADMISSION}}
    p,kw=qualify_humanoid_production_e_launch_v1(model_config=_config(),stage=stage,
        source_trainer_kwargs={"trusted_native_skin_registry":registry},
        train_teacher_coverage=coverage)
    assert p.axis_mira.source_r3_skin==1.
    assert p.axis_mira.source_skin>0
    assert kw["product_axis_mira_weights"]==p.axis_mira
    assert not p.training_admission


def test_hybrid_launcher_and_direct_trainer_gate_pin_same_profile_identity():
    from models.rss_vnext.humanoid_production_calibration_v1 import (
        select_humanoid_registered_e_profile_v1)
    from models.rss_vnext.native_source_skin_field_v1 import SCHEMA,ADMISSION
    cfg=_config()
    stage="AXIS_MIRA_MSTAR_BINDING"
    registry={"asset:native_r3":{"schema":SCHEMA,"admission_status":ADMISSION}}
    coverage=_coverage(stage)
    with pytest.raises(ValueError,match="NATIVE_R3_COHORT_COVERAGE_REQUIRED"):
        qualify_humanoid_production_e_launch_v1(model_config=cfg,stage=stage,
            source_trainer_kwargs={"trusted_native_skin_registry":registry},
            train_teacher_coverage=coverage)
    coverage["SOURCE_NATIVE_R3_SKIN"]=1
    profile,kw=qualify_humanoid_production_e_launch_v1(model_config=cfg,stage=stage,
        source_trainer_kwargs={"trusted_native_skin_registry":registry},
        train_teacher_coverage=coverage)
    direct=select_humanoid_registered_e_profile_v1(cfg,stage,native_skin_registry=registry)
    assert direct.axis_mira==kw["product_axis_mira_weights"]
    assert direct.policy_sha256==profile.policy_sha256


def test_current_busted_calibration_uses_neutral_identity_and_preserves_weights():
    from models.rss_vnext.humanoid_production_calibration_v1 import select_humanoid_production_e_profile_v1
    stage="FULL_SHARED_H_FINETUNE"
    legacy=select_humanoid_production_e_profile_v1(_config(),stage)
    current=select_humanoid_production_e_profile_v1(
        replace(_config(),skin_group_mixture_policy="HUMANOID_RECIPROCAL_GEODESIC_V1"),stage)
    assert current.stage_name=="JOINT_SHARED_FINETUNE"
    assert current.axis_mira==legacy.axis_mira
    assert current.policy_sha256!=legacy.policy_sha256
