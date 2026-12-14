from __future__ import annotations

from dataclasses import replace

import pytest

from models.rss_vnext import RSSvNextConfig
from models.rss_vnext.busted_humanoid_taxonomy_v2 import (
    SLR_ROLES_V2, LABELS_V2, KINDS_V2, AUX_V2, BODY_V2,
    ROLE_NAMES_V2, validate_broad_humanoid_v2,
    make_broad_humanoid_config_v2,
)
from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
    humanoid_taxonomy_sha256_v1,
)


def test_v2_has_four_slr_roles_but_independent_22_mechanical_labels():
    receipt=validate_broad_humanoid_v2()
    assert receipt.slr_role_count==4
    assert len(SLR_ROLES_V2)==4
    assert receipt.body_category_count==11
    assert receipt.auxiliary_category_count==11
    assert len(LABELS_V2)==22
    assert KINDS_V2.count("AUXILIARY")==11
    assert "wing" in AUX_V2 and "tail" in AUX_V2
    assert "extra_limb" in AUX_V2
    assert "wing" not in SLR_ROLES_V2
    assert receipt.source_labels_qualified is False
    assert receipt.external_taxonomy_mapping_qualified is False
    assert receipt.mechanical_taxonomy_sha256==humanoid_taxonomy_sha256_v1(
        LABELS_V2,KINDS_V2,
    )


def test_real_model_v2_profile_selects_tamb_semantics_and_hierarchical_mira():
    base=RSSvNextConfig.tiny_for_test()
    cfg=make_broad_humanoid_config_v2(base)
    cfg.validate()
    assert cfg.semantic_role_names==SLR_ROLES_V2
    assert cfg.semantic_role_schema_id!=base.semantic_role_schema_id
    assert cfg.humanoid_auxiliary_class_labels==LABELS_V2
    assert cfg.humanoid_auxiliary_class_kinds==KINDS_V2
    assert cfg.humanoid_body_template_joint_names==ROLE_NAMES_V2
    assert cfg.skin_decoder_mode=="POINT_QUERY_CROSS_ATTENTION"
    assert cfg.skin_group_mixture_policy=="HUMANOID_RECIPROCAL_GEODESIC_V1"
    assert cfg.axis_mechanical_part_policy=="EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1"
    assert cfg.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
    assert cfg.control_max_pointer_entities>=1024
    assert cfg.control_max_seq>=4096
    assert cfg.axis_dense_joint_structure_boost>0.
    assert base.skin_group_mixture_policy=="AXIS_CAUSAL_CHAIN_LEARNED_MIXTURE_V1"


def test_role_template_does_not_force_helper_bone_count():
    cfg=make_broad_humanoid_config_v2(RSSvNextConfig.tiny_for_test())
    assert len(cfg.humanoid_body_template_joint_names)==19
    assert "elbow_l" in cfg.humanoid_body_template_joint_names
    assert "shoulder_l" in cfg.humanoid_body_template_joint_names
    assert cfg.axis_body_role_policy!="LOCKED_PREFIX_V1"


def test_bad_source_or_checkpoint_taxonomy_detected():
    cfg=make_broad_humanoid_config_v2(RSSvNextConfig.tiny_for_test())
    with pytest.raises(ValueError,match="HUMANOID_AUX_TAXONOMY_HASH_DRIFT"):
        replace(cfg,humanoid_auxiliary_class_labels=("changed_role",)+cfg.humanoid_auxiliary_class_labels[1:]).validate()
    with pytest.raises(ValueError,match="BODY_ROLE_PRODUCTION_POLICY_INVALID"):
        replace(cfg,axis_body_role_policy="UNREVIEWED_THIRD_DECODER").validate()


def test_busted_v2_does_not_claim_external_taxonomy_mapping():
    assert len(BODY_V2)==11
    assert len(AUX_V2)==11
    assert "wing" in AUX_V2
    # Versioned BUSTED ontology, not invented exact source label rights.
    assert not validate_broad_humanoid_v2().external_taxonomy_mapping_qualified

def test_selected_model_instantiates_real_tamb_semantic_grounder_and_mira_decoder():
    from models.rss_vnext import (
        RSSvNextUnifiedCharacterModel, RSSvNextPatchEncoderForTests,
    )
    cfg=make_broad_humanoid_config_v2(RSSvNextConfig.tiny_for_test())
    net=RSSvNextUnifiedCharacterModel(
        cfg,vision_encoder=RSSvNextPatchEncoderForTests(
            cfg.iris.image_token_dim,
        ),
    )
    assert net.humanoid_body_aligner is not None
    assert net.humanoid_semantic_auxiliary is not None
    assert net.humanoid_label_aware_grounding is not None
    assert net.humanoid_auxiliary_joint_owner is not None
    assert net.mira.hierarchical_skin is not None
    assert net.mira.chain_mixture is None
    assert net.axis.config.max_pointer_entities>=1024
    assert net.humanoid_body_aligner.template.joint_count==len(ROLE_NAMES_V2)


# Historical fixtures represent exact chronological keysets, not hybrid
# archives containing record options that did not exist at that revision.
_RECORD_FIELDS = (
    "material_pose_context_layers","material_edit_context_layers","material_structure_modes",
    "material_native_only_graph","material_flow_hidden_dim","material_flow_layers",
    "material_flow_heads","material_cell_mixture_components",
    "material_record_cell_origin", "material_record_cell_spacing",
    "material_record_max_vertices", "material_record_code_width",
)
# V103 added graph policy after the above fields. Old archive fixtures must
# omit it too; an isolated missing new field is a legal pre-V103 migration.
_PRE_RECORD_FIELDS = ("material_native_graph_readout_policy", *_RECORD_FIELDS)


def test_archived_pre_v2_model_config_preserves_exact_three_default_migration():
    from dataclasses import asdict
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    from models.rss_vnext.model_config_archive_v1 import (
        decode_rss_vnext_unified_model_config_v1,
    )
    import hashlib
    import json

    cfg=RSSvNextConfig.tiny_for_test()
    legacy=asdict(cfg)
    for key in (
        *_PRE_RECORD_FIELDS,
        "axis_dense_joint_structure_boost",
        "axis_dense_joint_threshold",
        "axis_body_role_policy",
        "attachment_face_conditioning_policy",
        "surface_conditioning_policy",
        "skeleton_context_policy",
        "surface_geodesic_policy",
        "material_address_policy",
        "surface_material_opacity_enabled",
    ):
        legacy.pop(key)
    replayed=_load_config(legacy)
    assert replayed==cfg
    sha=hashlib.sha256(json.dumps(
        legacy,sort_keys=True,separators=(",",":"),ensure_ascii=True,
    ).encode("utf8")).hexdigest()
    blob=json.dumps({
        "schema":"RealSaS.RSSvNext.UnifiedModelConfigArtifact.v1",
        "checkpoint_sha256":"a"*64,
        "unified_model_config_sha256":sha,
        "config":legacy,
        "product_authority":False,
    },sort_keys=True,separators=(",",":")).encode("utf8")
    assert decode_rss_vnext_unified_model_config_v1(
        blob,expected_checkpoint_sha256="a"*64,
        expected_config_sha256=sha,
    )==cfg
    with pytest.raises(RuntimeError,match="CONFIG_KEYS"):
        _load_config({k:v for k,v in legacy.items() if k!="control_max_seq"})
    with pytest.raises(RuntimeError,match="CONFIG_KEYS"):
        _load_config({**legacy,"forged_future_policy":1})


def test_real_product_config_and_unified_model_constructor_do_not_fall_back_to_skintokens():
    from models.rss_vnext import (
        RSSvNextUnifiedCharacterModel, RSSvNextPatchEncoderForTests,
    )
    product=RSSvNextConfig.for_busted_product_v2()
    assert product.axis_body_role_policy=="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2"
    assert product.skin_group_mixture_policy=="HUMANOID_RECIPROCAL_GEODESIC_V1"
    tiny=make_broad_humanoid_config_v2(RSSvNextConfig.tiny_for_test())
    model=RSSvNextUnifiedCharacterModel.new_busted_product_v2(
        vision_encoder=RSSvNextPatchEncoderForTests(
            tiny.iris.image_token_dim,
        ),config=tiny,
    )
    assert model.mira.hierarchical_skin is not None
    assert model.humanoid_body_aligner is not None
    assert model.humanoid_label_aware_grounding is not None
    with pytest.raises(ValueError,match="BUSTED_PRODUCT_V2_UNIFIED_ARCHITECTURE_REQUIRED"):
        RSSvNextUnifiedCharacterModel.new_busted_product_v2(
            vision_encoder=RSSvNextPatchEncoderForTests(
                tiny.iris.image_token_dim,
            ),config=RSSvNextConfig.tiny_for_test(),
        )


def test_actual_pilot_e_default_is_v2_and_old_skin_tokens_requires_explicit_opt_out():
    from models.rss_vnext.product_real_pilot_structural_launcher_v1 import (
        select_busted_product_e_mode_v2,
    )
    legacy=RSSvNextConfig.tiny_for_test()
    product=make_broad_humanoid_config_v2(legacy)
    assert select_busted_product_e_mode_v2(product,None) is True
    assert select_busted_product_e_mode_v2(product,True) is True
    with pytest.raises(ValueError,match="GENERIC_TRAINER_FALLBACK_FORBIDDEN"):
        select_busted_product_e_mode_v2(product,False)
    with pytest.raises(ValueError,match="DEFAULT_REQUIRES_HUMANOID_V2"):
        select_busted_product_e_mode_v2(legacy,None)
    assert select_busted_product_e_mode_v2(legacy,False) is False


def test_v2_real_model_uses_component_and_slr_conditioned_attachment_head():
    from models.rss_vnext import RSSvNextUnifiedCharacterModel, RSSvNextPatchEncoderForTests
    cfg=make_broad_humanoid_config_v2(RSSvNextConfig.tiny_for_test())
    model=RSSvNextUnifiedCharacterModel.new_busted_product_v2(
        vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim),config=cfg,
    )
    head=model.anchor_face_correspondence
    assert head.component_semantic_context is not None
    assert head.surface_role_schema_id==cfg.semantic_role_schema_id
    assert head.surface_role_count==4
    assert head.max_faces>=72781
    assert head.max_anchor_face_pairs==32_000_000


def test_pre_component_head_v2_config_loads_old_layout_but_not_as_new_product():
    from dataclasses import asdict
    from models.rss_vnext import RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    current=make_broad_humanoid_config_v2(RSSvNextConfig.tiny_for_test())
    raw=asdict(current)
    raw["skin_group_mixture_policy"]="HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1"
    for key in (*_PRE_RECORD_FIELDS,"attachment_face_conditioning_policy","surface_conditioning_policy",
                "skeleton_context_policy","surface_geodesic_policy","material_address_policy",
                "surface_material_opacity_enabled"):
        del raw[key]
    old=_load_config(raw)
    assert old.skeleton_context_policy=="LOCAL_JOINT_V1"
    assert old.surface_conditioning_policy=="TOKEN_COUNT_V1"
    assert old.material_address_policy=="GEOMETRIC_NEAREST_V1"
    assert old.surface_geodesic_policy=="VERTEX_EDGE_V1"
    assert old.attachment_face_conditioning_policy=="FACE_ONLY_V1"
    model=RSSvNextUnifiedCharacterModel(old,vision_encoder=RSSvNextPatchEncoderForTests(old.iris.image_token_dim))
    assert model.anchor_face_correspondence.component_semantic_context is None
    assert not any("component_semantic_context" in k for k in model.state_dict())
    with pytest.raises(ValueError,match="BUSTED_PRODUCT_V2_UNIFIED_ARCHITECTURE_REQUIRED"):
        RSSvNextUnifiedCharacterModel.new_busted_product_v2(
            vision_encoder=RSSvNextPatchEncoderForTests(old.iris.image_token_dim),config=old,
        )


def test_exact_historical_config_digest_projections_do_not_erase_new_policies():
    from dataclasses import asdict,replace
    import hashlib,json
    from models.rss_vnext.inference_checkpoint_v1 import (
        _load_config,_historical_config_defaults_v1,
    )
    from models.rss_vnext.model_config_archive_v1 import matches_model_config_digest_v1
    cfg=RSSvNextConfig.tiny_for_test()
    for defaults in _historical_config_defaults_v1():
        historical={k:v for k,v in asdict(cfg).items() if k not in defaults}
        digest=hashlib.sha256(json.dumps(historical,sort_keys=True,
            separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
        assert _load_config(historical)==cfg
        assert matches_model_config_digest_v1(cfg,digest)
        if "surface_conditioning_policy" in defaults:
            assert not matches_model_config_digest_v1(
                replace(cfg,surface_conditioning_policy="SURFACE_MEASURE_V1"),digest)
    partial=asdict(cfg)
    partial.pop("surface_conditioning_policy")
    with pytest.raises(RuntimeError,match="CONFIG_KEYS"):
        _load_config(partial)


def test_current_production_preset_and_launcher_pin_mstar_policies():
    from models.rss_vnext.product_real_pilot_structural_launcher_v1 import select_busted_product_e_mode_v2
    cfg=make_broad_humanoid_config_v2(RSSvNextConfig.tiny_for_test())
    assert cfg.skin_group_mixture_policy=="HUMANOID_RECIPROCAL_GEODESIC_V1"
    assert cfg.surface_conditioning_policy=="SURFACE_MEASURE_V1"
    assert cfg.skeleton_context_policy=="JOINT_CHAIN_PART_V1"
    assert cfg.material_address_policy=="QMAS_GEOMETRIC_GATE_V1"
    assert cfg.surface_geodesic_policy=="VERTEX_EDGE_V1"
    assert select_busted_product_e_mode_v2(cfg,None)
    # Explicit experimental solver remains selectable without silently changing
    # any of the other checkpoint-pinned policies.
    intrinsic=replace(cfg,surface_geodesic_policy="TRIANGLE_STEINER_V2")
    assert select_busted_product_e_mode_v2(intrinsic,None)
    for key,value in (
        ("surface_conditioning_policy","TOKEN_COUNT_V1"),
        ("skeleton_context_policy","LOCAL_JOINT_V1"),
        ("material_address_policy","GEOMETRIC_NEAREST_V1"),
        ("skin_group_mixture_policy","HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1"),
    ):
        with pytest.raises(ValueError,match="CHECKPOINT_ARCHITECTURE_DRIFT"):
            select_busted_product_e_mode_v2(replace(cfg,**{key:value}),None)


def test_surface_material_opacity_config_is_explicit_and_legacy_checkpoint_has_no_head():
    from dataclasses import asdict,replace
    from models.rss_vnext import RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    from models.rss_vnext.model_config_archive_v1 import matches_model_config_digest_v1
    import hashlib,json
    cfg=RSSvNextConfig.tiny_for_test()
    raw=asdict(cfg)
    for key in (*_PRE_RECORD_FIELDS,"surface_material_opacity_enabled"):
        raw.pop(key)
    old=_load_config(raw)
    assert old==cfg and not old.surface_material_opacity_enabled
    digest=hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(",",":"),
                                     ensure_ascii=True).encode()).hexdigest()
    assert matches_model_config_digest_v1(old,digest)
    enabled=replace(cfg,surface_material_opacity_enabled=True)
    assert not matches_model_config_digest_v1(enabled,digest)
    def build(c):
        return RSSvNextUnifiedCharacterModel(c,vision_encoder=RSSvNextPatchEncoderForTests(c.iris.image_token_dim))
    a,b=build(old),build(enabled)
    assert a.graphics_material_opacity is None
    assert b.graphics_material_opacity is not None
    assert {k for k in b.state_dict() if k not in a.state_dict()}=={
        "graphics_material_opacity.0.weight","graphics_material_opacity.0.bias",
        "graphics_material_opacity.1.weight","graphics_material_opacity.1.bias"}
    with pytest.raises(RuntimeError):
        b.load_state_dict(a.state_dict(),strict=True)


def test_record_config_migration_is_chronological_and_never_erases_active_trial():
    from dataclasses import asdict
    from models.rss_vnext.inference_checkpoint_v1 import _load_config

    base=RSSvNextConfig.tiny_for_test()
    raw=asdict(base)
    # A real pre-record checkpoint has all four fields absent.
    legacy={k:v for k,v in raw.items() if k not in _PRE_RECORD_FIELDS}
    assert _load_config(legacy)==base
    for key in _RECORD_FIELDS:
        with pytest.raises(RuntimeError,match="CONFIG_KEYS"):
            _load_config({k:v for k,v in raw.items() if k!=key})
    # A graph policy key in an otherwise pre-record archive is an
    # impossible hybrid, even when set to the legacy default.
    with pytest.raises(RuntimeError,match="CONFIG_KEYS"):
        _load_config({**legacy,"material_native_graph_readout_policy":"CAUSAL_JOINT_V1"})
    # A hybrid containing later record keys but missing earlier opacity
    # cannot be treated as a historical release.
    with pytest.raises(RuntimeError,match="CONFIG_KEYS"):
        _load_config({k:v for k,v in raw.items() if k!="surface_material_opacity_enabled"})
    trial=replace(base,tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_NATIVE_TRIAL_V7",
        material_record_cell_spacing=.25,material_record_max_vertices=32,
        material_record_code_width=24)
    trial.validate()
    assert _load_config(asdict(trial))==trial
    with pytest.raises(RuntimeError,match="CONFIG_INVALID"):
        _load_config({k:v for k,v in asdict(trial).items() if k not in _PRE_RECORD_FIELDS})


def test_v8_broad_morphology_and_independent_functions_are_checkpoint_pinned():
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import (
        LABELS_V8,KINDS_V8,TAXONOMY_V8_SHA256,uses_factorized_joint_functions_v8)
    from models.rss_vnext import RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
    base=replace(RSSvNextConfig.tiny_for_test(),tessa_surface_requirement="OPTIONAL_RESEARCH",
        material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24)
    cfg=make_broad_humanoid_config_v2(base)
    assert cfg.humanoid_auxiliary_class_labels==LABELS_V8
    assert LABELS_V8[:len(LABELS_V2)]==LABELS_V2
    assert LABELS_V8[-3:]==("sleeve","collar","face")
    assert cfg.humanoid_auxiliary_taxonomy_sha256==TAXONOMY_V8_SHA256
    assert uses_factorized_joint_functions_v8(cfg)
    old=replace(cfg,humanoid_auxiliary_class_labels=LABELS_V2,
        humanoid_auxiliary_class_kinds=KINDS_V2,
        humanoid_auxiliary_taxonomy_sha256=validate_broad_humanoid_v2().mechanical_taxonomy_sha256)
    assert not uses_factorized_joint_functions_v8(old)
    net=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    assert net.humanoid_auxiliary_joint_owner.function_head is not None
    assert net.humanoid_semantic_auxiliary.category_count==25


def test_v103_graph_policy_exact_default_migration_and_nondefault_identity():
    from dataclasses import asdict
    from hashlib import sha256
    import json
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    from models.rss_vnext.model_config_archive_v1 import matches_model_config_digest_v1
    from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
    base=make_busted_native_capacity_config_v8()
    old=asdict(base);del old["material_native_graph_readout_policy"]
    pin=sha256(json.dumps(old,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
    assert _load_config(old)==base
    assert matches_model_config_digest_v1(base,pin)
    new=replace(base,material_native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_V1")
    assert _load_config(asdict(new))==new
    assert new.axis_config().factorized_native_graph
    assert not matches_model_config_digest_v1(new,pin)
    with pytest.raises(RuntimeError,match="CONFIG_KEYS"):
        _load_config({k:v for k,v in asdict(new).items() if k!="material_pose_context_layers"})
