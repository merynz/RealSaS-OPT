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
    assert receipt.tailorrig_exact_21_mapping_qualified is False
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
    assert cfg.skin_group_mixture_policy=="HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1"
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


def test_busted_v2_is_not_claimed_as_exact_published_tailorrig_labels():
    assert len(BODY_V2)==11
    assert len(AUX_V2)==11
    assert "wing" in AUX_V2
    # Versioned BUSTED ontology, not invented exact source label rights.
    assert not validate_broad_humanoid_v2().tailorrig_exact_21_mapping_qualified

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
    assert net.mira.tailorrig_hierarchical is not None
    assert net.mira.chain_mixture is None
    assert net.axis.config.max_pointer_entities>=1024
    assert net.humanoid_body_aligner.template.joint_count==len(ROLE_NAMES_V2)

