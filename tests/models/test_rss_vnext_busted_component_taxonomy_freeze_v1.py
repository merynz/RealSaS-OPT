from __future__ import annotations

from models.rss_vnext.busted_v1_semantic_taxonomy import (
    BODY_CLASSES_V1, AUX_CLASSES_V1, LABELS_V1, KINDS_V1,
    TAXONOMY_SHA256_V1, UNKNOWN_CLASS_INDEX_V1, validate_busted_v1_taxonomy,
)
from models.rss_vnext.semantic_geometry_prior import realsas_style_generic_schema
from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
    humanoid_taxonomy_sha256_v1,
)
from compiler.realsas_compiler_core.component_attachment_contract_v1 import (
    PRESENTATION_ROLES, COMPONENT_KINDS,
)


def test_humanoid_v1_class_index_and_unknown_freeze():
    assert len(BODY_CLASSES_V1) == 11
    assert len(AUX_CLASSES_V1) == 8
    assert UNKNOWN_CLASS_INDEX_V1 == 19
    assert KINDS_V1 == ("BODY",) * 11 + ("AUXILIARY",) * 8
    assert validate_busted_v1_taxonomy() == TAXONOMY_SHA256_V1
    assert humanoid_taxonomy_sha256_v1(LABELS_V1, KINDS_V1) == TAXONOMY_SHA256_V1


def test_presentation_roles_are_not_component_or_joint_classes():
    assert realsas_style_generic_schema().roles == PRESENTATION_ROLES
    assert not set(PRESENTATION_ROLES).intersection(LABELS_V1)
    assert "EQUIPMENT" in COMPONENT_KINDS
    assert "equipment" in AUX_CLASSES_V1
    assert "sword" not in LABELS_V1
    assert "shield" not in LABELS_V1
    assert "wing" in LABELS_V1
    assert "UNKNOWN" not in LABELS_V1


def test_no_authority_implied_by_frozen_category_vocabulary():
    # A taxonomy/index policy is not a teacher mask, a source review,
    # a generated rig program, a socket, or evidence of learned performance.
    assert all(isinstance(x, str) for x in LABELS_V1)
    assert len(set(LABELS_V1)) == len(LABELS_V1)
