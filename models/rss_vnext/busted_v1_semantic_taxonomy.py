from __future__ import annotations

"""BUSTED-specific TailorRig-derived body/aux category ABI, not dataset GT.

This is an engineering checkpoint vocabulary freeze, NOT a claim to reproduce
TailorRig's exact published 21 category names or to have qualified labels.
Separately supervised SLR uses semantic_geometry_prior.py four-way roles.
"""
from .humanoid_semantic_auxiliary_v1 import humanoid_taxonomy_sha256_v1

BODY_CLASSES_V1 = (
    "root_pelvis", "torso", "neck_head",
    "left_arm", "right_arm", "left_hand", "right_hand",
    "left_leg", "right_leg", "left_foot", "right_foot",
)
AUX_CLASSES_V1 = (
    "garment", "hair", "wing", "tail", "extra_limb",
    "flexible_appendage", "ornament", "equipment",
)
LABELS_V1 = BODY_CLASSES_V1 + AUX_CLASSES_V1
KINDS_V1 = ("BODY",) * len(BODY_CLASSES_V1) + (
    "AUXILIARY",) * len(AUX_CLASSES_V1)
TAXONOMY_SHA256_V1 = (
    "acf8ef6c25ce870562b0e20e214c03693ba3450f7946acd4c62e1665ace65168"
)
UNKNOWN_CLASS_INDEX_V1 = len(LABELS_V1)
CATEGORY_NOT_A_COMPILER_ATTACHMENT = True


def validate_busted_v1_taxonomy() -> str:
    digest = humanoid_taxonomy_sha256_v1(LABELS_V1, KINDS_V1)
    if digest != TAXONOMY_SHA256_V1:
        raise RuntimeError("BUSTED_V1_CATEGORY_SCHEMA_INDEX_DRIFT")
    return digest


__all__ = [
    "BODY_CLASSES_V1", "AUX_CLASSES_V1", "LABELS_V1", "KINDS_V1",
    "TAXONOMY_SHA256_V1", "UNKNOWN_CLASS_INDEX_V1",
    "validate_busted_v1_taxonomy",
]
