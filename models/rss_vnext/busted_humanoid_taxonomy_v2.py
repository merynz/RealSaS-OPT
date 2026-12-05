from __future__ import annotations

"""BUSTED broad-humanoid V2: separate SLR and articulated-rig taxonomies.

These 22 mechanically supervised categories are a BUSTED design vocabulary,
NOT a claim that the published TailorRig dataset has these exact 21 labels.
They are deliberately versioned: their source-to-label mapping requires
independent qualified annotation before any positive semantic supervision.
Anatomical ownership does not imply a fixed joint count or production decoder.

SLR has four surface *roles*. It does not define four actual surfaces, forbid
multiple same-role instances, assign material stiffness, or prescribe draw order.
"""

from dataclasses import dataclass, replace

from .contracts import RSSvNextConfig
from .humanoid_body_template_alignment_v1 import template_identity_v1
from .humanoid_semantic_auxiliary_v1 import humanoid_taxonomy_sha256_v1

SCHEMA = "BUSTED.BroadHumanoidTaxonomy.v2"
SURFACE_ROLE_SCHEMA_V2 = "BUSTED.BroadHumanoidSLR.FourSurfaceRoles.v2"

# Surface identity and occlusion ordering are separate tensors/graphs.
SLR_ROLES_V2 = ("anatomy", "garment", "equipment", "hair_fur")
# Product V8 coarse semantic roles. Hair remains a mechanical morphology,
# not a mandatory fourth physical role: reviewed integument is anatomy;
# an independent removable hairstyle/headpiece is accessory.
SLR_ROLES_V8 = ("anatomy", "garment", "accessory")
SURFACE_ROLE_SCHEMA_V8 = "BUSTED.BroadHumanoidSLR.ThreeSurfaceRoles.v8"

# 11 BODY role regions, not an assertion that each body has eleven bones.
BODY_V2 = (
    "root_pelvis", "torso", "neck_head",
    "left_arm", "right_arm", "left_hand", "right_hand",
    "left_leg", "right_leg", "left_foot", "right_foot",
)

# 11 learnable auxiliary generators. Includes anatomical additions such as
# wings and tails; these are not automatically garments just because AXIS
# generates them beyond the standard humanoid reference role graph.
AUX_V2 = (
    "skirt", "cape", "garment_other", "hair", "wing", "tail",
    "extra_limb", "flexible_appendage", "horn", "ornament", "equipment",
)
LABELS_V2 = BODY_V2 + AUX_V2
KINDS_V2 = ("BODY",) * len(BODY_V2) + ("AUXILIARY",) * len(AUX_V2)
UNKNOWN_V2 = len(LABELS_V2)

# Preserve the original 22 positive ordinals; UNKNOWN is always the final
# output of its own checkpoint. V8 can express the TailorRig garment
# subregions and facial auxiliary structure, without equating anatomical
# head membership with an expression control.
AUX_V8 = AUX_V2 + ("sleeve", "collar", "face")
LABELS_V8 = BODY_V2 + AUX_V8
KINDS_V8 = ("BODY",) * len(BODY_V2) + ("AUXILIARY",) * len(AUX_V8)
TAXONOMY_V8_SHA256 = humanoid_taxonomy_sha256_v1(LABELS_V8, KINDS_V8)

def uses_factorized_joint_functions_v8(cfg):
    return (cfg.material_domain_policy == "ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            and cfg.humanoid_auxiliary_class_labels == LABELS_V8
            and cfg.humanoid_auxiliary_class_kinds == KINDS_V8
            and cfg.humanoid_auxiliary_taxonomy_sha256 == TAXONOMY_V8_SHA256)


# These are *admissible* SLR roles, not supervision. A helmet horn may be
# equipment while a natural horn may be anatomy. Never force the mapping
# into a neural hard mask without source/appearance qualification.
AUX_TO_SLR_CANDIDATES_V2 = {
    "skirt": ("garment",),
    "cape": ("garment",),
    "garment_other": ("garment",),
    "hair": ("hair_fur",),
    "wing": ("anatomy", "equipment"),
    "tail": ("anatomy", "equipment"),
    "extra_limb": ("anatomy",),
    "flexible_appendage": ("anatomy", "equipment", "hair_fur"),
    "horn": ("anatomy", "equipment"),
    "ornament": ("equipment", "hair_fur"),
    "equipment": ("equipment",),
}

# Semantic role *anchors* are anatomical references for retarget, not a
# deform skeleton. This tree is *only* role ancestry: physical helper/twist
# joint count between linked roles remains unknown and may be arbitrary.
ROLE_NAMES_V2 = (
    "pelvis", "lumbar", "chest", "neck", "head",
    "clavicle_l", "shoulder_l", "elbow_l", "wrist_l",
    "clavicle_r", "shoulder_r", "elbow_r", "wrist_r",
    "hip_l", "knee_l", "ankle_l",
    "hip_r", "knee_r", "ankle_r",
)
ROLE_PARENTS_V2 = (
    -1, 0, 1, 2, 3,
    2, 5, 6, 7,
    2, 9, 10, 11,
    0, 13, 14,
    0, 16, 17,
)
ROLE_REST_XYZ_V2 = (
    (0.0,-0.17,0.0),(0.0,0.00,0.0),(0.0,0.23,0.0),
    (0.0,0.40,0.0),(0.0,0.57,0.0),
    (-0.10,0.24,0.0),(-0.25,0.20,0.0),(-0.48,0.05,0.0),(-0.65,-0.09,0.0),
    (0.10,0.24,0.0),(0.25,0.20,0.0),(0.48,0.05,0.0),(0.65,-0.09,0.0),
    (-0.13,-0.20,0.0),(-0.15,-0.52,0.0),(-0.15,-0.85,0.0),
    (0.13,-0.20,0.0),(0.15,-0.52,0.0),(0.15,-0.85,0.0),
)


@dataclass(frozen=True)
class BroadHumanoidTaxonomyReceiptV2:
    schema: str
    slr_schema: str
    mechanical_taxonomy_sha256: str
    body_role_template_sha256: str
    slr_role_count: int
    body_category_count: int
    auxiliary_category_count: int
    source_labels_qualified: bool = False
    external_taxonomy_mapping_qualified: bool = False


def validate_broad_humanoid_v2() -> BroadHumanoidTaxonomyReceiptV2:
    if (
        len(SLR_ROLES_V2) != 4 or len(set(SLR_ROLES_V2)) != 4
        or len(BODY_V2) != 11 or len(AUX_V2) != 11
        or len(set(LABELS_V2)) != len(LABELS_V2)
        or len(ROLE_NAMES_V2) != len(ROLE_PARENTS_V2)
        or len(ROLE_NAMES_V2) != len(ROLE_REST_XYZ_V2)
        or set(AUX_TO_SLR_CANDIDATES_V2) != set(AUX_V2)
        or any(not set(v).issubset(SLR_ROLES_V2) or not v
               for v in AUX_TO_SLR_CANDIDATES_V2.values())
    ):
        raise ValueError("BUSTED_HUMANOID_V2_TAXONOMY_INTERNAL_DRIFT")
    mechanical = humanoid_taxonomy_sha256_v1(LABELS_V2, KINDS_V2)
    roles = template_identity_v1(ROLE_NAMES_V2, ROLE_PARENTS_V2, ROLE_REST_XYZ_V2)
    return BroadHumanoidTaxonomyReceiptV2(
        SCHEMA, SURFACE_ROLE_SCHEMA_V2, mechanical, roles,
        4, len(BODY_V2), len(AUX_V2),
    )


def make_broad_humanoid_config_v2(
    base: RSSvNextConfig | None = None,
) -> RSSvNextConfig:
    """One explicitly selected full-model architecture; new checkpoint needed.

    Old configurations remain loadable by their original class path. Do not
    describe this preset as a trained or GPU-qualified model. Stage-specific
    source admission remains governed by the real seeded trainer.
    """
    base = RSSvNextConfig() if base is None else base
    if not isinstance(base, RSSvNextConfig):
        raise TypeError("BUSTED_HUMANOID_V2_CONFIG_BASE_INVALID")
    receipt = validate_broad_humanoid_v2()
    v8=base.material_domain_policy=="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
    labels,kinds=(LABELS_V8,KINDS_V8) if v8 else (LABELS_V2,KINDS_V2)
    cfg = replace(
        base,
        semantic_role_names=SLR_ROLES_V8 if v8 else SLR_ROLES_V2,
        semantic_role_schema_id=SURFACE_ROLE_SCHEMA_V8 if v8 else SURFACE_ROLE_SCHEMA_V2,
        semantic_evidence_channels=len(SLR_ROLES_V8 if v8 else SLR_ROLES_V2),
        component_signed_field_enabled=True,
        humanoid_auxiliary_class_labels=labels,
        humanoid_auxiliary_class_kinds=kinds,
        humanoid_auxiliary_taxonomy_sha256=humanoid_taxonomy_sha256_v1(labels,kinds),
        humanoid_body_template_joint_names=ROLE_NAMES_V2,
        humanoid_body_template_parents=ROLE_PARENTS_V2,
        humanoid_body_template_reference_xyz=ROLE_REST_XYZ_V2,
        humanoid_body_template_sha256=receipt.body_role_template_sha256,
        skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION",
        skin_group_mixture_policy="HUMANOID_RECIPROCAL_GEODESIC_V1",
        axis_mechanical_part_policy="EMIT_SOURCE_QUALIFIED_PART_GRAPH_V1",
        control_max_seq=max(base.control_max_seq,4096),
        control_max_pointer_entities=max(base.control_max_pointer_entities,1024),
        axis_dense_joint_structure_boost=0.5,
        axis_dense_joint_threshold=64,
        axis_body_role_policy="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2",
        surface_conditioning_policy="SURFACE_MEASURE_V1",
        skeleton_context_policy="JOINT_CHAIN_PART_V1",
        material_address_policy="QMAS_GEOMETRIC_GATE_V1",
        attachment_face_conditioning_policy="COMPONENT_SLR_V2",
    )
    cfg.validate()
    return cfg


__all__ = [
    "SCHEMA", "SLR_ROLES_V2", "SURFACE_ROLE_SCHEMA_V2",
    "BODY_V2", "AUX_V2", "LABELS_V2", "KINDS_V2", "UNKNOWN_V2",
    "AUX_TO_SLR_CANDIDATES_V2", "ROLE_NAMES_V2", "ROLE_PARENTS_V2",
    "AUX_V8", "LABELS_V8", "KINDS_V8", "TAXONOMY_V8_SHA256", "uses_factorized_joint_functions_v8",
    "SLR_ROLES_V8", "SURFACE_ROLE_SCHEMA_V8",
    "ROLE_REST_XYZ_V2", "BroadHumanoidTaxonomyReceiptV2",
    "validate_broad_humanoid_v2", "make_broad_humanoid_config_v2",
]
