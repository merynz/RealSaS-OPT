from __future__ import annotations

"""Machine-readable, trainer-enforced curriculum and source-truth obligations.

The five *macro* training domains are canonical diffusion, multiview diffusion,
S-LRM, embedded MIRA codec, and seeded unified structural reconstruction.
This schema selects SUBPHASES only within that last domain. It is not a new
ModelRelease or inference-time network, and it does not auto-create teachers.
"""
from dataclasses import asdict, dataclass
from typing import Mapping

SCHEMA = "RealSaS.RSSvNext.ProductSeededCurriculum.v1"
STAGES = frozenset({
    "COMPATIBILITY_UNSCHEDULED",
    "MSTAR_GEOMETRY_BOOTSTRAP",
    "IRIS_GEOMETRY_SLR_GRAPHICS",
    "AXIS_MIRA_MSTAR_BINDING",
    "SOURCE_POSED_CONSEQUENCE",
    "FULL_SHARED_H_FINETUNE",
})


@dataclass(frozen=True)
class ProductSeededCurriculumV1:
    stage: str = "COMPATIBILITY_UNSCHEDULED"

    def validate(
        self, *, seeded_mode: bool, semantic_weights,
        axis_mira_weights, graphics_rgb_weight: float,
        graphics_joint_ray_weight: float, component_udf_weight: float,
        anchor_face_weight: float,
        mstar_pose_raster_weight: float = 0.,
        native_layer_clearance_weight: float = 0.,
        native_control_intervention_weight: float = 0.,
        open_pin_vertex_weight: float = 0.,
    ) -> None:
        if self.stage not in STAGES:
            raise ValueError("RSS_VNEXT_CURRICULUM_STAGE_INVALID")
        if mstar_pose_raster_weight > 0 and (
            not seeded_mode or axis_mira_weights.posed_surface <= 0
        ):
            raise ValueError("RSS_VNEXT_CURRICULUM_POSED_MSTAR_REQUIRES_NATIVE_POSE")
        if native_layer_clearance_weight > 0 and (
            not seeded_mode or axis_mira_weights.posed_surface <= 0
            or axis_mira_weights.source_skin <= 0
        ):
            raise ValueError("RSS_VNEXT_CURRICULUM_LAYER_CLEARANCE_REQUIRES_NATIVE_POSE")
        if native_control_intervention_weight > 0 and (
            not seeded_mode or axis_mira_weights.posed_surface <= 0
            or axis_mira_weights.source_skin <= 0
        ):
            raise ValueError("RSS_VNEXT_CURRICULUM_CONTROL_INTERVENTION_NEEDS_NATIVE_POSES")
        if open_pin_vertex_weight > 0 and (
            not seeded_mode or not axis_mira_weights.enabled
            or anchor_face_weight <= 0
        ):
            raise ValueError("RSS_VNEXT_CURRICULUM_OPEN_PIN_NEEDS_SOURCE_ANCHOR")
        humanoid_training_active=any((
            axis_mira_weights.humanoid_aux_semantic>0,
            axis_mira_weights.humanoid_body_alignment>0,
            axis_mira_weights.humanoid_aux_joint_owner>0,
        ))
        if humanoid_training_active and self.stage not in (
            "AXIS_MIRA_MSTAR_BINDING","SOURCE_POSED_CONSEQUENCE",
            "FULL_SHARED_H_FINETUNE",
        ):
            raise ValueError("RSS_VNEXT_HUMANOID_MECHANICS_UNSCHEDULED_STAGE_FORBIDDEN")
        if self.stage == "COMPATIBILITY_UNSCHEDULED":
            return
        if not seeded_mode:
            raise ValueError("RSS_VNEXT_CURRICULUM_REQUIRES_PRODUCT_SEEDED")
        sem = (
            semantic_weights.patch_axes + semantic_weights.patch_risk
            + semantic_weights.surface_roles + semantic_weights.region_pairs
            + semantic_weights.typed_relations
        ) > 0
        rgb = (graphics_rgb_weight > 0 or graphics_joint_ray_weight > 0
               or mstar_pose_raster_weight > 0)
        axis = axis_mira_weights.axis_program > 0
        posed = (
            axis_mira_weights.posed_surface > 0
            or axis_mira_weights.dynamic_surface > 0
        )
        if self.stage == "MSTAR_GEOMETRY_BOOTSTRAP":
            allowed = not sem and not rgb and not axis and anchor_face_weight == 0
        elif self.stage == "IRIS_GEOMETRY_SLR_GRAPHICS":
            # Gradients are jointly sourced from 3D SLR + original source ray
            # targets, never diffusion pseudo-ground-truth.
            allowed = sem and rgb and not axis and anchor_face_weight == 0
        elif self.stage == "AXIS_MIRA_MSTAR_BINDING":
            allowed = (
                axis and (axis_mira_weights.source_skin > 0 or axis_mira_weights.source_r3_skin > 0)
                and not posed and anchor_face_weight >= 0
            )
        elif self.stage == "SOURCE_POSED_CONSEQUENCE":
            allowed = (
                axis and axis_mira_weights.source_skin > 0
                and posed
            )
        elif self.stage == "FULL_SHARED_H_FINETUNE":
            allowed = sem and rgb and axis and posed
        else:
            raise AssertionError("Unexpected curriculum stage")
        if not allowed:
            raise ValueError(
                "RSS_VNEXT_CURRICULUM_OBJECTIVE_STAGE_MISMATCH:" + self.stage
            )

    def required_source_teacher_families(
        self, *, semantic_weights, axis_mira_weights,
        graphics_rgb_weight: float, graphics_joint_ray_weight: float,
        component_udf_weight: float, anchor_face_weight: float,
        mstar_pose_raster_weight: float = 0.,
        native_layer_clearance_weight: float = 0.,
        native_control_intervention_weight: float = 0.,
        open_pin_vertex_weight: float = 0.,
    ) -> dict[str, Mapping[str, str]]:
        """Loss->foundry witness; source observable != generated hypothesis.

        These requirements are conditional on ACTIVE objectives; per-asset
        qualification masks remain mandatory. The catalog is not a coverage
        claim and cannot override the exact source-receipt validators.
        """
        result: dict[str, Mapping[str, str]] = {
            "original_two_view_rgba": {
                "authority": "ORIGINAL_SOURCE_BYTES_ONLY",
                "purpose": "Student observations; source camera never inferred",
            },
            "generated_six_view_conditioning": {
                "authority": "PINNED_GENERATOR_HYPOTHESES_NOT_TEACHER",
                "purpose": "Student H(x) conditioning and exact checkpoint identity",
            },
            "seeded_mstar_surface": {
                "authority": "SOURCE_NATIVE_FACE_BARYCENTRIC_NORMAL_LAYER",
                "purpose": "Qualified mesh geometry/normal/topology targets",
            },
            "source_identity_and_rights": {
                "authority": "INDEPENDENT_SOURCE_LINEAGE_LICENSE_RECEIPT",
                "purpose": "Asset family and allowed train/val/unseen use",
            },
        }
        if component_udf_weight > 0:
            result["component_udf"] = {
                "authority": "SOURCE_NATIVE_OPEN_OR_COMPONENT_DOMAIN",
                "purpose": "Unsigned distance and component mask; never fake global sign",
            }
        if semantic_weights.patch_axes or semantic_weights.patch_risk:
            result["original_patch_semantics"] = {
                "authority": "SOURCE_2D_PATCH_AXIS_QUALIFIED",
                "purpose": "Original image evidence; unknown per-axis mask",
            }
        if semantic_weights.surface_roles:
            result["3d_surface_roles"] = {
                "authority": "SOURCE_3D_QUERY_ADDRESS_QUALIFIED",
                "purpose": "SLR surface/layer roles; no physical material inference",
            }
        if semantic_weights.region_pairs:
            result["3d_region_co_membership"] = {
                "authority": "SOURCE_3D_REGION_PAIR_QUALIFIED",
                "purpose": "Same source region only; not drawable/contact",
            }
        if semantic_weights.typed_relations:
            result["research_typed_relations"] = {
                "authority": "RESEARCH_ONLY_NOT_PRODUCT",
                "purpose": "Never require in default product curriculum",
            }
        if graphics_rgb_weight > 0:
            result["original_visible_rgb"] = {
                "authority": "SOURCE_FIRST_HIT_RGB_RAYS_VISIBILITY_MASK",
                "purpose": "View-conditioned RGB; not hidden UV/alpha truth",
            }
        if graphics_joint_ray_weight > 0:
            result["source_3d_ray_rgb_alpha_layers"] = {
                "authority": "SOURCE_3D_RENDERED_RAY_STACK_AND_LAYER_MASK",
                "purpose": "Joint color/opacity/visibility and SLR peeled targets",
            }
        if mstar_pose_raster_weight > 0:
            result["source_native_pose_mstar_2d_raster"] = {
                "authority": "SOURCE_NATIVE_POSE_ZBUFFER_RGB_ALPHA_CAMERA_AND_MSTAR_ADDRESS",
                "purpose": "Canonical-material first-hit M* posed raster; no teacher RGB into H",
            }
        if open_pin_vertex_weight > 0:
            result["source_native_open_hem_pin_vertices"] = {
                "authority": "INDEPENDENT_NATIVE_OPEN_HEM_PINS_WITH_HOST_INTERVENTION",
                "purpose": "Per-vertex M* pin support; no model-nearest labels or automatic XPBD",
            }
        if native_control_intervention_weight > 0:
            result["source_native_one_control_intervention"] = {
                "authority": "SOURCE_AUTHORED_ONE_CONTROL_BASELINE_AND_RESPONSE_POSES",
                "purpose": "Verified changed joints, responding/protected final M* vertices, no motion leakage",
            }
        if native_layer_clearance_weight > 0:
            result["source_native_garment_body_pose_clearance"] = {
                "authority": "SOURCE_OUTWARD_SIGNED_BODY_NATIVE_BARYCENTRIC_POSE_PAIRS",
                "purpose": "Keep same-M* cloth/body positional separation; NOT XPBD material or contact",
            }
        if axis_mira_weights.enabled:
            result["native_axis_rig"] = {
                "authority": "SOURCE_NATIVE_JOINT_ORDER_PARENT_FRAMES",
                "purpose": "AXIS causal sequence on SAME final M*",
            }
        if (
            axis_mira_weights.source_skin > 0
            or axis_mira_weights.hard_skin > 0
            or axis_mira_weights.chain_skin > 0
            or axis_mira_weights.posed_surface > 0
            or axis_mira_weights.source_skin_kl > 0
            or axis_mira_weights.dynamic_surface > 0
        ):
            result["native_mstar_skin_transport"] = {
                "authority": "SOURCE_FACE_BARYCENTRIC_JOINT_ORDER_MATCHED",
                "purpose": "Source skin weights on final M*; no nearest relabel",
            }
        if axis_mira_weights.source_r3_skin > 0:
            result["native_r3_skin_field"]={
                "authority":"SOURCE_NATIVE_FACE_BARYCENTRIC_R3_SKIN_WITH_JOINT_ORDER",
                "purpose":"Native indexed KL, sparse skin, maximal-chain KL and three derived rotation-probe LBS poses; no authored motion claim",
            }
        if axis_mira_weights.native_authored_pose > 0:
            result["native_indexed_authored_pose"]={
                "authority":"INDEPENDENT_NATIVE_VERTEX_POSES_AND_SOURCE_SKIN_MATRICES",
                "purpose":"Actual source-pose loss on indexed native field; no candidate correspondence or student rig claim",
            }
        if axis_mira_weights.humanoid_body_alignment > 0:
            result["native_humanoid_body_template_alignment"]={
                "authority":"SOURCE_REVIEWED_NATIVE_JOINT_LOCATIONS_TEMPLATE_ID_MSTAR",
                "purpose":"Teach body joint positions and bone-axis projection without changing parent topology; source xyz only in loss",
            }
        if axis_mira_weights.humanoid_aux_semantic > 0:
            result["native_humanoid_vertex_semantics"]={
                "authority":"LICENSED_REVIEWED_NATIVE_VERTEX_LABELS_ON_FINAL_MSTAR",
                "purpose":"BODY/AUX vocabulary pin, UNKNOWN masks, model-predicted semantic conditioning only",
            }
        if axis_mira_weights.humanoid_aux_joint_owner > 0:
            result["native_auxiliary_joint_owner"]={
                "authority":"REVIEWED_NATIVE_AUX_JOINT_LABEL_AND_QUALIFIED_MECHANICAL_PART_GRAPH",
                "purpose":"Assign proposed auxiliary joint class without inventing host attachment/socket or XPBD",
            }
        if axis_mira_weights.humanoid_aux_part_category > 0:
            result["native_mechanical_part_program"]={
                "authority":"SOURCE_NATIVE_REVIEWED_MULTI_CHAIN_PART_PROGRAM_AND_AUX_LABELS",
                "purpose":"Causal PART ordinals, exact chain paths and native joint category; not component ownership",
            }
            result["native_component_part_deform_influence"]={
                "authority":"QUALIFIED_NATIVE_MSTAR_SKIN_AND_CAUSAL_PART_MEMBERSHIP",
                "purpose":"Area-weighted component-PART skin mass and conditional attention supervision; derive from admitted skin, no extra ownership label",
            }
        if axis_mira_weights.chain_skin > 0:
            result["native_joint_chain_partition"] = {
                "authority": "SOURCE_NATIVE_ANCESTRAL_CHAIN_AND_VERTEX_MASK",
                "purpose": "Chain mass and conditional skin; UNKNOWN masked",
            }
        if (
            axis_mira_weights.posed_surface > 0
            or axis_mira_weights.dynamic_surface > 0
        ):
            result["native_lbs_pose_consequence"] = {
                "authority": "SOURCE_NATIVE_LBS_POSES_AND_MSTAR_SAMPLE_MASK",
                "purpose": "Joint matrices, posed vertices, strain and fold evidence",
            }
        if axis_mira_weights.student_pivot_fk>0:
            result["native_rigid_rotation_pivot_replay"]={
                "authority":"DERIVED_FROM_ADMITTED_NATIVE_MATRICES_JOINT_ORDER_AND_SKIN",
                "purpose":"Validate rigid rotation replay and report excluded poses; no new source labels or free-running control correspondence",
            }
        if axis_mira_weights.profiled_skin>0:
            result["native_conditional_skin_profile"]={
                "authority":"DERIVED_FROM_ADMITTED_NATIVE_MSTAR_SKIN_AND_POSE",
                "purpose":"Dense simplex relaxation and numerical dual gap; no new teacher or product admission",
            }
        if anchor_face_weight > 0:
            result["native_attachment_face"] = {
                "authority": "SOURCE_NATIVE_DIRECTED_ANCHOR_FACE",
                "purpose": "Attachment witness, not inferred from geometry proximity",
            }
        return result

    def compiler_acceptance_gaps(
        self, *, mstar_pose_raster_weight: float = 0.,
        native_layer_clearance_weight: float = 0.,
        native_control_intervention_weight: float = 0.,
        open_pin_vertex_weight: float = 0.,
    ) -> tuple[str, ...]:
        """Not extra source truths. Do not silently train what cannot be known."""
        return (
            ("POSED_MSTAR_STAGE3_TEACHER_FORCED_NOT_POST_XPBD_OR_FREE_RUNNING"
             if mstar_pose_raster_weight > 0 else
             "PRODUCT_MSTAR_STAGE3_NATIVE_MOVING_RGBA_RASTER_NOT_CONNECTED"),
            ("CONTROL_INTERVENTION_TEACHER_FORCED_NOT_UNSEEN_FREE_RUNNING"
             if native_control_intervention_weight>0 else
             "UNSEEN_TWO_SOURCE_FREE_RUNNING_MSTAR_AXIS_MIRA_NOT_QUALIFIED"),
            ("SOURCE_NATIVE_GARMENT_CLEARANCE_TEACHER_FORCED_NOT_XPBD_CONTACT"
             if native_layer_clearance_weight>0 else
             "GARMENT_BODY_CLEARANCE_AND_POST_PHYSICS_RASTER_NOT_QUALIFIED"),
            "XPBD_MATERIAL_PINS_CONTACT_REQUIRE_AUTHORED_SOURCE_OR_POLICY",
            "HUMANOID_BODY_TEMPLATE_SOURCE_FREE_ALIGNMENT_AND_AUX_OWNERSHIP_UNSEEN_PROOF_OPEN",
            "WING_CAPE_GARMENT_SECONDARY_PHYSICS_ONLY_AFTER_QUALIFIED_HOST_AND_CONTACT_PROOF",
            "FINAL_PRODUCTPROOF_SOURCE_AND_RUNTIME_ADMISSION_OPEN",
        )


__all__ = ["SCHEMA", "STAGES", "ProductSeededCurriculumV1"]
