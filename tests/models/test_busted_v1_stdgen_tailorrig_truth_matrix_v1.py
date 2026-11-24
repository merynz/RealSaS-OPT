from __future__ import annotations

"""A 39-family source/optimizer/Compiler truth audit, not a source waiver."""
import json
from pathlib import Path
from types import SimpleNamespace

from models.rss_vnext.product_multitask_curriculum_v1 import (
    ProductSeededCurriculumV1,
)
from models.rss_vnext.product_axis_mira_seeded_training_v1 import (
    ProductSeededAXISMIRAWeightsV1,
)


ROOT=Path(__file__).resolve().parents[2]
MATRIX=ROOT/"canonical/BUSTED_V1_STDGEN_TAILORRIG_TRUTH_MATRIX_20261122.json"


def _source_matrix():
    data=json.loads(MATRIX.read_text(encoding="utf8"))
    assert data["schema"]=="BUSTED.HumanoidStdGENTailorRigIntegratedTruthMatrix.v1"
    assert data["training_admission"] is False
    assert data["model_release_admission"] is False
    rows=data["families"]
    assert len(rows)>=39
    names=[r["id"] for r in rows]
    assert len(names)==len(set(names))
    assert all(name.isupper() and name.replace("_","").isalnum() for name in names)
    assert all(
        (r["owner"] and r["phase"] and r["source_truth"]
         and r["training_objective"] and r["compiler_or_runtime_consumer"]
         and r["qualification"] and r["source_ready"] is False
         and r["real_gpu_verified"] is False
         and r["unseen_product_verified"] is False)
        for r in rows
    )
    return {r["id"]:r for r in rows}


def test_all_busted_v1_truth_families_are_explicit_and_non_admitting():
    rows=_source_matrix()
    for required in (
        "SOURCE_RIGHTS_LINEAGE",
        "TWO_ORIGINAL_RGBA",
        "STAGE_A_CANONICAL_VIEW_RGB",
        "STAGE_B_SIX_VIEW_NORMAL",
        "SOURCE_3D_SLR_QUERY",
        "SOURCE_LAYER_DEPTH_OCCLUSION",
        "SOURCE_MSTAR_MESH",
        "SOURCE_OPEN_COMPONENT_UDF",
        "SOURCE_EDITABLE_COMPONENT",
        "HUMANOID_TEMPLATE_IDENTITY",
        "HUMANOID_BODY_JOINT_XYZ",
        "HUMANOID_VERTEX_ANATOMICAL_LABEL",
        "HUMANOID_AUXILIARY_JOINT_CATEGORY",
        "HUMANOID_AUXILIARY_CHAIN_STRUCTURE",
        "HUMANOID_AUXILIARY_GENERATION_CONTROL",
        "SOURCE_NATIVE_CHAIN_TO_BONE",
        "SOURCE_NATIVE_GEODESIC_PATH",
        "SOURCE_NATIVE_POSED_LBS",
        "SOURCE_ANCHOR_ATTACHMENT",
        "SOURCE_SECONDARY_MOTION",
        "SOURCE_XPBD_MATERIAL_CONTACT",
        "SOURCE_POSED_RGBA_DEPTH_VISIBILITY",
        "SOURCE_RENDERER_PARITY",
        "SOURCE_EDIT_SAVE_REOPEN",
        "PRODUCTPROOF_UNSEEN",
    ):
        assert required in rows, required


def test_activated_humanoid_supervision_has_source_family_obligations():
    rows=_source_matrix()
    weights=ProductSeededAXISMIRAWeightsV1(
        axis_program=1.,source_skin=1.,posed_surface=1.,
        dynamic_surface=.25,hard_skin=.5,chain_skin=1.,
        humanoid_aux_semantic=.5,humanoid_body_alignment=1.,
        humanoid_aux_joint_owner=.25,
    )
    weights.validate()
    source=ProductSeededCurriculumV1(
        stage="SOURCE_POSED_CONSEQUENCE",
    ).required_source_teacher_families(
        semantic_weights=SimpleNamespace(
            patch_axes=1.,patch_risk=0.,surface_roles=1.,
            region_pairs=0.,typed_relations=0.,
        ),
        axis_mira_weights=weights,
        graphics_rgb_weight=1.,graphics_joint_ray_weight=1.,
        component_udf_weight=1.,anchor_face_weight=1.,
        mstar_pose_raster_weight=1.,native_layer_clearance_weight=1.,
        native_control_intervention_weight=1.,open_pin_vertex_weight=1.,
    )
    correspondence={
        "original_two_view_rgba":"TWO_ORIGINAL_RGBA",
        "generated_six_view_conditioning":"STAGE_B_SIX_VIEW_RGB",
        "seeded_mstar_surface":"SOURCE_MSTAR_MESH",
        "source_identity_and_rights":"SOURCE_RIGHTS_LINEAGE",
        "component_udf":"SOURCE_OPEN_COMPONENT_UDF",
        "original_patch_semantics":"SOURCE_2D_PATCH_SEMANTIC",
        "3d_surface_roles":"SOURCE_3D_SLR_QUERY",
        "original_visible_rgb":"SOURCE_NATIVE_RGB_FIRST_HIT",
        "source_3d_ray_rgb_alpha_layers":"SOURCE_3D_RGBA_RAYS",
        "source_native_pose_mstar_2d_raster":"SOURCE_POSED_RGBA_DEPTH_VISIBILITY",
        "source_native_open_hem_pin_vertices":"SOURCE_ANCHOR_ATTACHMENT",
        "source_native_one_control_intervention":"SOURCE_AUTHORED_CONTROL_INTERVENTION",
        "source_native_garment_body_pose_clearance":"SOURCE_NATIVE_GARMENT_CLEARANCE",
        "native_axis_rig":"SOURCE_RIG_CAUSAL_PROGRAM",
        "native_mstar_skin_transport":"SOURCE_NATIVE_SKIN",
        "native_humanoid_body_template_alignment":"HUMANOID_BODY_JOINT_XYZ",
        "native_humanoid_vertex_semantics":"HUMANOID_VERTEX_ANATOMICAL_LABEL",
        "native_auxiliary_joint_owner":"HUMANOID_AUXILIARY_JOINT_CATEGORY",
        "native_joint_chain_partition":"HUMANOID_AUXILIARY_CHAIN_STRUCTURE",
        "native_lbs_pose_consequence":"SOURCE_NATIVE_POSED_LBS",
        "native_attachment_face":"SOURCE_ANCHOR_ATTACHMENT",
    }
    assert set(source)==set(correspondence), sorted(set(source)^set(correspondence))
    for family,canonical in correspondence.items():
        assert canonical in rows, family
        assert source[family]["authority"].strip()
        assert source[family]["purpose"].strip()


def test_owner_and_stage_are_not_overloaded_between_stdgen_and_tailorrig():
    rows=_source_matrix()
    assert rows["SOURCE_3D_SLR_QUERY"]["owner"].startswith("IRIS")
    assert rows["HUMANOID_VERTEX_ANATOMICAL_LABEL"]["owner"].startswith("AXIS")
    assert rows["SOURCE_EDITABLE_COMPONENT"]["owner"].startswith("Compiler")
    assert "no 2D drawable target" in rows["SOURCE_EDITABLE_COMPONENT"]["training_objective"]
    assert rows["SOURCE_SECONDARY_MOTION"]["owner"]=="Mechanics"
    assert rows["SOURCE_XPBD_MATERIAL_CONTACT"]["owner"]=="Physics"
    assert "MIRA" in rows["SOURCE_NATIVE_CHAIN_TO_BONE"]["owner"]


def test_part_supervision_contract_explicitly_lists_reviewed_graph_and_derived_influence():
    rows=_source_matrix()
    weights=ProductSeededAXISMIRAWeightsV1(
        axis_program=1.,source_skin=1.,chain_skin=1.,
        humanoid_aux_semantic=.5,humanoid_body_alignment=1.,
        humanoid_aux_joint_owner=.5,humanoid_aux_part_category=.5,
    )
    source=ProductSeededCurriculumV1(
        stage="AXIS_MIRA_MSTAR_BINDING",
    ).required_source_teacher_families(
        semantic_weights=SimpleNamespace(
            patch_axes=0.,patch_risk=0.,surface_roles=0.,
            region_pairs=0.,typed_relations=0.,
        ),
        axis_mira_weights=weights,graphics_rgb_weight=0.,
        graphics_joint_ray_weight=0.,component_udf_weight=0.,
        anchor_face_weight=0.,
    )
    assert "native_mechanical_part_program" in source
    assert "native_component_part_deform_influence" in source
    assert "SOURCE_MECHANICAL_PART_PROGRAM" in rows
    assert "SOURCE_COMPONENT_PART_DEFORM_INFLUENCE" in rows
    assert "SOURCE_EDITABLE_DRAWABLE" not in rows
