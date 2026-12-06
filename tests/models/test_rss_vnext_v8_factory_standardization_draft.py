from dataclasses import fields
import pytest
from models.rss_vnext.native_material_training_v1 import NativeMaterialWeightsV1
from models.rss_vnext.material_slr_v1 import ROLES,ROLES_V8
from tools.truth_foundry.review_v8_factory_coverage_v1 import (
    load_v8_standardization_draft_v1,review_v8_factory_coverage_v1)


def test_v8_draft_covers_weight_catalog_without_legacy_edge_face():
    c=load_v8_standardization_draft_v1()
    active={t for r in c["native_objective_routes"] for t in r["terms"]}
    assert active|set(c["legacy_native_weight_fields"])=={f.name for f in fields(NativeMaterialWeightsV1)}
    assert tuple(c["slr_roles"])==ROLES_V8
    assert tuple(c["legacy_slr_roles"])==ROLES
    assert c["legacy_native_weight_fields"]==["edge","face"]
    assert c["stages"][11]["decision"]=="REPLACE"
    assert not c["mandatory_dense_component_fields"]


def test_reported_source_coverage_does_not_admit_even_when_complete():
    c=load_v8_standardization_draft_v1()
    states={k:"QUALIFIED" for row in c["stages"] for k in row["channels"]}
    r=review_v8_factory_coverage_v1(states)
    assert all(p["reported_source_coverage_complete"] for p in r["profiles"].values())
    assert not r["training_admission"] and not r["registry_entries_issued"] and not r["factory_frozen"]
    states.pop("native_skin")
    r=review_v8_factory_coverage_v1(states)
    assert r["channel_status"]["native_skin"]=="UNKNOWN"
    assert r["native_objectives"]["skin"]["reported_missing"]=={"native_skin":"UNKNOWN"}
    assert not r["profiles"]["NATIVE_MATERIAL_RECONSTRUCTION_V1"]["reported_source_coverage_complete"]
    assert r["profiles"]["STAGE_A"]["reported_source_coverage_complete"]
    with pytest.raises(ValueError,match="STATUS_DOMAIN"):
        review_v8_factory_coverage_v1({"made_up":"QUALIFIED"})


def test_joint_function_and_vertex_morphology_have_independent_coverage():
    c=load_v8_standardization_draft_v1()
    r=review_v8_factory_coverage_v1({"native_joint_functions":"QUALIFIED","native_axis":"QUALIFIED"})
    assert r["native_objectives"]["joint_function"]["reported_missing"]=={}
    assert r["native_objectives"]["native_semantic"]["reported_missing"]=={"auxiliary_semantics":"UNKNOWN"}
    assert "auxiliary_semantics" not in r["native_objectives"]["aux_joint_owner"]["reported_missing"]
    assert not r["training_admission"]


def test_expanded_native_prerequisites_inherited_by_all_downstream_native_binders():
    c=load_v8_standardization_draft_v1()
    p={x["id"]:x for x in c["profiles"]}
    native=p["NATIVE_MATERIAL_RECONSTRUCTION_V1"]
    assert "reference_surface_quality" in native["required"]
    assert "native_reference_image_eligibility" not in native["required"]
    assert "native_reference_selection" in native["required"]
    for name in ("NATIVE_MATERIAL_STATIONARY_FSQ_V1",
                 "IMAGE_CONDITIONED_COUPLED_MATERIAL_FLOW_V1",
                 "IMAGE_CONDITIONED_NATIVE_OBSERVATION_POSE_V1",
                 "IMAGE_CONDITIONED_COUNTERFACTUAL_MATERIAL_EDIT_V1"):
        assert set(native["required"])<=set(p[name]["required"])
    states={k:"QUALIFIED" for row in c["stages"] for k in row["channels"]}
    states.pop("reference_surface_quality")
    r=review_v8_factory_coverage_v1(states,contract=c)
    for name in p:
        if name==native["id"] or name.startswith(("NATIVE_MATERIAL_STATIONARY","IMAGE_CONDITIONED")):
            assert r["profiles"][name]["reported_missing"]["reference_surface_quality"]=="UNKNOWN"
    assert r["profiles"]["STAGE_A"]["reported_source_coverage_complete"]


def test_partial_native_reference_and_model_derived_inputs_are_separate():
    c=load_v8_standardization_draft_v1()
    states={k:"QUALIFIED" for row in c["stages"] for k in row["channels"]}
    states.pop("native_reference_image_eligibility")
    r=review_v8_factory_coverage_v1(states,contract=c)
    assert r["profiles"]["NATIVE_MATERIAL_RECONSTRUCTION_V1"]["reported_source_prerequisites_complete"]
    for name in ("STAGE_A","STAGE_B","SHARED_H"):
        assert r["profiles"][name]["reported_source_missing"]=={"native_reference_image_eligibility":"UNKNOWN"}
    states["native_reference_image_eligibility"]="QUALIFIED"
    states.pop("generated_raw_condition")
    states.pop("generated_record_proposal")
    r=review_v8_factory_coverage_v1(states,contract=c)
    flow=r["profiles"]["IMAGE_CONDITIONED_COUPLED_MATERIAL_FLOW_V1"]
    assert flow["reported_source_prerequisites_complete"]
    assert not flow["reported_model_inputs_complete"]
    assert not flow["reported_source_coverage_complete"]
    assert not flow["training_admission"]


def test_new_pose_selection_required_without_image_eligibility_for_native_codec():
    c=load_v8_standardization_draft_v1()
    assert c["reference_pose_policy"]=="SOURCE_NATIVE_REFERENCE_V1"
    states={k:"QUALIFIED" for row in c["stages"] for k in row["channels"]}
    assert "full_canonical_reference_pose" not in states
    states.pop("native_reference_selection")
    r=review_v8_factory_coverage_v1(states,contract=c)
    assert all(p["reported_source_missing"]["native_reference_selection"]=="UNKNOWN"
               for p in r["profiles"].values())
    states["native_reference_selection"]="QUALIFIED"
    states.pop("native_reference_image_eligibility")
    r=review_v8_factory_coverage_v1(states,contract=c)
    for name in ("NATIVE_MATERIAL_RECONSTRUCTION_V1","NATIVE_MATERIAL_STATIONARY_FSQ_V1"):
        assert r["profiles"][name]["reported_source_prerequisites_complete"]
    for name,p in r["profiles"].items():
        if name not in ("NATIVE_MATERIAL_RECONSTRUCTION_V1","NATIVE_MATERIAL_STATIONARY_FSQ_V1"):
            assert p["reported_source_missing"]=={"native_reference_image_eligibility":"UNKNOWN"}
    assert not r["training_admission"]
    with pytest.raises(ValueError,match="STATUS_DOMAIN"):
        review_v8_factory_coverage_v1({"full_canonical_reference_pose":"QUALIFIED"},contract=c)
