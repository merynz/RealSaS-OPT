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
