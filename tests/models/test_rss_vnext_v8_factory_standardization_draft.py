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


def test_four_worker_scope_reducer_counts_actors_not_views_or_qualification():
    from tools.truth_foundry.review_v8_factory_coverage_v1 import (
        build_v8_worker_scope_v1,build_v8_worker_report_v1,reduce_v8_worker_reports_v1)
    rows=[dict(actor_key=k,source_asset_sha256=h*64,family_key=k,split=s,shard=sh)
        for k,h,s,sh in (("pieta","a","TRAIN","A"),("knight","b","TRAIN","B"),
            ("val","c","VAL","C"),("missing","d","TRAIN","D"))]
    args=dict(manifest_sha256="e"*64,repository_commit="f"*40,assignments=rows)
    scope=build_v8_worker_scope_v1(**args)
    assert scope==build_v8_worker_scope_v1(**dict(args,assignments=list(reversed(rows))))
    c=load_v8_standardization_draft_v1()
    profile=next(p for p in c["profiles"] if p["id"]=="NATIVE_MATERIAL_RECONSTRUCTION_V1")
    chans={k:dict(status="CANDIDATE",evidence_sha256=["1"*64,"2"*64],reason=None)
        for k in profile["required"]}
    def report(i,channels=chans):
        a=rows[i]
        return build_v8_worker_report_v1(scope=scope,shard=a["shard"],rows=[
            dict(actor_key=a["actor_key"],source_asset_sha256=a["source_asset_sha256"],channels=channels)])
    a,b,v=report(0),report(1,{}),report(2)
    r=reduce_v8_worker_reports_v1(scope=scope,reports=[a,b,v])
    assert r["missing_actor_keys"]==["missing"] and r["reported_actor_count"]==3
    assert r["channel_counts_by_split"]["TRAIN"]["native_skin"]==dict(
        CANDIDATE=1,UNKNOWN=1,UNAVAILABLE=0,REJECTED=0,NOT_REPORTED=1)
    assert r["train_source_profile_candidate_counts"][profile["id"]]==1
    assert r["qualified_expert_supervision_counts"] is None and not r["training_admission"]
    with pytest.raises(ValueError,match="DUPLICATE_SHARD"):
        reduce_v8_worker_reports_v1(scope=scope,reports=[a,a])
    with pytest.raises(ValueError,match="FAMILY_LEAK"):
        build_v8_worker_scope_v1(**dict(args,assignments=[rows[0],dict(rows[2],family_key="pieta")]))
    with pytest.raises(ValueError,match="DUPLICATE"):
        build_v8_worker_scope_v1(**dict(args,assignments=[rows[0],dict(rows[1],source_asset_sha256="a"*64)]))
    with pytest.raises(ValueError,match="CHANNEL_EVIDENCE"):
        report(0,{"native_skin":dict(status="QUALIFIED",evidence_sha256=["1"*64],reason=None)})
    with pytest.raises(ValueError,match="REPORT_ACTOR"):
        build_v8_worker_report_v1(scope=scope,shard="B",rows=a["rows"])
    bad=dict(a,report_sha256="0"*64)
    with pytest.raises(ValueError,match="REPORT_DRIFT"):
        reduce_v8_worker_reports_v1(scope=scope,reports=[bad])

def test_worker_delivery_rehashes_payload_and_projects_existing_report(tmp_path):
    from tools.truth_foundry.review_v8_factory_coverage_v1 import (
        build_v8_worker_scope_v1,build_v8_actor_delivery_v1,verify_v8_actor_delivery_v1,
        build_v8_worker_report_from_deliveries_v1,reduce_v8_worker_reports_v1)
    c=load_v8_standardization_draft_v1()
    scope=build_v8_worker_scope_v1(manifest_sha256='e'*64,repository_commit='f'*40,
        assignments=[dict(actor_key='actor',source_asset_sha256='a'*64,family_key='family',split='TRAIN',shard='A')],contract=c)
    channels={x:dict(status='UNKNOWN',files=[],reason='NOT_MEASURED') for s in c['stages'] for x in s['channels']
        if x not in c['coverage_inventory_policy']['model_derived_channels'] and x!='qualification'}
    (tmp_path/'source.bin').write_bytes(b'example payload')
    (tmp_path/'diagnostic.txt').write_bytes(b'not supervision')
    channels['source_scene']=dict(status='CANDIDATE',files=['source.bin'],reason=None)
    channels['native_skin']=dict(status='CANDIDATE',files=['source.bin'],reason=None)
    kw=dict(scope=scope,actor_key='actor',root=tmp_path,channels=channels,diagnostics=['diagnostic.txt'],
            max_bytes=1024,contract=c)
    d=build_v8_actor_delivery_v1(**kw)
    assert d['total_bytes']==len(b'example payload')+len(b'not supervision')
    assert verify_v8_actor_delivery_v1(scope=scope,root=tmp_path,delivery=d,max_bytes=1024,contract=c)==d['worker_row']
    r=build_v8_worker_report_from_deliveries_v1(scope=scope,shard='A',deliveries=[(tmp_path,d)],max_bytes_per_actor=1024,contract=c)
    coverage=reduce_v8_worker_reports_v1(scope=scope,reports=[r],contract=c)
    assert coverage['channel_counts_by_split']['TRAIN']['native_skin']['CANDIDATE']==1
    assert coverage['qualified_expert_supervision_counts'] is None and not d['training_admission']
    with pytest.raises(ValueError,match='REPORT_ACTOR'):
        build_v8_worker_report_from_deliveries_v1(scope=scope,shard='B',deliveries=[(tmp_path,d)],max_bytes_per_actor=1024,contract=c)
    (tmp_path/'source.bin').write_bytes(b'modified')
    with pytest.raises(ValueError,match='DELIVERY_DRIFT'):
        verify_v8_actor_delivery_v1(scope=scope,root=tmp_path,delivery=d,max_bytes=1024,contract=c)
    with pytest.raises(ValueError,match='BYTE_BUDGET'):
        build_v8_actor_delivery_v1(**dict(kw,max_bytes=1))
    with pytest.raises(ValueError,match='DELIVERY_DOMAIN'):
        build_v8_actor_delivery_v1(**dict(kw,channels={}))
    with pytest.raises(ValueError,match='DELIVERY_DOMAIN'):
        build_v8_actor_delivery_v1(**dict(kw,channels=dict(channels,generated_raw_condition=channels['native_skin'])))
    with pytest.raises(ValueError,match='DELIVERY_REFERENCE_REQUIRED'):
        build_v8_actor_delivery_v1(**dict(kw,channels=dict(channels,reference_pose=channels['native_skin'])))
    with pytest.raises(ValueError,match='DELIVERY_DIAGNOSTIC_AS_CANDIDATE'):
        build_v8_actor_delivery_v1(**dict(kw,diagnostics=['source.bin']))
    (tmp_path/'alias.bin').write_bytes(b'modified')
    with pytest.raises(ValueError,match='DELIVERY_DIAGNOSTIC_AS_CANDIDATE'):
        build_v8_actor_delivery_v1(**dict(kw,diagnostics=['alias.bin']))
    with pytest.raises(ValueError,match='DELIVERY_PATH'):
        build_v8_actor_delivery_v1(**dict(kw,diagnostics=['../outside']))
    (tmp_path/'symlink.bin').symlink_to(tmp_path/'source.bin')
    with pytest.raises(ValueError,match='DELIVERY_SYMLINK'):
        build_v8_actor_delivery_v1(**dict(kw,diagnostics=['symlink.bin']))
