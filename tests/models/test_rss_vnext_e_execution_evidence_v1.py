from types import SimpleNamespace
import pytest
from models.rss_vnext.product_e_execution_evidence_v1 import qualify_e1_measured_rows_v1

def fixture():
    ids={x:SimpleNamespace(source_id=x,split=s,source_asset_sha256=x*64)
         for x,s in (("a","TRAIN"),("b","TRAIN"),("c","VAL"),("d","UNSEEN_TEST"))}
    def row(x):
        return dict(source_id=x,source_asset_sha256=x*64,total_loss=.02,
            indexed_mstar_loss_available=True,component_recovery_reason="",
            objectives={"seeded_tessa_loss":.01,"component_udf_loss":.01,
                        "component.signed_field":.001,"geometry.rest_surface":.01})
    return ids,[dict(row("a"),step=1,gradient_norm=.1),
                dict(row("b"),step=2,gradient_norm=.2)],[row("c")]

def test_e1_real_rows_coverage_and_recovery_gate():
    ids,train,val=fixture()
    def run(t=train,v=val):
        return qualify_e1_measured_rows_v1(source_index=ids,train_rows=t,val_rows=v,trained_steps=2)
    assert run()["train_indexed_unique_sources"]==2
    with pytest.raises(ValueError,match="TRAIN_SOURCE_COVERAGE"):
        run([train[0],dict(train[0],step=2)])
    recovery=dict(train[1],indexed_mstar_loss_available=False,component_recovery_reason="uncertain",
                  objectives={"component_udf_loss":.02,"component.signed_field":.001})
    with pytest.raises(ValueError,match="INDEXED_TRAIN_COVERAGE"):
        run([train[0],recovery])
    with pytest.raises(ValueError,match="VAL_RECONSTRUCTION"):
        run(v=[dict(val[0],objectives={**val[0]["objectives"],"geometry.rest_surface":.1})])
    with pytest.raises(ValueError,match="ROW_SOURCE"):
        run(v=[dict(val[0],source_id="d",source_asset_sha256="d"*64)])
    with pytest.raises(ValueError,match="VAL_SOURCE_COVERAGE"):
        run(v=[])


def test_later_e_requires_actual_family_exposure_on_both_splits():
    from models.rss_vnext.product_e_execution_evidence_v1 import qualify_later_e_measured_rows_v1
    ids,train,val=fixture()
    for a in ids.values():
        a.teacher_families=("NATIVE_MESH","SOURCE_SLR","SOURCE_GRAPHICS")
    for row in train+val:
        row["objectives"].update({"semantic.roles":.1,"semantic.patch":.1,
            "graphics_source_rgb_loss":.1,"realsas_joint_slrm_loss":.1})
    for row in train:
        row["gradient_owners"]=["IRIS","TESSA","COMPONENT_UDF","COMPONENT_SIGNED_FIELD","GRAPHICS"]
    def run():
        return qualify_later_e_measured_rows_v1(stage="IRIS_GEOMETRY_SLR_GRAPHICS",
            source_index=ids,train_rows=train,val_rows=val,trained_steps=2)
    assert run()["family_unique_source_counts"]["TRAIN:SOURCE_GRAPHICS"]==2
    assert run()["mechanics_quality_calibrated"] is False
    val[0]["objectives"].pop("realsas_joint_slrm_loss")
    with pytest.raises(ValueError,match="FAMILY_EXPOSURE_INCOMPLETE:VAL:SOURCE_GRAPHICS"):
        run()
    val[0]["objectives"]["realsas_joint_slrm_loss"]=.1
    train[0]["gradient_owners"].remove("COMPONENT_SIGNED_FIELD")
    with pytest.raises(ValueError,match="GRADIENT_OWNER_MISSING:COMPONENT_SIGNED_FIELD"):
        run()


def test_accumulation_trace_distinguishes_microbatch_and_optimizer_steps():
    from models.rss_vnext.product_e_execution_evidence_v1 import measured_accumulation_size_v1
    rows=[dict(step=1,microbatch_index=i,accumulation_steps=2,optimizer_gradient_norm=.3)
          for i in (1,2)]
    assert measured_accumulation_size_v1(rows,1)==2
    with pytest.raises(ValueError,match="INCOMPLETE"):
        measured_accumulation_size_v1(rows[:1],1)
    with pytest.raises(ValueError,match="ORDER"):
        measured_accumulation_size_v1(rows[::-1],1)


def test_e_preflight_rejects_impossible_split_coverage_before_training():
    from models.rss_vnext.product_e_execution_evidence_v1 import preflight_e_cohort_exposure_v1
    ids,_,_=fixture()
    for a in ids.values():
        a.teacher_families=("NATIVE_MESH","SOURCE_COMPONENT_INVENTORY","SOURCE_SLR","SOURCE_GRAPHICS")
    def run(steps=2,k=1):
        return preflight_e_cohort_exposure_v1(stage="IRIS_GEOMETRY_SLR_GRAPHICS",
            source_index=ids,planned_optimizer_steps=steps,accumulation_steps=k)
    run()
    run(1,2)
    with pytest.raises(ValueError,match="TRAIN_EXPOSURE_BUDGET"):
        run(1)
    ids["d"].teacher_families=()
    run()
    ids["c"].teacher_families=("NATIVE_MESH","SOURCE_COMPONENT_INVENTORY","SOURCE_SLR")
    with pytest.raises(ValueError,match="REQUIRED_FAMILY_SPLIT_EMPTY:VAL:SOURCE_GRAPHICS"):
        run()
    ids["c"].teacher_families=("NATIVE_MESH","SOURCE_SLR","SOURCE_GRAPHICS")
    with pytest.raises(ValueError,match="COMPONENT_INVENTORY:VAL:c"):
        run()


def test_e_preflight_checks_per_asset_native_and_pin_dependencies():
    from models.rss_vnext.product_e_execution_evidence_v1 import preflight_e_cohort_exposure_v1
    from models.rss_vnext.humanoid_production_calibration_v1 import required_humanoid_cohort_truth_families_v1
    ids,_,_=fixture()
    stage="FULL_SHARED_H_FINETUNE"
    required=required_humanoid_cohort_truth_families_v1(stage)|{"SOURCE_COMPONENT_INVENTORY"}
    for a in ids.values():
        a.teacher_families=tuple(required)
    def run():
        return preflight_e_cohort_exposure_v1(stage=stage,source_index=ids,
            planned_optimizer_steps=2,accumulation_steps=1)
    run()
    ids["a"].teacher_families=tuple(required|{"SOURCE_NATIVE_R3_HUMANOID_SEMANTIC"})
    ids["b"].teacher_families=tuple(required|{"SOURCE_NATIVE_R3_SKIN"})
    with pytest.raises(ValueError,match="NATIVE_SEMANTIC_REQUIRES_SKIN:TRAIN:a"):
        run()
    ids["a"].teacher_families=tuple((required-{"SOURCE_AXIS_SEQUENCE"})|{"SOURCE_NATIVE_R3_HUMANOID_SEMANTIC","SOURCE_NATIVE_R3_SKIN","SOURCE_PIN_SUPPORT"})
    with pytest.raises(ValueError,match="PIN_REQUIRES_ANCHOR_AXIS:TRAIN:a"):
        run()
    ids["a"].teacher_families+=("SOURCE_ANCHOR","SOURCE_AXIS_SEQUENCE",)
    with pytest.raises(ValueError,match="PIN_REQUIRES_OPEN_HEM:TRAIN:a"):
        run()
    ids["a"].teacher_families+=("SOURCE_OPEN_HEM",)
    run()
    ids["c"].teacher_families+=("SOURCE_LAYER_CLEARANCE",)
    with pytest.raises(ValueError,match="VAL_ONLY_DISABLED_FAMILY:SOURCE_LAYER_CLEARANCE"):
        run()


def test_measured_objective_requires_real_qualified_support_not_just_scalar():
    import torch
    from models.rss_vnext.product_e_execution_evidence_v1 import measured_e_objectives_v1
    # Exact zero loss is valid if at least one independently qualified target
    # was actually observed. A zero-support placeholder is not exposure.
    result=SimpleNamespace(graphics_source_rgb_loss=torch.tensor(0.),
                           eligible_graphics_source_rgb_queries=0)
    with pytest.raises(ValueError,match="NO_QUALIFIED_SUPPORT:graphics_source_rgb_loss"):
        measured_e_objectives_v1(result)
    result.eligible_graphics_source_rgb_queries=4
    assert measured_e_objectives_v1(result)["graphics_source_rgb_loss"]==0.
    result.product_semantic_loss_parts={"roles":torch.tensor(.1)}
    result.eligible_surface_role_points=0
    with pytest.raises(ValueError,match="NO_QUALIFIED_SUPPORT:semantic.roles"):
        measured_e_objectives_v1(result)
    result.eligible_surface_role_points=2
    assert "semantic.roles" in measured_e_objectives_v1(result)


def test_optional_runtime_evidence_is_availability_not_neural_exposure():
    from models.rss_vnext.product_real_pilot_cohort_v1 import non_neural_evidence_coverage_v1
    from models.rss_vnext.product_e_execution_evidence_v1 import stage_exposure_requirements_v1
    ids,_,_=fixture()
    for asset in ids.values():
        asset.teacher_families=()
    ids["a"].teacher_families=("SOURCE_SECONDARY_MOTION","SOURCE_MSTAR_GEODESIC")
    ids["c"].teacher_families=("SOURCE_XPBD_MATERIAL_CONTACT",)
    ids["d"].teacher_families=("SOURCE_SECONDARY_MOTION",)
    coverage=non_neural_evidence_coverage_v1(ids)
    assert coverage["TRAIN"]["SOURCE_SECONDARY_MOTION"]==1
    assert coverage["VAL"]["SOURCE_XPBD_MATERIAL_CONTACT"]==1
    assert coverage["TRAIN"]["SOURCE_MSTAR_GEODESIC"]==1
    assert "UNSEEN_TEST" not in coverage
    requirements=stage_exposure_requirements_v1("FULL_SHARED_H_FINETUNE")
    assert not set(coverage["TRAIN"])&set(requirements)


def test_measured_native_and_auxiliary_loss_requires_producer_counts():
    import torch
    from models.rss_vnext.product_e_execution_evidence_v1 import measured_e_objectives_v1
    result=SimpleNamespace(product_axis_mira_parts={"humanoid_aux_joint_owner":torch.tensor(0.)},
                           product_axis_mira_support={"humanoid_aux_joint_owner":0})
    with pytest.raises(ValueError,match="NO_QUALIFIED_SUPPORT:mechanics.humanoid_aux_joint_owner"):
        measured_e_objectives_v1(result)
    result.product_axis_mira_support["humanoid_aux_joint_owner"]=3
    result.product_native_r3_parts={"native_authored_pose":torch.tensor(0.),
        "native_authored_pose_count":1,"native_authored_pose_samples":0}
    with pytest.raises(ValueError,match="NO_QUALIFIED_SUPPORT:mechanics.native_authored_pose"):
        measured_e_objectives_v1(result)
    result.product_native_r3_parts["native_authored_pose_samples"]=8
    result.product_native_r3_parts["live_mstar_observation_coverage"]=torch.tensor(0.)
    measured=measured_e_objectives_v1(result)
    assert measured["mechanics.native_authored_pose"]==0.
    assert measured["mechanics.humanoid_aux_joint_owner"]==0.
    assert measured["mechanics.live_mstar_observation_coverage"]==0.


def test_qmas_measured_area_partition_is_reported_and_validated():
    import torch
    from models.rss_vnext.product_e_execution_evidence_v1 import measured_e_objectives_v1
    parts={"live_mstar_observation_coverage":torch.tensor(.6),
           "qmas_no_support_area_fraction":torch.tensor(.1),
           "qmas_inferred_local_area_fraction":torch.tensor(.6),
           "qmas_ambiguous_area_fraction":torch.tensor(.2),
           "qmas_resource_limit_area_fraction":torch.tensor(.1),
           "qmas_normal_mismatch_area_fraction":torch.tensor(0.)}
    result=SimpleNamespace(product_native_r3_parts=parts)
    assert measured_e_objectives_v1(result)["mechanics.qmas_ambiguous_area_fraction"]==pytest.approx(.2)
    parts["live_mstar_observation_coverage"]=torch.tensor(.8)
    with pytest.raises(ValueError,match="PARTITION_DRIFT"):
        measured_e_objectives_v1(result)


def test_sparse_component_population_and_execution_are_separate_gates():
    from models.rss_vnext.product_real_pilot_structural_launcher_v1 import preflight_sparse_component_population_v1
    from models.rss_vnext.sparse_scope_field_training_v1 import SCHEMA
    ids,train,val=fixture()
    for a in ids.values():
        a.teacher_families=("SOURCE_COMPONENT_INVENTORY","SOURCE_SPARSE_COMPONENT_FIELDS")
    registry={k:dict(schema=SCHEMA,admission_status="QUALIFIED_SPARSE_GEOMETRIC_SCOPE_FIELDS",
        dataset_manifest_sha256="f"*64,source_asset_sha256=a.source_asset_sha256,
        independently_complete_inventory=True,geometric_scope_addresses_independently_verified=True,
        exact_udf_independently_verified=True,known_domain_labels_independently_verified=True,
        source_geometry_as_encoder_input=False) for k,a in ids.items() if a.split in ("TRAIN","VAL")}
    def preflight(reg=registry,enabled=True):
        return preflight_sparse_component_population_v1(enabled=enabled,registry=reg,
            source_index=ids,cohort_sha256="f"*64)
    preflight()
    with pytest.raises(ValueError,match="ABI_COVERAGE"):
        preflight(enabled=False)
    with pytest.raises(ValueError,match="POPULATION"):
        preflight({**registry,"a":dict(registry["a"],independently_complete_inventory=False)})
    with pytest.raises(ValueError,match="POPULATION"):
        preflight({k:v for k,v in registry.items() if k!="c"})
    def measured():
        return qualify_e1_measured_rows_v1(source_index=ids,train_rows=train,val_rows=val,trained_steps=2)
    with pytest.raises(ValueError,match="SPARSE_COMPONENT_EXPOSURE"):
        measured()
    for row in train+val:
        row["objectives"].update({"component.field":.01,"component.existence":.1})
    with pytest.raises(ValueError,match="SPARSE_COMPONENT_GRADIENT"):
        measured()
    for row in train:
        row["gradient_owners"]=["IRIS","COMPONENT_CONTEXT_SEQUENCE"]
    assert measured()["train_indexed_unique_sources"]==2
