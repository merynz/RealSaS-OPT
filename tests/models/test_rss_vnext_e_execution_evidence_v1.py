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
