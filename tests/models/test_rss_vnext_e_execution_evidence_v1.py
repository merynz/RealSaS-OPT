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
