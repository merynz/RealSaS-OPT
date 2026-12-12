import numpy as np
import pytest
from tools.truth_foundry.native_source_gauge_v8 import prepare_native_trs_palette_projection_v1
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json

def test_pre_trs_palette_projection_is_address_only_and_protects_support():
    p=np.array([-1,0,1],np.int64)
    mat=np.broadcast_to(np.eye(4),(3,4,4)).copy()
    mat[2,0,0]=-1.
    a=dict(parent_ids=p,palette_node_ids=np.arange(3,dtype=np.int64),
        source_local=mat.copy(),default_world_raw=mat.copy(),inverse_bind=mat.copy(),
        columns=np.array([0,1,1],np.int64),weights=np.ones(3),
        indptr=np.arange(4,dtype=np.int64),support=np.ones(3,dtype=np.bool_),
        faces=np.array([[0,1,2]],np.int64),bind_vertices=np.eye(3,dtype=np.float32))
    i=dict(schema="BUSTED.NativeSourceSceneCandidate.v8",
           arrays={k:array_digest_v1(v) for k,v in a.items()})
    raw=dict(identity=i,candidate_sha256=digest_json(i),arrays=a,teacher_admission=False)
    review=dict(excluded_palette_node_ids=[2],evidence_sha256="a"*64)
    out=prepare_native_trs_palette_projection_v1(raw,review=review,expected_review_sha256=digest_json(review))
    b=out["candidate"]["arrays"]
    assert b["palette_node_ids"].tolist()==[0,1]
    assert np.array_equal(a["palette_node_ids"][a["columns"]],b["palette_node_ids"][b["columns"]])
    assert np.array_equal(b["weights"],a["weights"])
    assert np.array_equal(b["default_world_raw"],a["default_world_raw"])
    assert out["sidecar"]["inverse_bind"][0,0,0]==-1.
    assert raw["arrays"]["palette_node_ids"].tolist()==[0,1,2]
    assert not out["training_admission"]
    with pytest.raises(ValueError,match="POSITIVE_SUPPORT_HOLD"):
        bad=dict(excluded_palette_node_ids=[1],evidence_sha256="a"*64)
        prepare_native_trs_palette_projection_v1(raw,review=bad,expected_review_sha256=digest_json(bad))
    with pytest.raises(ValueError,match="REVIEW_PIN"):
        prepare_native_trs_palette_projection_v1(raw,review=review,expected_review_sha256="b"*64)
