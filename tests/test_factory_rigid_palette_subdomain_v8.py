"""Reviewed physical palette projection must not erase original source evidence."""
import numpy as np
import pytest
from tools.truth_foundry.native_source_gauge_v8 import normalize_native_reference_gauge_v8
from tools.truth_foundry.native_reference_render_plan_v1 import array_digest_v1
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json


def _source():
    l=np.repeat(np.eye(4)[None],3,axis=0)
    l[1,1,3]=1; l[2,0,0]=2
    a=dict(bind_vertices=np.array([[0,1,0],[1,1,0],[0,1,1]],np.float32),
        source_local=l,default_world_raw=l.copy(),inverse_bind=np.linalg.inv(l),
        palette_node_ids=np.arange(3,dtype=np.int64),parent_ids=np.array([-1,0,0],np.int64),
        indptr=np.arange(4,dtype=np.int64),columns=np.ones(3,np.int64),weights=np.ones(3,np.float64))
    i=dict(schema="BUSTED.NativeSourceSceneCandidate.v8",arrays={k:array_digest_v1(v) for k,v in a.items()})
    return dict(identity=i,arrays=a,candidate_sha256=digest_json(i),teacher_admission=False)


def _review(nodes):
    return dict(excluded_palette_node_ids=nodes,evidence_sha256="a"*64)


def test_reviewed_rigid_palette_preserves_full_forest_and_influences():
    raw=_source();a=raw["arrays"]
    with pytest.raises(ValueError,match="NON_SIMILARITY_HOLD"):
        normalize_native_reference_gauge_v8(raw)
    c=normalize_native_reference_gauge_v8(raw,rigid_palette_review=_review([2]));b=c["arrays"]
    assert len(b["source_local"])==3 and b["palette_node_ids"].tolist()==[0,1]
    assert np.array_equal(b["palette_node_ids"][b["columns"]],a["palette_node_ids"][a["columns"]])
    for k in ("palette_node_ids","columns","source_local","default_world_raw","inverse_bind","bind_vertices"):
        assert np.array_equal(b["original_"+k],a[k])
    for k in ("weights","indptr","parent_ids"):
        assert np.array_equal(b[k],a[k])
    assert c["teacher_admission"] is False
    assert c["identity"]["reference_coordinate_gauge"]["rigid_palette_review"]["full_source_forest_retained"]


@pytest.mark.parametrize("nodes,reason",[([0],"ANCESTOR_HOLD"),([1],"POSITIVE_SUPPORT_HOLD"),([999],"ADDRESS")])
def test_reviewed_rigid_palette_rejects_unsupported_exclusion(nodes,reason):
    with pytest.raises(ValueError,match=reason):
        normalize_native_reference_gauge_v8(_source(),rigid_palette_review=_review(nodes))
