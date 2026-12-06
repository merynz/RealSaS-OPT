import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext.native_semantic_measure_v8 import class_balanced_area_mean_v8
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from tools.truth_foundry.native_face_semantic_review_v8 import prepare_face_semantic_ranges_v8,prepare_face_semantic_candidate_v8


def test_tiny_part_equal_class_risk_and_subdivision():
    v=torch.tensor([1.,4.],requires_grad=True)
    a=torch.tensor([1000.,.001],dtype=torch.double)
    c=torch.tensor([0,3])
    loss=class_balanced_area_mean_v8(v,c,a)
    assert loss.item()==2.5
    loss.backward();torch.testing.assert_close(v.grad,torch.tensor([.5,.5]))
    q=class_balanced_area_mean_v8(torch.tensor([1.,1.,4.]),torch.tensor([0,0,3]),torch.tensor([300.,700.,.001]))
    assert q.item()==2.5


def test_compact_review_is_same_native_candidate_and_rejects_overlap():
    w=SimpleNamespace(vertices=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]]),
        faces=torch.tensor([[0,1,2],[2,1,3]]),source_asset_sha256="a"*64,receipt_sha256=lambda:"b"*64)
    kw=dict(witness=w,manifest="c"*64,source_key="actor");pin=tensor_sha256_v1(w.faces)
    a=prepare_face_semantic_ranges_v8(**kw,ordered_faces_sha256=pin,role_ranges=((0,2,"hair","d"*64),))
    b=prepare_face_semantic_candidate_v8(**kw,role_rows=((0,"hair","d"*64),(1,"hair","d"*64)))
    assert a["candidate_sha256"]==b["candidate_sha256"]
    with pytest.raises(ValueError,match="RANGE_OVERLAP"):
        prepare_face_semantic_ranges_v8(**kw,ordered_faces_sha256=pin,role_ranges=((0,2,"hair","d"*64),(1,2,"accessory","e"*64)))
    with pytest.raises(ValueError,match="ADDRESS_DRIFT"):
        prepare_face_semantic_ranges_v8(**kw,ordered_faces_sha256="0"*64)
