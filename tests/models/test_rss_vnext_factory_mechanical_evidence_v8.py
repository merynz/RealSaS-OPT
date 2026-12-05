"""Temporary native source fixture; no actor admission or physics authority."""
from types import SimpleNamespace
import pytest
import torch
from models.rss_vnext.material_indexed_socket_v1 import NativeIndexedSocketTargetsV1
from tools.truth_foundry import native_source_mechanical_evidence_v8 as source
from tools.truth_foundry import native_factory_conditional_v8 as binder


def fixture(monkeypatch):
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                    [0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=torch.tensor([[0,1,2],[3,4,5]])
    w=SimpleNamespace(vertices=x,faces=f,face_component_ids=torch.tensor([0,1]),
                      incidence_faces=lambda:f,receipt_sha256=lambda:"a"*64)
    seq=object()
    monkeypatch.setattr(source.RSSvNextSocketFaceCorrespondenceHeadV1,"_socket_anchor_positions",
                        staticmethod(lambda seq:((4,),(2,),(0,))))
    monkeypatch.setattr(source,"axis_sequence_digest_v1",lambda seq:"b"*64)
    return w,seq


def test_socket_host_offset_and_pin_transport(monkeypatch):
    w,seq=fixture(monkeypatch)
    h=torch.eye(4,dtype=torch.float64).repeat(2,1,1,1);h[1,0,0,3]=2.
    o=torch.eye(4,dtype=torch.float64)[None];o[0,1,3]=1.
    held=h@o
    args=dict(witness=w,sequence=seq,face_targets=torch.tensor([[0,1]]),
        known=torch.ones((1,2),dtype=torch.bool),held_world=held,host_world=h,
        host_local_offset=o,review_sha256="c"*64,intervention_sha256="d"*64)
    socket=source.prepare_reviewed_socket_candidate_v8(**args)
    assert socket["identity"]["numerically_replayed_rigid_pairs"]==1
    assert not socket["teacher_admission"]
    with pytest.raises(ValueError,match="HOST_LOCAL_DRIFT"):
        source.prepare_reviewed_socket_candidate_v8(**{**args,"held_world":held+torch.tensor([[[[0.,0.,0.,.1],[0.,0.,0.,0.],[0.,0.,0.,0.],[0.,0.,0.,0.]]]])})
    known=torch.tensor([[True,True,False,False,False,False]])
    pin=torch.tensor([[True,False,False,False,False,False]])
    x=w.vertices[None].double();y=x.clone();y[0,0,0]+=2
    pa=dict(witness=w,sequence=seq,socket=socket["target"],pin_targets=pin,known=known,
        baseline_xyz=x,intervened_xyz=y,host_baseline=h[0],host_intervened=h[1],
        physical_hem_review_sha256="e"*64,host_only_intervention_sha256="f"*64)
    out=source.prepare_reviewed_pin_candidate_v8(**pa)
    assert out["target"].native_pin_witness_sha256==out["candidate_sha256"]
    assert not out["teacher_admission"]
    with pytest.raises(ValueError,match="PIN_HOST_TRANSPORT_DRIFT"):
        source.prepare_reviewed_pin_candidate_v8(**{**pa,"intervened_xyz":x})
    bad=known.clone();bad[0,3]=True
    with pytest.raises(ValueError,match="PIN_HELD_COMPONENT_DRIFT"):
        source.prepare_reviewed_pin_candidate_v8(**{**pa,"known":bad})


def test_factory_socket_count_uses_anchor_events_not_tuple_size(monkeypatch):
    w,seq=fixture(monkeypatch)
    teacher=SimpleNamespace(source_face_witness=w,source_qualification_key="actor",
                            native_authored_pose=None,native_material_appearance=None)
    model=SimpleNamespace(anchor_face_correspondence=source.RSSvNextSocketFaceCorrespondenceHeadV1)
    monkeypatch.setattr(binder,"admit_native_material_appearance_v1",lambda *a:None)
    monkeypatch.setattr(NativeIndexedSocketTargetsV1,"receipt_fields",lambda *a,**kw:{"fixture":True})
    base=dict(teacher=teacher,sequence=seq,canonical=object(),canonical_axis=object(),
              manifest="a"*64,registry={"actor:native_indexed_socket":{"fixture":True}})
    socket=NativeIndexedSocketTargetsV1(torch.tensor([[0,1]]),torch.ones((1,2),dtype=torch.bool))
    out,report=binder.bind_conditional_native_v8(model=model,base=base,channels={"indexed_socket_targets":socket})
    assert out["indexed_socket_targets"] is socket
    assert report["expected_terms"]["indexed_socket_targets"]==["indexed_socket_face"]
    same=NativeIndexedSocketTargetsV1(torch.tensor([[0,0]]),socket.known)
    with pytest.raises(ValueError,match="SOCKET_SAME_COMPONENT"):
        binder.bind_conditional_native_v8(model=model,base=base,channels={"indexed_socket_targets":same})


def test_socket_candidate_requires_independent_join_and_reopens_target(monkeypatch):
    from models.rss_vnext import attachment_face_correspondence_v1 as correspondence
    w,seq=fixture(monkeypatch)
    monkeypatch.setattr(correspondence,"axis_sequence_digest_v1",lambda seq:"b"*64)
    h=torch.eye(4,dtype=torch.float64).repeat(2,1,1,1);h[1,0,0,3]=2.
    o=torch.eye(4,dtype=torch.float64)[None]
    candidate=source.prepare_reviewed_socket_candidate_v8(witness=w,sequence=seq,
        face_targets=torch.tensor([[0,1]]),known=torch.ones((1,2),dtype=torch.bool),
        held_world=h,host_world=h,host_local_offset=o,review_sha256="c"*64,intervention_sha256="d"*64)
    teacher=SimpleNamespace(source_face_witness=w,source_qualification_key="actor",
                            native_authored_pose=None,native_material_appearance=None)
    model=SimpleNamespace(anchor_face_correspondence=source.RSSvNextSocketFaceCorrespondenceHeadV1)
    monkeypatch.setattr(binder,"admit_native_material_appearance_v1",lambda *a:None)
    monkeypatch.setattr(NativeIndexedSocketTargetsV1,"receipt_fields",lambda *a,**kw:{"fixture":True})
    row={"fixture":True}
    base=dict(teacher=teacher,sequence=seq,canonical=object(),canonical_axis=object(),
              manifest="a"*64,registry={"actor:native_indexed_socket":row})
    kwargs=dict(model=model,base=base,channels={"indexed_socket_targets":candidate})
    with pytest.raises(ValueError,match="EXTERNAL_CANDIDATE_HOLD"):
        binder.bind_conditional_native_v8(**kwargs)
    row["factory_channel_candidate_sha256"]=candidate["candidate_sha256"]
    out,report=binder.bind_conditional_native_v8(**kwargs)
    assert out["indexed_socket_targets"] is candidate["target"]
    assert report["producer_candidate_sha256"]["indexed_socket_targets"]==candidate["candidate_sha256"]
    candidate["target"].face_targets[0,0]=1
    with pytest.raises(ValueError,match="MECHANICAL_TARGET_DRIFT"):
        binder.bind_conditional_native_v8(**kwargs)
