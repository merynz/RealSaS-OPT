from types import SimpleNamespace
from dataclasses import replace
import pytest
import torch
from models.rss_vnext import material_indexed_socket_v1 as m
from models.rss_vnext.product_open_pin_vertex_head_v1 import OpenPinVertexHeadV1
from tests.models.test_rss_vnext_open_pin_vertex_head_v1 import _case


def test_indexed_pin_head_reuses_parameters_and_addressed_boundary():
    model,result,seq,mesh,legacy,*_=_case()
    control=model.axis(model._control_memory(result.state,result.structural_memory,mesh),seq)
    features=mesh.mechanics_local_features
    if features is None: features=mesh.local_features
    out=model.open_pin_vertex.forward_indexed(xyz=mesh.rest_vertices_iris,
        features=features,normals=mesh.normals,faces=mesh.faces,
        vertex_components=mesh.vertex_component_ids,topology_digest="a"*64,
        axis_hidden=control["hidden"],axis_sequence=seq)
    torch.testing.assert_close(out.pin_logits,legacy.pin_logits)
    assert torch.equal(out.open_boundary_mask,legacy.open_boundary_mask)
    out.pin_logits.square().mean().backward()
    assert model.open_pin_vertex.query.weight.grad is not None
    assert not out.automatic_physics_activation


def test_native_indexed_pin_loss_masks_unknown_and_checks_physical_hem(monkeypatch):
    from models.rss_vnext.product_open_pin_vertex_head_v1 import OpenPinVertexNeuralOutputV1
    faces=torch.tensor([[0,1,2],[3,4,5]])
    seq=SimpleNamespace()
    monkeypatch.setattr(m,"axis_sequence_digest_v1",lambda _: "a"*64)
    witness=SimpleNamespace(faces=faces,receipt_sha256=lambda:"b"*64,
        incidence_faces=lambda:faces)
    canonical=SimpleNamespace(frame=SimpleNamespace(sha256=lambda:"c"*64),
        native_joint_order_sha256="d"*64)
    model=SimpleNamespace(anchor_face_correspondence=SimpleNamespace(
        _socket_anchor_positions=lambda s:((7,),(5,),(0,))))
    logits=torch.zeros(1,6,requires_grad=True)
    pred=OpenPinVertexNeuralOutputV1((7,),logits,torch.ones(6,dtype=torch.bool),
        torch.tensor([0,1]),torch.tensor([0,0,0,1,1,1]),"e"*64,"a"*64)
    monkeypatch.setattr(m,"indexed_open_pin_readout_v1",lambda *a:pred)
    t=m.NativeIndexedOpenPinTargetsV1("1"*64,"2"*64,
        torch.tensor([[True,False,False,False,False,False]]),
        torch.tensor([[True,True,False,False,False,False]]))
    s=m.NativeIndexedSocketTargetsV1(torch.tensor([[0,1]]),torch.ones(1,2,dtype=torch.bool))
    kw=dict(manifest="f"*64,source_key="asset")
    def loss(t=t):
        reg={"asset:native_indexed_socket":s.receipt_fields(witness,seq,canonical,**kw),
             "asset:native_indexed_open_pin":t.receipt_fields(witness,seq,canonical,s,**kw)}
        return m.native_indexed_open_pin_loss_v1(model,None,witness,seq,seq,None,canonical,
            t,s,registry=reg,**kw)
    loss().backward()
    torch.testing.assert_close(logits.grad,torch.tensor([[-.25,.25,0.,0.,0.,0.]]))
    with pytest.raises(ValueError,match="HELD_COMPONENT_DRIFT"):
        loss(replace(t,known=t.known.roll(3,-1)|t.known))
    witness.incidence_faces=lambda:torch.tensor([[1,2,3],[3,4,5]])
    with pytest.raises(ValueError,match="PHYSICAL_HEM_HOLD"):
        loss()
