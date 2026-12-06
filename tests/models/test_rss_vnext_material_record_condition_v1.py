from dataclasses import replace
import pytest
import torch
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1,MaterialRecordConditionerV1,tensor_pin_v1
from models.rss_vnext.material_record_flow_v1 import MaterialRecordFlowV1
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodeV1
from models.rss_vnext.material_record_exchange_v1 import CoupledMaterialRecordLatentsV1


def fixture():
    torch.manual_seed(23)
    grid=torch.eye(4);grid[:3,:3]*=.5;grid[:3,3]=-.5
    p=MaterialShapeProposalV1('a'*64,'b'*40,'c'*64,'d'*64,3,
        torch.tensor([[0,0,0],[1,0,1],[2,2,2]]),torch.randn(3,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[-.5,0.,0.]]),
        torch.tensor([[0,1,2],[0,2,3]]),grid,torch.eye(4))
    c=MaterialRecordConditionerV1(width=8,image_width=12,plane_channels=4)
    x=(torch.randn(1,2,3,12),torch.randn(1,5,8),torch.rand(1,5,3),torch.randn(1,12,9))
    return p,c,x


def test_distinct_complete_banks_and_content_pins():
    p,c,x=fixture(); out=c(*x,p)
    assert out.shape==(1,28,8)
    for i,(lo,hi) in enumerate(((0,6),(6,11),(11,23))):
        j=(0,1,3)[i]; y=list(x); y[j]=y[j].clone();y[j].flatten()[0]+=1
        diff=(out-c(*y,p)).abs().amax(-1)[0]>0
        assert diff.sum()==1 and diff[lo:hi].any()
    g=p.features.clone();g[0,0]+=1
    assert p.binding_fields()['features_sha256']!=replace(p,features=g).binding_fields()['features_sha256']
    diff=(out-c(*x,replace(p,features=g))).abs().amax(-1)[0]>0
    assert diff.sum()==1 and diff[23:26].any()
    assert not torch.equal(out[:,-2:],c(*x,replace(p,faces=p.faces[:,[0,2,1]]))[:,-2:])
    cyc=replace(p,faces=p.faces[:,[1,2,0]])
    torch.testing.assert_close(out,c(*x,cyc))
    assert p.binding_fields()['faces_sha256']!=cyc.binding_fields()['faces_sha256']


def test_invalid_proposal_and_condition_fail_closed():
    p,c,x=fixture()
    for q,pattern in ((replace(p,upstream_revision='bad'),'PROVENANCE'),
        (replace(p,coords=p.coords[[0,0,2]]),'INDEX'),(replace(p,faces=p.faces+10),'INDEX'),
        (replace(p,features=p.features.clone().requires_grad_()),'FROZEN_NUMERIC')):
        with pytest.raises(ValueError,match=pattern): c(*x,q)
        p.features.requires_grad_(False)
    with pytest.raises(ValueError,match='BUDGET'): c(*x,p,max_tokens=27)
    with pytest.raises(ValueError,match='PROPOSAL_REQUIRED'): c(*x,None)
    with pytest.raises(ValueError,match='CONDITION_DOMAIN'): c(x[0].requires_grad_(),*x[1:],p)


def test_every_condition_bank_reaches_joint_and_surface_velocity():
    p,c,x=fixture(); memory=c(*x,p)
    flow=MaterialRecordFlowV1(width=8,surface_width=12,articulation_width=7,heads=2,layers=1,
        policy=MaterialRecordPolicyV1((-1.,-1.,-1.),1.,4),record_cap=32,joint_cap=16)
    z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(flow.lattice[:3],torch.randn(3,12)),torch.randn(1,2,7))
    v=flow.velocity(z,torch.tensor(.4),memory,chunk=2)
    params=tuple(m.weight for m in (c.image,c.local,c.plane,c.sparse,c.face))
    for loss in (v.surface.codes.square().sum(),v.articulation.square().sum(),flow.structure_logits(memory)[1].square().sum()):
        grads=torch.autograd.grad(loss,params,retain_graph=True)
        assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in grads)
    r=flow.loss(z,memory,generator=torch.Generator().manual_seed(11))
    r['loss'].backward()
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in c.parameters())


def test_ode_reuses_observation_projection_without_changing_flow(monkeypatch):
    import models.rss_vnext.material_record_flow_v1 as module
    p,c,x=fixture();memory=c(*x,p).detach()
    flow=MaterialRecordFlowV1(width=8,surface_width=12,articulation_width=7,heads=2,layers=1,
        policy=MaterialRecordPolicyV1((-1.,-1.,-1.),1.,4),record_cap=32,joint_cap=16).eval()
    d=module.MaterialRecordStructureV1(flow.lattice[:3],2)
    monkeypatch.setattr(flow,"sample_structure",lambda *args,**kwargs:d)
    calls=[];original=module.project_full_bank_kv_v1
    def project(attention,keys):
        calls.append(attention)
        return original(attention,keys)
    monkeypatch.setattr(module,"project_full_bank_kv_v1",project)
    with torch.no_grad():
        got=flow.generate(memory,steps=3,chunk=2,generator=torch.Generator().manual_seed(13))
        assert calls==[flow.s_image,flow.a_image]
        gen=torch.Generator().manual_seed(13)
        s=torch.randn(3,12,generator=gen);a=torch.randn(1,2,7,generator=gen)
        for i in range(3):
            z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(d.cells,s),a)
            v=flow.velocity(z,torch.tensor(i/3),memory,chunk=2)
            s=s+v.surface.codes/3;a=a+v.articulation/3
        torch.testing.assert_close(got.surface.codes,s)
        torch.testing.assert_close(got.articulation,a)
        assert calls.count(flow.s_image)==4 and calls.count(flow.a_image)==4
        # Subsequent invocation with a changed observation reprojects it.
        flow.generate(memory+.1,steps=1,chunk=2,generator=torch.Generator().manual_seed(13))
        assert calls.count(flow.s_image)==5 and calls.count(flow.a_image)==5
