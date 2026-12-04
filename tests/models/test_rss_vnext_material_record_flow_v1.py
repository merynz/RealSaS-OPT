import math
import pytest
import torch
from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodeV1
from models.rss_vnext.material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
from models.rss_vnext.material_record_flow_v1 import MaterialRecordFlowV1, MaterialRecordStructureV1


def model(**kw):
    return MaterialRecordFlowV1(**dict(width=8,surface_width=12,articulation_width=7,heads=2,layers=1,
        policy=MaterialRecordPolicyV1((-1.,-1.,-1.),1.,4),record_cap=64,joint_cap=32,**kw))


def test_multiset_likelihood_and_repeated_cells():
    torch.manual_seed(1)
    net=model(); m=torch.randn(1,9,8)
    cells=net.lattice[torch.tensor([0,0,5,9,9])]
    d=MaterialRecordStructureV1(cells,3)
    r=net.structure_loss(d,m)
    rate,l=net.structure_logits(m)
    hist=torch.bincount(net._indices(cells),minlength=len(l)).double()
    expected=-torch.distributions.Multinomial(total_count=5,logits=l.double()).log_prob(hist)
    torch.testing.assert_close(r['cell_nll'],expected)
    torch.testing.assert_close(r['record_count_nll'],-torch.distributions.Poisson(rate[0]).log_prob(torch.tensor(4.)))
    torch.testing.assert_close(r['structure_nll'],net.structure_loss(MaterialRecordStructureV1(cells.flip(0),3),m)['structure_nll'])
    with pytest.raises(ValueError,match='SUPPORT_FRAME'):
        net.structure_loss(MaterialRecordStructureV1(cells+100,3),m)
    with pytest.raises(ValueError,match='LATTICE_BUDGET'):
        model(max_cells=2)


def test_velocity_equivariance_and_frozen_native_targets():
    torch.manual_seed(3)
    net=model(); m=torch.randn(1,13,8,requires_grad=True)
    s=torch.randn(4,12,requires_grad=True); a=torch.randn(1,3,7,requires_grad=True)
    c=net.lattice[torch.tensor([0,0,5,10])]
    z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(c,s),a)
    p=torch.tensor([2,0,3,1]); j=torch.tensor([2,0,1]); t=torch.tensor(.3)
    v=net.velocity(z,t,m,chunk=2)
    b=net.velocity(CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(c[p],s[p]),a[:,j]),t,m,chunk=3)
    torch.testing.assert_close(v.surface.codes[p],b.surface.codes)
    torch.testing.assert_close(v.articulation[:,j],b.articulation)
    loss=net.loss(z,m,generator=torch.Generator().manual_seed(11),chunk=4)['loss']
    loss.backward()
    assert s.grad is None and a.grad is None
    assert m.grad.abs().sum()>0
    assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in net.parameters())
    assert net.blocks[0].s_read.in_proj_weight.grad.abs().sum()>0
    assert net.blocks[0].a_read.in_proj_weight.grad.abs().sum()>0


def test_generated_structure_and_independent_noise_reproducible():
    torch.manual_seed(9)
    net=model().eval(); m=torch.randn(1,5,8)
    kwargs=dict(steps=3,chunk=8)
    a=net.generate(m,generator=torch.Generator().manual_seed(23),**kwargs)
    b=net.generate(m,generator=torch.Generator().manual_seed(23),**kwargs)
    assert torch.equal(a.surface.cells,b.surface.cells)
    torch.testing.assert_close(a.surface.codes,b.surface.codes,rtol=0,atol=0)
    torch.testing.assert_close(a.articulation,b.articulation,rtol=0,atol=0)
    assert a.surface.codes.shape==(len(a.surface.cells),12) and a.articulation.shape[-1]==7
    assert net._indices(a.surface.cells).tolist()==sorted(net._indices(a.surface.cells).tolist())
    with torch.no_grad():
        net.count[-1].weight.zero_();net.count[-1].bias.fill_(math.log(1000.))
    with pytest.raises(ValueError,match='STRUCTURE_BUDGET'):
        net.generate(m,generator=torch.Generator().manual_seed(23),**kwargs)
