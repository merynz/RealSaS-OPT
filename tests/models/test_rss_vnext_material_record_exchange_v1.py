import pytest
import torch
from torch import nn

from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodecV1, MaterialRecordCodeV1
from models.rss_vnext.material_record_exchange_v1 import (
    CoupledMaterialRecordLatentsV1, MaterialRecordExchangeV1, MaterialRecordArticulationCouplerV1,
)


def test_exchange_permutation_chunk_parity_and_reciprocal_gradients():
    torch.manual_seed(21)
    layer = MaterialRecordExchangeV1(16, 4)
    s = torch.randn(7,16,requires_grad=True)
    a = torch.randn(5,16,requires_grad=True)
    x,y = layer(s,a,chunk=2)
    u,v = layer(s,a,chunk=100)
    torch.testing.assert_close(x,u,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(y,v,atol=1e-6,rtol=1e-5)
    p,q = torch.randperm(7),torch.randperm(5)
    u,v = layer(s[p],a[q],chunk=3)
    torch.testing.assert_close(x[p],u,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(y[q],v,atol=1e-6,rtol=1e-5)
    for output, source, projection in ((x,a,layer.s_read.in_proj_weight),(y,s,layer.a_read.in_proj_weight)):
        gs = torch.autograd.grad(output.square().mean(),(source,projection),retain_graph=True)
        assert all(torch.isfinite(g).all() and g.abs().sum()>0 for g in gs)


def test_coupled_opening_changes_with_joint_identity_and_surface_codes():
    torch.manual_seed(22)
    codec = MaterialRecordCodecV1(width=16,code_width=24,heads=4,
        policy=MaterialRecordPolicyV1((0.,0.,0.),1.,4))
    coupler = MaterialRecordArticulationCouplerV1(16,24,4,2)
    code,decode = nn.Linear(16,8),nn.Linear(11,16)
    # Same cell and same joint pivots do not imply same identity.
    cells=torch.tensor([[0,0,0],[0,0,0],[5,0,0]])
    z=MaterialRecordCodeV1(cells,torch.randn(3,24,requires_grad=True))
    joints=torch.randn(2,16,requires_grad=True)
    latent=coupler.encode(codec,z,torch.zeros(2,3),joints,code,chunk=1)
    opened,ah=coupler.decode(codec,latent,decode,chunk=1)
    assert set(vars(latent))=={'surface','articulation'}
    assert set(vars(latent.surface))=={'cells','codes'}
    assert not torch.allclose(opened.features[0],opened.features[1])
    assert not torch.allclose(ah[:,0],ah[:,1])
    p,q=torch.tensor([2,0,1]),torch.tensor([1,0])
    perm=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(cells[p],latent.surface.codes[p]),latent.articulation[:,q])
    b,bh=coupler.decode(codec,perm,decode,chunk=3)
    torch.testing.assert_close(opened.xyz[p],b.xyz,atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(ah[:,q],bh,atol=1e-6,rtol=1e-5)
    # Verify paths from decoded material to joints and decoded articulation to material.
    g=torch.autograd.grad(opened.xyz.square().mean(),joints,retain_graph=True)[0]
    h=torch.autograd.grad(ah.square().mean(),z.codes,retain_graph=True)[0]
    assert g.abs().sum()>0 and h.abs().sum()>0
    (opened.count_logits.square().mean()+opened.xyz.square().mean()+ah.square().mean()).backward()
    for m in (coupler.encoder[0].s_read,coupler.encoder[0].a_read,coupler.decoder[0].s_read,coupler.decoder[0].a_read):
        assert m.in_proj_weight.grad.abs().sum()>0


def test_exchange_invalid_domain():
    m=MaterialRecordExchangeV1(16,4)
    with pytest.raises(ValueError,match='DOMAIN'):
        m(torch.randn(2,16),torch.empty(0,16))
    with pytest.raises(ValueError,match='DOMAIN'):
        m(torch.randn(2,16),torch.randn(1,16),chunk=0)
