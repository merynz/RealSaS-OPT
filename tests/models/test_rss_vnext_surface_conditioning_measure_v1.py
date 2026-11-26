import torch
from torch import nn
from models.rss_vnext.surface_conditioning_measure_v1 import (
    measure_attention_bias_v1, surface_conditioning_masses_v1,
)

def test_surface_measure_attention_replication():
    torch.manual_seed(23)
    attn=nn.MultiheadAttention(8,2,batch_first=True).double()
    query=torch.randn(1,3,8,dtype=torch.float64)
    key=torch.randn(1,2,8,dtype=torch.float64)
    mass=torch.tensor([[.5,.5]],requires_grad=True)
    ix=torch.tensor([0,0,0,0,1])
    repeated=key[:,ix]
    repeat_mass=torch.tensor([[.125,.125,.125,.125,.5]])
    def run(k,m):
        return attn(query,k,k,need_weights=False,attn_mask=measure_attention_bias_v1(m,query,k,2))[0]
    a=run(key,mass)
    b=run(repeated,repeat_mass)
    assert torch.allclose(a,b,atol=1e-7,rtol=1e-7)
    ga=torch.autograd.grad(a.square().sum(),tuple(attn.parameters()))
    gb=torch.autograd.grad(b.square().sum(),tuple(attn.parameters()))
    for x,y in zip(ga,gb):
        assert torch.allclose(x,y,atol=1e-7,rtol=1e-7)
    assert mass.grad is None
    assert not torch.allclose(run(key,None),run(repeated,None))

def test_zero_mass_and_triangle_quadrature():
    xyz=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[5.,5.,5.]]],requires_grad=True)
    faces=torch.tensor([[0,1,2]])
    v,f=surface_conditioning_masses_v1(xyz,faces)
    assert torch.allclose(v,torch.tensor([[1/3,1/3,1/3,0.]]))
    assert torch.equal(f,torch.ones(1,1))
    assert not v.requires_grad and not f.requires_grad
    q=torch.ones(1,2,4)
    k=torch.ones(1,4,4)
    bias=measure_attention_bias_v1(v,q,k,2)
    assert torch.isneginf(bias[:,-1]).all()
