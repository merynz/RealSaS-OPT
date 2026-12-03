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


def test_native_bone_surface_pool_exact_retriangulation_and_gradient():
    from models.rss_vnext.surface_conditioning_measure_v1 import native_bone_surface_pool_v1
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    d=torch.float64
    def witness(v,f):
        n=len(f)
        return NativeFaceLayerSamplesV1(v,f,torch.zeros(n,dtype=torch.long),
            torch.zeros(n,dtype=torch.long),torch.arange(n),
            torch.full((n,3),1/3,dtype=d),"a"*64,"b"*64)
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=d)
    # w0=x, feature=x -> integral x^2 / integral x = 1/2
    w=torch.stack((x[:,0],1-x[:,0],torch.zeros(3,dtype=d)),dim=-1)
    h=x[:,:1].clone().requires_grad_()
    a=native_bone_surface_pool_v1(witness=witness(x,torch.tensor([[0,1,2]])),
                                 vertex_features=h,vertex_weights=w)
    torch.testing.assert_close(a["mass"],torch.tensor([1/6,1/3,0.],dtype=d))
    torch.testing.assert_close(a["feature"][:,0],torch.tensor([.5,.25,0.],dtype=d))
    assert a["supported"].tolist()==[True,True,False]
    torch.testing.assert_close(a["centroid"][:2,0],a["feature"][:2,0])
    torch.testing.assert_close(a["mass"].sum(),a["total_area"])
    # Unequal subdivisions: source weight and feature are evaluated from
    # the same continuous P1 functions, without changing physical area.
    b=torch.tensor([[.8,.1,.1],[.2,.7,.1]],dtype=d)
    xx=torch.cat((x,b@x))
    ww=torch.cat((w,b@w))
    hh=torch.cat((h,b@h))
    ff=torch.tensor([[0,1,3],[1,2,4],[2,3,4],[3,1,4],[2,0,3]])
    c=native_bone_surface_pool_v1(witness=witness(xx,ff),vertex_features=hh,vertex_weights=ww,face_chunk=1)
    for name in ("mass","feature","centroid","total_area"):
        torch.testing.assert_close(a[name],c[name],atol=1.e-12,rtol=0.)
    ga=torch.autograd.grad(a["feature"].sum(),h,retain_graph=True)[0]
    gc=torch.autograd.grad(c["feature"].sum(),h)[0]
    torch.testing.assert_close(ga,gc,atol=1.e-12,rtol=0.)
    assert ga.norm()>0
    # Vertex-count pooling and even a lumped area*vertex product differ.
    assert (w[:,0]@h.detach()[:,0]/w[:,0].sum()).item()==1.


def test_native_bone_surface_pool_preserves_overlapping_sheet_evidence():
    from models.rss_vnext.surface_conditioning_measure_v1 import native_bone_surface_pool_v1
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    d=torch.float64
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=d).repeat(2,1)
    w=torch.eye(2,dtype=d).repeat_interleave(3,0)
    h=torch.tensor([[2.],[2.],[2.],[7.],[7.],[7.]],dtype=d)
    witness=NativeFaceLayerSamplesV1(x,torch.arange(6).reshape(2,3),torch.tensor([1,2]),
        torch.tensor([4,9]),torch.arange(2),torch.full((2,3),1/3,dtype=d),"a"*64,"b"*64)
    a=native_bone_surface_pool_v1(witness=witness,vertex_features=h,vertex_weights=w)
    torch.testing.assert_close(a["mass"],torch.tensor([.5,.5],dtype=d))
    torch.testing.assert_close(a["feature"][:,0],torch.tensor([2.,7.],dtype=d))
    torch.testing.assert_close(a["centroid"][0],a["centroid"][1])
