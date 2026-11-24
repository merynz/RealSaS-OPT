import math
import pytest
import torch
from models.rss_vnext.humanoid_tailorrig_geodesic_skin_v1 import (
    chunked_bone_distribution_v1,_ReciprocalLayer,
)

@pytest.mark.parametrize("with_prior",[False,True])
def test_final_skin_chunks_match_dense_values_and_gradients(with_prior):
    torch.manual_seed(71)
    n,j,d=23,9,7
    ids=torch.tensor([2,0,1,0,2,1,0,2,1])
    owners=torch.arange(n)%4
    q,keys,base,dist,cl,bs,ds,cp=[x.requires_grad_() for x in [
        torch.randn(n,d,dtype=torch.float64),torch.randn(j,d,dtype=torch.float64),
        torch.randn(n,j,dtype=torch.float64),torch.rand(n,j,dtype=torch.float64),
        torch.randn(n,3,dtype=torch.float64),torch.randn((),dtype=torch.float64),
        torch.randn((),dtype=torch.float64),torch.randn(4,j,dtype=torch.float64),
    ]]
    prob=cl.softmax(-1)
    logits=bs.exp()*base+q@keys.T/math.sqrt(d)-torch.nn.functional.softplus(ds)*dist
    if with_prior:
        logits=logits+cp[owners]
    ref=torch.zeros_like(base)
    for g in range(3):
        ix=torch.where(ids==g)[0]
        ref[:,ix]=prob[:,g,None]*logits[:,ix].softmax(-1)
    got=chunked_bone_distribution_v1(
        vertex_queries=q,joint_features=keys,joint_logits=base,bone_geodesic=dist,
        chain_prob=prob,group_ids=ids,base_scale=bs,distance_scale=ds,
        component_prior=cp if with_prior else None,
        component_ids=owners if with_prior else None,chunk=5,
    )
    torch.testing.assert_close(got,ref,atol=1.e-12,rtol=1.e-12)
    target=torch.randn_like(got)
    inputs=[q,keys,base,dist,cl,bs,ds]+([cp] if with_prior else [])
    a=torch.autograd.grad((ref*target).sum(),inputs,retain_graph=True)
    b=torch.autograd.grad((got*target).sum(),inputs)
    for x,y in zip(a,b):
        torch.testing.assert_close(x,y,atol=1.e-11,rtol=1.e-11)

def test_reciprocal_compact_chain_prior_matches_dense():
    torch.manual_seed(12)
    layer=_ReciprocalLayer(8,5).double()
    v=torch.randn(23,8,dtype=torch.float64,requires_grad=True)
    st=torch.randn(9,8,dtype=torch.float64,requires_grad=True)
    d=torch.rand(23,9,dtype=torch.float64)
    t=torch.tensor(.1,dtype=torch.float64,requires_grad=True)
    prior=torch.randn(23,3,dtype=torch.float64,requires_grad=True)
    ix=torch.tensor([2,0,1,0,2,1,0,2,1])
    mass=torch.rand(23,dtype=torch.float64)
    a=layer(v,st,d,t,group_prior=prior.index_select(1,ix),vertex_mass=mass)
    b=layer(v,st,d,t,group_prior=prior,vertex_mass=mass,group_prior_joint_ids=ix)
    for x,y in zip(a,b):
        torch.testing.assert_close(x,y,atol=1.e-12,rtol=1.e-12)
    inputs=(v,st,t,prior,*layer.parameters())
    ga=torch.autograd.grad(sum(x.square().sum() for x in a),inputs)
    gb=torch.autograd.grad(sum(x.square().sum() for x in b),inputs)
    for x,y in zip(ga,gb):
        torch.testing.assert_close(x,y,atol=1.e-10,rtol=1.e-10)
