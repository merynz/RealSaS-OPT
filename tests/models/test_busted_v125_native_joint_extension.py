"""V125 warm candidate contract only; no admission."""
import torch
from models.rss_vnext.experts.mira.native_joint_extension_v125 import (
    NativeJointExtensionV125, reference_conditions_v125,
)


def test_v125_zero_residual_gradient_and_joint_permutation():
    torch.manual_seed(125)
    model=NativeJointExtensionV125(16,24,width=32)
    h,x,j,p,pa,c=(torch.randn(17,16),torch.randn(17,3),torch.randn(9,24),
                  torch.randn(9,3),torch.randn(9,3),torch.randn(9,4,4))
    context=torch.randn_like(j);distance=torch.rand(17,9)
    s,w=model(h,x,j,p,pa,c,context,distance)
    assert s.abs().max()==0 and w.abs().max()==0
    (s.mean()+w.mean()).backward()
    for g in (model.field.vout.weight.grad,model.distance[-1].weight.grad):
        assert g is not None and torch.isfinite(g).all() and g.norm()>0
    torch.optim.SGD(model.parameters(),lr=.01).step()
    s,w=model(h,x,j,p,pa,c,context,distance)
    perm=torch.randperm(9);inv=perm.argsort()
    ss,ww=model(h,x,j[perm],p[perm],pa[perm],c[perm],context[perm],distance[:,perm])
    torch.testing.assert_close(s,ss[:,inv],atol=1e-6,rtol=1e-5)
    torch.testing.assert_close(w,ww[:,inv],atol=1e-6,rtol=1e-5)


def test_v125_reference_conditions_native_graph_not_semantic_part():
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
                      [0.,0.,.1],[1.,0.,.1],[0.,1.,.1]])
    faces=torch.tensor([[0,1,2],[3,4,5]],dtype=torch.long)
    piv=torch.tensor([[0.,0.,0.],[.5,0.,0.],[.7,.2,0.],[.6,.3,.1]])
    parents=(-1,0,1,1);par=piv[torch.tensor([0,0,1,1])]
    j=torch.arange(4*8,dtype=torch.float32).reshape(4,8)
    eu,geo,ctx,record=reference_conditions_v125(xyz,piv,par,j,faces,parents)
    assert eu.shape==geo.shape==(6,4) and ctx.shape==j.shape
    assert torch.isfinite(geo).all() and torch.isfinite(ctx).all()
    assert record['components']==2 and record['parent_edges']==3 and record['paths']==3
    assert record['part_event_context']=='UNAVAILABLE_NOT_IN_FACTORS'
    assert not torch.equal(eu,geo)
