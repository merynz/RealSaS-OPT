import torch
from models.rss_vnext.mira_native_joint_support_field_v1 import (
    native_pair_geometry_v1,NativeJointSupportFieldV1,
    support_field_loss_v1,combine_skin_support_v1,
)

def test_geometry_source_free_and_translation_scale_invariant():
    xyz=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    j=torch.tensor([[0.,0.,0.],[1.,0.,0.]])
    geo=torch.cdist(xyz,j)
    a=native_pair_geometry_v1(xyz,j,(-1,0),geo)
    b=native_pair_geometry_v1(xyz*3+5,j*3+5,(-1,0),geo*3)
    assert a.shape==(3,2,8)
    assert torch.allclose(a,b,atol=1e-6,rtol=0)
    assert a[0,0,3]==0 and a[1,1,3]==0

def test_uniform_initial_support_preserves_existing_decoder_and_backprop():
    torch.manual_seed(108)
    head=NativeJointSupportFieldV1(4,5,6)
    geo=torch.randn(3,2,8);v=torch.randn(3,4);j=torch.randn(2,5);c=torch.randn(2,2,3)
    l=torch.randn(3,2,requires_grad=True)
    s=head(geo,v,j,c)
    assert torch.equal(s,torch.zeros_like(s))
    p=combine_skin_support_v1(l,s)
    assert torch.allclose(p,l.softmax(-1),atol=1e-7,rtol=0)
    t=torch.tensor([[1.,0.],[0.,1.],[.4,.6]])
    a=torch.full((3,),1/3)
    loss=-(t*p.log()).sum()+support_field_loss_v1(s,t,a)
    loss.backward()
    assert torch.isfinite(head.geometry[-1].weight.grad).all()
    assert head.geometry[-1].weight.grad.abs().sum()>0
    assert l.grad.abs().sum()>0

def test_support_loss_has_correct_gradient_without_source_forward_mask():
    logits=torch.zeros(2,3,requires_grad=True)
    t=torch.tensor([[1.,0.,0.],[0.,.7,.3]])
    area=torch.tensor([.4,.6])
    support_field_loss_v1(logits,t,area).backward()
    assert (logits.grad[t>0]<0).all()
    assert (logits.grad[t==0]>0).all()
    assert (combine_skin_support_v1(torch.zeros_like(logits),logits)>0).all()
