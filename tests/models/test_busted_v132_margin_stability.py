import torch
from models.rss_vnext.experts.mira.margin_stability_v132 import lr_scale_v132, signed_margin_v132, weak_anchor_v132, weak_margin_loss_v132

def test_schedule():
    assert lr_scale_v132('ANNEAL_LR',0,2048)==.5
    assert abs(lr_scale_v132('ANNEAL_LR',1024,2048)-.3)<1e-12
    assert lr_scale_v132('ANNEAL_LR',2048,2048)==.1
    assert all(lr_scale_v132('CONTINUE_DUAL',s,2048)==1 for s in (0,1024,2048))

def test_weak_margin_uses_native_labels_and_only_weak_rows():
    t=torch.tensor([[1.,0.],[0.,1.],[1.,0.],[0.,1.]])
    s=torch.tensor([[.2,-2.],[-.3,2.],[2.,-2.],[1.,2.]],requires_grad=True)
    a=weak_anchor_v132(s,t)
    assert a.tolist()==[True,True,False,False]
    torch.testing.assert_close(signed_margin_v132(s,t),torch.tensor([.2,.3,2.,-1.]))
    weak_margin_loss_v132(s,t,a).backward()
    assert s.grad[0,0]<0 and s.grad[1,0]>0 and s.grad[2:].abs().sum()==0
    assert s.grad[0,1]==0 and s.grad[1,1]==0

def test_empty_weak_stratum_is_finite_zero():
    s=torch.tensor([[1.,-1.]],requires_grad=True);t=torch.tensor([[1.,0.]])
    l=weak_margin_loss_v132(s,t,torch.tensor([False]));l.backward()
    assert l==0 and s.grad.abs().sum()==0
