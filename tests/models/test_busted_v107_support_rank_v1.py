import torch
from tools.truth_foundry.native_mira_r4_court_v107 import support_rank_loss, support_oracle

def test_support_rank_prefers_source_addresses_and_is_differentiable():
    t=torch.tensor([[1.,0.,0.],[0.,.7,.3]])
    a=torch.tensor([.4,.6])
    area=a@(t>0).float()
    good=torch.tensor([[.9,.05,.05],[.05,.6,.35]])
    bad=torch.tensor([[.05,.9,.05],[.8,.1,.1]])
    assert support_rank_loss(good,t,a,area)<support_rank_loss(bad,t,a,area)
    logits=bad.log().requires_grad_()
    loss=support_rank_loss(logits.softmax(-1),t,a,area)
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0,0]<0 and logits.grad[0,1]>0

def test_support_rank_all_positive_and_zero_support_joint():
    t=torch.tensor([[.5,.5],[1.,0.]])
    a=torch.tensor([1.,0.])
    p=t.clone().requires_grad_()
    loss=support_rank_loss(p,t,a,a@(t>0).float())
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(p.grad).all()
    assert loss==0

def test_support_oracle_only_renormalizes_existing_prediction():
    p=torch.tensor([[.3,.2,.5]])
    target=torch.tensor([[.1,.9,0.]])
    original=p.clone()
    q,missing=support_oracle(p,target)
    assert missing==0 and torch.allclose(q,torch.tensor([[.6,.4,0.]]))
    assert torch.equal(p,original)
    q,missing=support_oracle(torch.tensor([[0.,0.,1.]]),target)
    assert q is None and missing==1
