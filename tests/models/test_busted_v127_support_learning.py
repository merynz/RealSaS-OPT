import torch
from models.rss_vnext.experts.mira.support_learning_v127 import (
    joint_balance_v127, macro_positive_v127, support_metrics_v127,
    nearest_motion_cost_v127, mechanical_support_v127, fit_mining_v127,
)
from models.rss_vnext.experts.mira.native_joint_field_v123 import decode_native_joint_field_v123
from models.rss_vnext.experts.mira.mechanical_pose_loss_v126 import pose_error_v126


def test_joint_macro_and_sampling():
    t=torch.tensor([[1.,0.,0.],[.5,.5,0.],[0.,1.,0.],[1.,0.,0.]])
    counts,p,scale=joint_balance_v127(t)
    assert counts.tolist()==[3,2,0]
    torch.testing.assert_close(p,torch.tensor([1/6,5/12,1/4,1/6]))
    s=torch.tensor([[0.,2.,0.],[.5,0.,0.],[0.,-.5,0.],[1.,0.,0.]],requires_grad=True)
    expected=torch.stack([torch.relu(1-s[t[:,j]>0,j]).square().mean() for j in [0,1]]).mean()
    torch.testing.assert_close(macro_positive_v127(s,t,scale),expected)
    expected.backward();assert s.grad[:,2].abs().max()==0
    m=support_metrics_v127(t,t);assert m['macro_recall']==1 and m['micro_precision']==1 and m['zero_recall']==0


def test_nearest_motion_cost_and_error_gradient():
    # Two fit poses; joint2 shares joint1's transform. Padded anchor must not count.
    matrices=torch.eye(4).repeat(2,3,1,1)[:,:,:3,:].clone()
    matrices[:,1:,0,3]=2.
    b=torch.tensor([[0.,0.,0.,1.],[1.,0.,0.,1.]])
    t=torch.tensor([[1.,0.,0.],[0.,.5,.5]])
    d=nearest_motion_cost_v127(matrices,b,t,4.)
    torch.testing.assert_close(d,torch.tensor([[0.,.5,.5],[.5,0.,0.]]))
    s=torch.tensor([[-1.,1.,-1.],[1.,-1.,-1.]],requires_grad=True);w=torch.zeros_like(s,requires_grad=True)
    l=mechanical_support_v127(s,w,t,matrices,b,4.,decode_native_joint_field_v123);l.backward()
    assert torch.isfinite(l) and l>0 and s.grad[0,0]<0 and s.grad[0,1]>0
    assert w.grad is None # mechanical cost and decoded mass are detached
    p=decode_native_joint_field_v123(s.detach(),w.detach())[0]
    torch.testing.assert_close(fit_mining_v127(p,t,matrices,b,pose_error_v126),torch.tensor([4.,4.]))
