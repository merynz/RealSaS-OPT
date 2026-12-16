import torch
from models.rss_vnext.experts.mira.local_relation_v131 import BilinearCompatibilityV131, preservation_v131, fit_hard_pool_v131
from models.rss_vnext.experts.mira.mechanical_pose_loss_v126 import pose_error_v126


def test_bilinear_zero_init_gradient_and_permutation():
    torch.manual_seed(131)
    v,j=torch.randn(5,16),torch.randn(7,16)
    m=BilinearCompatibilityV131();s,w=m(v,j)
    assert not s.count_nonzero() and not w.count_nonzero()
    (s.sum()+w.sum()).backward();assert m.kernel.grad.norm()>0
    with torch.no_grad():m.kernel.normal_()
    p=torch.randperm(7);s,w=m(v,j);ss,ww=m(v,j[p])
    torch.testing.assert_close(s[:,p],ss);torch.testing.assert_close(w[:,p],ww)


def test_native_support_preservation():
    t=torch.tensor([[1.,0.],[0.,1.]])
    q=torch.tensor([[-1.,1.],[1.,-1.]],requires_grad=True)
    preservation_v131(q,t,torch.tensor([True,False])).backward()
    assert q.grad[0,0]<0 and q.grad[0,1]>0 and q.grad[1].abs().sum()==0


def test_fit_pool_ranks_mechanical_error():
    t=torch.tensor([[1.,0.],[0.,1.]])
    mat=torch.eye(4).repeat(1,2,1,1)[:,:,:3,:].clone();mat[:,1,0,3]=2.
    bind=torch.tensor([[0.,0.,0.,1.],[1.,0.,0.,1.]])
    assert fit_hard_pool_v131(torch.tensor([[0.,1.],[0.,1.]]),t,mat,bind,pose_error_v126,k=1).tolist()==[0]
