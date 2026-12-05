import pytest
import torch
from models.rss_vnext.material_record_gamma_v1 import local_gamma_v1,compare_local_gamma_v1,part_category_matrix_v1


def fixture():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
    f=torch.tensor([[0,1,2]])
    s=torch.tensor([[[1.,0.],[0.,1.],[0.,1.]]],dtype=x.dtype)
    w=torch.tensor([[1.,0.],[0.,1.],[0.,1.]],dtype=x.dtype)
    q=torch.eye(2,dtype=x.dtype)
    boxes=torch.tensor([[[-1.,-1.,-1.],[2.,2.,2.]]],dtype=x.dtype)
    return x,f,s,w,q,boxes


def test_exact_p1_product_and_permutation():
    x,f,s,w,q,boxes=fixture()
    a=local_gamma_v1(x,f,s,w,q,boxes)
    torch.testing.assert_close(a.numerator[0],torch.tensor([[1/12,1/12],[1/12,1/4]],dtype=x.dtype))
    torch.testing.assert_close(a.layer_mass[0],torch.tensor([1/6,1/3],dtype=x.dtype))
    p=torch.tensor([2,0,1]);j=torch.tensor([1,0])
    b=local_gamma_v1(x[p],p.argsort()[f[:,[1,2,0]]],s[:,[1,2,0]],w[p][:,j],q[j],boxes)
    loss,known=compare_local_gamma_v1(a,b,min_area=1e-5)
    assert loss<1e-28 and known.all()


def test_skin_and_semantic_gradients_and_unknown_hold():
    x,f,s,w,q,boxes=fixture(); a=local_gamma_v1(x,f,s,w,q,boxes)
    p=torch.tensor([[.5,.5],[.5,.5],[.5,.5]],dtype=x.dtype,requires_grad=True)
    ss=(.9*s+.05).requires_grad_()
    b=local_gamma_v1(x,f,ss,p,q,boxes)
    loss,known=compare_local_gamma_v1(b,a,min_area=1e-5);loss.backward()
    assert loss>0 and p.grad.abs().sum()>0 and ss.grad.abs().sum()>0
    unknown=local_gamma_v1(x,f,s,w,q*0,boxes)
    with pytest.raises(ValueError,match='NO_QUALIFIED'): compare_local_gamma_v1(b,unknown,min_area=1e-5)
    absent=local_gamma_v1(x,f,s*0,w,q,boxes)
    with pytest.raises(ValueError,match='PREDICTED_LAYER'): compare_local_gamma_v1(absent,a,min_area=1e-5)


def test_part_categories_share_branch_and_residual():
    ids=torch.tensor([1,-1,0,1]); l=torch.randn(4,3,dtype=torch.double,requires_grad=True)
    q=part_category_matrix_v1(ids,l,2)
    torch.testing.assert_close(q[0],q[3]); assert q[1].tolist()==[0.,0.,1.]
    torch.testing.assert_close(q.sum(-1),torch.ones(4,dtype=q.dtype))
    alt=part_category_matrix_v1(torch.where(ids>=0,1-ids,ids),l,2)
    torch.testing.assert_close(q,alt)
    q[:,0].sum().backward();assert l.grad[0].abs().sum()>0 and not l.grad[1].any()
