import pytest
import torch
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
from models.rss_vnext.material_record_pose_v1 import (predicted_canonical_skin_matrices_v1,bind_to_canonical_v1,
    canonical_to_bind_v1,sample_sparse_shape_v1,MaterialCanonicalPoseBridgeV1)


def proposal(missing=False):
    c=torch.cartesian_prod(*(torch.arange(2) for _ in range(3)))
    if missing:c=c[:-1]
    g=torch.zeros(len(c),32,dtype=torch.double);g[:,:3]=c
    m=torch.eye(4,dtype=torch.double);m[:3,:3]*=.5;m[:3,3]=-.25
    return MaterialShapeProposalV1('a'*64,'b'*40,'c'*64,'d'*64,2,c,g,
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]],dtype=torch.double),torch.tensor([[0,1,2]]),m,torch.eye(4,dtype=torch.double))


def test_predicted_forest_fk_and_exact_blended_inverse():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.double,requires_grad=True)
    rot=torch.tensor([[1.,0,0,0,1,0],[0.,1,0,-1,0,0],[1.,0,0,0,1,0]],dtype=torch.double,requires_grad=True)
    t=torch.tensor([[.1,0,0],[5.,5,5],[0.,.2,0]],dtype=torch.double,requires_grad=True)
    m=predicted_canonical_skin_matrices_v1(x,(-1,0,-1),rot,t)
    v=torch.tensor([[2.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.2,.4,.3]],dtype=torch.double,requires_grad=True)
    w=torch.tensor([[0.,1,0],[0,1,0],[0,0,1],[.4,.5,.1]],dtype=torch.double,requires_grad=True)
    a=bind_to_canonical_v1(v,w,m)
    torch.testing.assert_close(a[:3],torch.tensor([[1.1,1,0],[1.1,0,0],[0,1.2,0]],dtype=torch.double))
    torch.testing.assert_close(canonical_to_bind_v1(a,w,m,min_singular_value=.01,chunk=2),v)
    a.square().sum().backward()
    for q in (x,rot,t,v,w):assert q.grad.abs().sum()>0 and torch.isfinite(q.grad).all()
    assert not t.grad[1].any()
    singular=torch.eye(4).repeat(2,1,1);singular[1,0,0]=-1;singular[1,1,1]=-1
    with pytest.raises(ValueError,match='SINGULAR_HOLD'):
        canonical_to_bind_v1(torch.ones(1,3),torch.tensor([[.5,.5]]),singular,min_singular_value=.01)


def test_sparse_read_support_and_gradient():
    a=torch.tensor([[0.,0.,0.],[4.,0.,0.]],dtype=torch.double,requires_grad=True)
    read=sample_sparse_shape_v1(proposal(),a,chunk=1)
    torch.testing.assert_close(read.features[0,:3],torch.full((3,),.5,dtype=torch.double))
    assert read.coverage.tolist()==[1.,0.] and not read.features[1].any()
    read.features.sum().backward();torch.testing.assert_close(a.grad[0],torch.full((3,),2.,dtype=torch.double));assert not a.grad[1].any()
    holes=sample_sparse_shape_v1(proposal(True),a.detach())
    assert holes.coverage.tolist()==[.875,0.]
    torch.testing.assert_close(holes.features[0,:3],torch.full((3,),3/7,dtype=torch.double))


def test_joint_pose_and_feature_path_gradients():
    torch.manual_seed(23)
    model=MaterialCanonicalPoseBridgeV1(8,2).double()
    h=torch.randn(2,8,dtype=torch.double,requires_grad=True)
    ah=torch.randn(1,2,8,dtype=torch.double,requires_grad=True)
    memory=torch.randn(1,6,8,dtype=torch.double,requires_grad=True)
    x=torch.tensor([[0.,0.,0.],[.05,.05,.05]],dtype=torch.double,requires_grad=True)
    w=torch.tensor([[.7,.3],[.4,.6]],dtype=torch.double,requires_grad=True)
    m=model.matrices(ah,memory,x,(-1,0))
    a,features,read=model.transport(proposal(),x,h,w,m)
    loss=features.square().sum()+a.square().sum()+read.features.square().sum()
    loss.backward()
    for t in (h,ah,memory,x,w):assert torch.isfinite(t.grad).all() and t.grad.abs().sum()>0
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
