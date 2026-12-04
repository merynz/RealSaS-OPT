import pytest
import torch
from models.rss_vnext.material_canonical_frame_v1 import (
    CanonicalProfileV1, SCALE_EDGES, calibrate_anatomical_frame_v1,
    CanonicalGridAdapterV1, canonical_axis_bins_v1, canonical_axis_unbins_v1,
)
from models.rss_vnext.material_record_pose_v1 import (
    bind_to_canonical_v1, realize_reference_bind_v1,
)


def frame():
    p=CanonicalProfileV1.provisional_a()
    r=p.xyz.new_tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    return calibrate_anatomical_frame_v1(p, 3.7*p.xyz@r.T+p.xyz.new_tensor([5.,7.,-2.]),
        torch.ones(19,dtype=torch.bool),torch.ones(len(SCALE_EDGES),dtype=torch.bool))


def test_similarity_conjugation_commutes_with_indexed_lbs_and_barycentric():
    f=frame()
    x=f.origin.new_tensor([[1.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    w=x.new_tensor([[.5,.5],[1.,0.],[0.,1.]])
    m=torch.eye(4,dtype=x.dtype).repeat(2,2,1,1)
    m[0,1,:3,:3]=x.new_tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    m[1,0,:3,3]=x.new_tensor([2.,-1.,3.])
    a=f.source_skin_to_anatomical(m)
    for i in range(2):
        lhs=f.to_anatomical(bind_to_canonical_v1(x,w,m[i]))
        rhs=bind_to_canonical_v1(f.to_anatomical(x),w,a[i])
        torch.testing.assert_close(lhs,rhs)
        torch.testing.assert_close(lhs.mean(0),rhs.mean(0))


def test_explicit_bind_and_inverse_not_naive_rebind():
    x=torch.tensor([[1.,0.,0.]],dtype=torch.double)
    w=x.new_tensor([[.5,.5]])
    m=torch.eye(4,dtype=x.dtype).repeat(2,1,1)
    m[1,:3,:3]=x.new_tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    a=bind_to_canonical_v1(x,w,m)
    r=realize_reference_bind_v1(a,w,m,min_singular_value=.01,max_residual=1e-10)
    torch.testing.assert_close(r.bind_xyz,x)
    wrong=bind_to_canonical_v1(a,w,torch.linalg.inv(m))
    torch.testing.assert_close(wrong,x.new_tensor([[.5,0.,0.]]))
    with pytest.raises(ValueError,match="REPLAY_HOLD"):
        realize_reference_bind_v1(a,w,m,min_singular_value=.01,max_residual=1e-10,bind_candidate=a)
    m[1,:3,:3]=x.new_tensor([[-1.,0.,0.],[0.,-1.,0.],[0.,0.,1.]])
    a=bind_to_canonical_v1(x,w,m)
    with pytest.raises(ValueError,match="SINGULAR_HOLD"):
        realize_reference_bind_v1(a,w,m,min_singular_value=.01,max_residual=1e-10)
    supplied=x.clone().requires_grad_()
    r=realize_reference_bind_v1(a,w,m,min_singular_value=.01,max_residual=1e-10,bind_candidate=supplied)
    assert r.realization=="EXPLICIT_INDEXED_BIND"
    r.replay_xyz.sum().backward()
    torch.testing.assert_close(supplied.grad,x.new_tensor([[0.,0.,1.]]))


def test_axis_bins_share_extent_and_reject_clipping():
    x=torch.tensor([[-.5,0.,0.],[1.,2.,0.],[9.,0.,0.]],dtype=torch.double)
    a=CanonicalGridAdapterV1.from_extent(x.amin(0),x.amax(0),fill=.95)
    kw=dict(coord_min=-1.,coord_max=1.,coord_bins=256)
    bins=canonical_axis_bins_v1(x,a,**kw)
    y=canonical_axis_unbins_v1(bins,a,**kw)
    assert float((y-x).abs().max())<=1./255/a.factor+1e-9
    assert torch.equal(canonical_axis_bins_v1(x[:2],a,**kw),bins[:2])
    with pytest.raises(ValueError,match="OUT_OF_SUPPORT"):
        canonical_axis_bins_v1(x+100,a,**kw)
