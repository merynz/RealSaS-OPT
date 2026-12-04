import pytest
import torch
from models.rss_vnext.material_record_behavior_v1 import surface_trace_v1,trace_mmd_v1


def test_own_addresses_and_permutation_invariance():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
    f=torch.tensor([[0,1,2]])
    y=x[None]+torch.tensor([0.,0.,.2],dtype=x.dtype)
    a=surface_trace_v1(x,f,y,max_samples=12)
    p=torch.tensor([2,0,1]); inverse=p.argsort()
    b=surface_trace_v1(x[p],inverse[f][:,[1,2,0]],y[:,p],max_samples=12)
    assert trace_mmd_v1(a,b,bandwidths=(.1,.5),chunk=2)<1e-12
    assert torch.allclose(a.mass.sum(),torch.tensor(1.,dtype=x.dtype))


def test_identical_geometry_different_motion_and_gradient():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
    f=torch.tensor([[0,1,2]])
    a=surface_trace_v1(x,f,x[None],max_samples=12)
    y=(x[None]+torch.tensor([0.,0.,.3],dtype=x.dtype)).requires_grad_()
    b=surface_trace_v1(x,f,y,max_samples=12)
    assert trace_mmd_v1(a,b,bandwidths=(.1,.5),geometry_only=True)<1e-12
    loss=trace_mmd_v1(a,b,bandwidths=(.1,.5),chunk=2)
    assert loss>0
    loss.backward()
    assert y.grad.abs().sum()>0 and torch.isfinite(y.grad).all()


def test_different_vertex_count_and_bounded_sampling():
    x=torch.tensor([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]],dtype=torch.double)
    f=torch.tensor([[0,1,2]])
    a=surface_trace_v1(x,f,x[None],max_samples=12)
    xx=torch.cat((x,torch.tensor([[.5,.5,0.]],dtype=x.dtype)))
    ff=torch.tensor([[0,1,3],[0,3,2]])
    b=surface_trace_v1(xx,ff,xx[None],max_samples=12)
    assert len(a.values)==3 and len(b.values)==6
    torch.testing.assert_close(a.area,b.area)
    assert torch.isfinite(trace_mmd_v1(a,b,bandwidths=(.1,.5),chunk=2))
    small=surface_trace_v1(xx,ff,xx[None],max_samples=3)
    assert len(small.values)==3
    with pytest.raises(ValueError,match='DEGENERATE'):
        surface_trace_v1(x,torch.tensor([[0,0,1]]),x[None],max_samples=12)
