import pytest
import torch
from models.rss_vnext.material_bind_relation_v1 import basis6d_v1
from models.rss_vnext.native_stability_policy_v8 import (NativeStabilityPolicyV8,
    cycle_basis6d_v8,basis_condition_v8,route_cycle_gradients_v8)

def test_cycle_basis_keeps_forward_and_bounds_near_singular_backward():
    a=torch.tensor([[1e-4,0.,0.,1.,1e-4,0.]],requires_grad=True)
    original=basis6d_v1(a)
    guarded=cycle_basis6d_v8(a,floor=.25)
    torch.testing.assert_close(original,guarded,atol=0,rtol=0)
    # A non-invariant linear readout gives a nonzero rotation derivative.
    g=torch.arange(9,dtype=a.dtype).reshape(1,3,3)
    old=torch.autograd.grad((g*original).sum(),a)[0]
    new=torch.autograd.grad((g*guarded).sum(),a)[0]
    assert bool(torch.isfinite(new).all()) and new.norm()<old.norm()/10
    assert basis_condition_v8(a)["orthogonal_residual_norm"]["min"]==pytest.approx(1e-4)

def test_owner_cycle_projection_and_norm_cap():
    p=torch.nn.Parameter(torch.zeros(2));q=torch.nn.Parameter(torch.zeros(2))
    named=(("axis.frame_6d_head.weight",p),("mira.codec.weight",q))
    a=(torch.tensor([1.,0.]),torch.tensor([0.,2.]))
    b=(torch.tensor([-100.,100.]),torch.tensor([0.,100.]))
    g,report=route_cycle_gradients_v8(named,a,b,ratio=.5)
    torch.testing.assert_close(g[0],torch.tensor([1.,.5]))
    torch.testing.assert_close(g[1],torch.tensor([0.,3.]))
    for x,y in zip(a,g):
        assert torch.dot(x,y-x)>=-1e-6
        assert (y-x).norm()<=.5*x.norm()+1e-6
    assert report["AXIS_HEAD"]["cosine"]<0
    zero,_=route_cycle_gradients_v8(named,a,b,ratio=0.)
    assert all(torch.equal(x,y) for x,y in zip(a,zero))
    suppressed,r=route_cycle_gradients_v8(named,(None,a[1]),b,ratio=.5)
    assert suppressed[0] is None and r["AXIS_HEAD"]["cycle_only_suppressed"]

def test_cycle_schedule_is_explicit():
    p=NativeStabilityPolicyV8(warmup_steps=8,ramp_steps=24,max_cycle_ratio=.5)
    assert p.ratio(0)==p.ratio(7)==0.
    assert p.ratio(8)==pytest.approx(.5/24)
    assert p.ratio(31)==p.ratio(100)==.5
    with pytest.raises(ValueError):NativeStabilityPolicyV8(max_cycle_ratio=2).identity()
