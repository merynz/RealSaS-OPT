import torch
import pytest
from models.rss_vnext.native_local_trs_pose_v1 import factor_native_local_trs_v1 as factor,native_local_trs_worlds_v1 as fk,native_local_trs_skin_matrices_v1 as skin

def test_exact_chain_and_gradient():
    p=(-1,0,1);d=torch.float64;t=torch.tensor([[1.,2,3],[.2,.4,0],[0,1,0]],dtype=d);r=torch.tensor([[1.,0,0,0,1,0],[.7,.7,0,-.7,.7,0],[0.,1,0,0,0,1]],dtype=d);s=torch.tensor([[.2,-.1,.3],[0,.1,0],[.3,.4,-.2]],dtype=d)
    a=fk(p,t,r,s);v=factor(a,p);torch.testing.assert_close(fk(p,**v),a,atol=1e-12,rtol=1e-12)
    v={k:z.detach().requires_grad_() for k,z in v.items()};linear=torch.linalg.inv(a.detach()[:,:3,:3]);ib=torch.eye(4,dtype=d).repeat(3,1,1);ib[:,:3,:3]=linear;ib[:,:3,3]=-(linear@a.detach()[:,:3,3,None])[...,0];ib.requires_grad_();m=skin(p,**v,inverse_bind=ib);torch.testing.assert_close(m,torch.eye(4,dtype=d).expand(3,4,4));m.sum().backward();assert all(z.grad is not None and z.grad.abs().sum()>0 and torch.isfinite(z.grad).all() for z in [*v.values(),ib])

def test_scale_and_child_translation():
    p=(-1,0);t=torch.tensor([[0.,0,0],[1.,2,3]]);r=torch.tensor([1.,0,0,0,1,0]).repeat(2,1);s=torch.zeros(2,3);s[0,0]=torch.tensor(2.).log();w=fk(p,t,r,s);torch.testing.assert_close(w[1,:3,3],torch.tensor([2.,2,3]))

def test_shear_hold():
    w=torch.eye(4)[None];w[0,0,1]=.1
    with pytest.raises(ValueError,match='NONTRS_HOLD'):factor(w,(-1,))

def test_reflection_hold():
    w=torch.eye(4)[None];w[0,0,0]=-1
    with pytest.raises(ValueError,match='NONTRS_HOLD'):factor(w,(-1,))

def test_graph_hold():
    with pytest.raises(ValueError,match='GRAPH_HOLD'):factor(torch.eye(4).expand(2,4,4),(1,0))

def test_source_free_batched_forest():
    p=(-1,-1,1);r=torch.tensor([1.,0,0,0,1,0]).repeat(2,3,1);t=torch.randn(2,3,3);s=torch.zeros_like(t);w=fk(p,t,r,s);v=factor(w,p);torch.testing.assert_close(fk(p,**v),w.double());assert w.shape==(2,3,4,4)


def test_material_owner_applies_origin_after_blending():
    from models.rss_vnext.material_record_pose_v1 import native_trs_replay_candidate_v1
    d=torch.float64;x=torch.tensor([[1.,2.,3.],[0.,1.,0.]],dtype=d)
    # Small source quantization residual is intentionally not renormalized.
    w=torch.tensor([[.99999],[1.00001]],dtype=d)
    t=torch.tensor([[2.,0.,0.]],dtype=d)
    r=torch.tensor([[1.,0,0,0,1,0]],dtype=d)
    s=torch.zeros_like(t);ib=torch.eye(4,dtype=d)[None];o=torch.tensor([5.,-2.,1.],dtype=d)
    y=native_trs_replay_candidate_v1(x,w,parents=(-1,),translation=t,rotation6d=r,
        logscale=s,inverse_bind=ib,output_origin_offset=o)
    torch.testing.assert_close(y,(x+t)*w+o,atol=1e-12,rtol=1e-12)
