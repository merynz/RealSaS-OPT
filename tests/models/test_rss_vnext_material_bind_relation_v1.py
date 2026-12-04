import torch
from models.rss_vnext.material_bind_relation_v1 import (
    MaterialBindRelationHeadV1, reference_skin_from_bind_relation_v1,
)
from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1
from types import SimpleNamespace


def test_bind_relation_decoder_and_reference_cycle_gradients():
    torch.manual_seed(1)
    head=MaterialBindRelationHeadV1(8)
    out=SimpleNamespace(xyz=torch.randn(1,3,3,requires_grad=True),
        surface_h=torch.randn(1,3,8,requires_grad=True),
        articulation_h=torch.randn(1,2,8,requires_grad=True))
    p=torch.randn(2,3,requires_grad=True)
    r=torch.eye(3).expand(2,3,3)
    b=head(out,p)
    m=reference_skin_from_bind_relation_v1(b,p,r)
    w=torch.tensor([[1.,0.],[.5,.5],[0.,1.]])
    y=bind_to_canonical_v1(b.xyz,w,m)
    loss=(y-out.xyz[0]).square().mean()+b.xyz.square().mean()+b.joint_xyz.square().mean()+b.joint_basis.square().mean()
    loss.backward()
    for x in (head.surface.weight,head.joint.weight,out.surface_h,out.articulation_h,p):
        assert x.grad is not None and bool(torch.isfinite(x.grad).all()) and bool(x.grad.abs().sum()>0)


def test_bind_context_distinguishes_same_reference_different_bind():
    head=MaterialBindRelationHeadV1(8)
    x=torch.zeros(3,3);j=torch.zeros(2,3);r=torch.eye(3).expand(2,3,3)
    a,b=head.encode_context(x,j,x,j,r)
    c,d=head.encode_context(x,j,x+1.,j+1.,r)
    assert not torch.equal(a,c) and not torch.equal(b,d)
