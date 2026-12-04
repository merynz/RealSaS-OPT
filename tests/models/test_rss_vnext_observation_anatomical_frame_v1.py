import torch
from models.rss_vnext.material_observation_anatomical_frame_v1 import (
    ObservationAnatomicalFrameV1, ObservationAnatomicalFrameHeadV1,
)
from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1


def test_grid_and_plane_addresses_share_similarity_without_missing_axis():
    center=torch.tensor([3.,-2.,5.],requires_grad=True)
    log_scale=torch.tensor(2.).log().requires_grad_()
    f=ObservationAnatomicalFrameV1(center,log_scale)
    p=torch.tensor([[.2,.4,.6]],dtype=torch.double)
    q=f.points(p)
    uv=torch.tensor([[[.1,.2,1.,0.,0.],[.1,.3,0.,1.,0.],[.2,.3,0.,0.,1.]]],dtype=torch.double)
    t=f.plane_tokens(uv)
    torch.testing.assert_close(t[0,:,:2],torch.stack((q[0,[0,1]],q[0,[0,2]],q[0,[1,2]])))
    torch.testing.assert_close(t[...,2:],uv[...,2:])
    torch.testing.assert_close(f.as_adapter().to_grid(q.detach()),p)
    t.sum().backward()
    assert center.grad is not None and log_scale.grad is not None


def test_frame_supervision_does_not_change_forward_condition():
    torch.manual_seed(1)
    head=ObservationAnatomicalFrameHeadV1(8)
    x=torch.randn(1,9,8)
    f,token=head(x)
    a=CanonicalGridAdapterV1(torch.zeros(3,dtype=torch.double),1.,1.)
    b=CanonicalGridAdapterV1(torch.ones(3,dtype=torch.double)*5.,3.,.8)
    loss=f.supervision_loss(b)+token.square().mean()
    loss.backward()
    assert bool(torch.isfinite(head.head[-1].weight.grad).all())
    assert float(head.head[-1].weight.grad.abs().sum())>0
    g,other=head(x)
    torch.testing.assert_close(f.center,g.center)
    torch.testing.assert_close(token,other)
    assert f.supervision_loss(a)!=f.supervision_loss(b)
