import pytest
import torch
import torch.nn.functional as F

from models.rss_vnext.reference_signed_geometry_v1 import (
    coarse_to_fine_proposal_v1, signed_grid_shape_v1, signed_hole_loss_v1,
)


def test_proposal_matches_literal_dilation_and_nearest():
    x = torch.ones(2, 4, 5, 6)
    x[0, 0, 0, 0] = -1
    x[1, 2, 3, 4] = -1
    mask = torch.zeros_like(x, dtype=torch.bool)
    for b, a, c, d in (x < 0).nonzero().tolist():
        mask[b, max(0, a-1):a+2, max(0, c-1):c+2, max(0, d-1):d+2] = True
    expected = mask.repeat_interleave(2, 1).repeat_interleave(2, 2).repeat_interleave(2, 3)
    assert torch.equal(coarse_to_fine_proposal_v1(x, (8,10,12)), expected)
    assert not coarse_to_fine_proposal_v1(torch.ones_like(x), (8,10,12)).any()


def test_hole_directed_edges_sum_and_gradient():
    x = torch.tensor([[[[.5, -.2, 1.0]]]], requires_grad=True)
    loss = signed_hole_loss_v1(x)
    torch.testing.assert_close(loss, F.softplus(x[0,0,0,[0,2]]).sum())
    loss.backward()
    torch.testing.assert_close(x.grad.flatten(), torch.tensor([torch.sigmoid(torch.tensor(.5)), 0., torch.sigmoid(torch.tensor(1.))]))
    eligible = torch.tensor([[[[True, True, False]]]])
    torch.testing.assert_close(signed_hole_loss_v1(x, eligible=eligible), F.softplus(x[0,0,0,0]))


def test_hole_grid_order_and_no_wrap():
    xyz = torch.cartesian_prod(torch.arange(2.), torch.arange(3.), torch.arange(4.))[None]
    assert signed_grid_shape_v1(xyz) == (2,3,4)
    with pytest.raises(ValueError, match="GRID_ORDER"):
        signed_grid_shape_v1(xyz.flip(1))
    x = torch.ones(1,2,3,4, requires_grad=True)
    loss = signed_hole_loss_v1(x)
    loss.backward()
    assert loss == 0 and not x.grad.any()
