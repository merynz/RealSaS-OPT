import pytest
import torch
from models.rss_vnext.material_record_joint_order_v1 import emitted_articulation_rows_v1
from models.rss_vnext.material_record_pose_v1 import MaterialCanonicalPoseBridgeV1


def test_emitted_order_and_backward():
    h = torch.arange(12., dtype=torch.double).reshape(1, 3, 4).requires_grad_()
    a = emitted_articulation_rows_v1(h, (2, 0, 1))
    assert torch.equal(a, h[:, [2, 0, 1]])
    (a * torch.tensor([1., 2., 3.])[None, :, None]).sum().backward()
    assert torch.equal(h.grad, torch.tensor([2., 3., 1.], dtype=h.dtype)[None, :, None].expand_as(h))


def test_pose_bridge_invariant_to_latent_serialization():
    torch.manual_seed(17)
    bridge = MaterialCanonicalPoseBridgeV1(8, 2).double().eval()
    h = torch.randn(1, 3, 8, dtype=torch.double)
    mem = torch.randn(1, 7, 8, dtype=torch.double)
    pivots = torch.randn(3, 3, dtype=torch.double) * .2
    parents = (-1, 0, 1)
    original = bridge.matrices(emitted_articulation_rows_v1(h, (2, 0, 1)), mem, pivots, parents)
    perm = torch.tensor([1, 2, 0])
    inverse = perm.argsort()
    order = tuple(int(inverse[i]) for i in (2, 0, 1))
    replay = bridge.matrices(emitted_articulation_rows_v1(h[:, perm], order), mem, pivots, parents)
    torch.testing.assert_close(original, replay, rtol=0, atol=0)


@pytest.mark.parametrize('order', [(0, 0, 2), (0, 1), (0, 1, 3), (False, 1, 2), [0, 1, 2]])
def test_invalid_address_order_hold(order):
    with pytest.raises(ValueError, match='JOINT_ORDER_DOMAIN'):
        emitted_articulation_rows_v1(torch.zeros(1, 3, 8), order)
