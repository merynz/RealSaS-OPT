import pytest
import torch
from dataclasses import replace
from models.rss_vnext.material_record_codec_v1 import RealizedMaterialRecordsV1
from models.rss_vnext.material_record_edit_v1 import MaterialEditSurfaceV1
from models.rss_vnext.material_record_edited_bind_v1 import edited_bind_vertices_v1, edited_canonical_cycle_v1


def fixture():
    a = torch.tensor([[.3, 0., 0.], [.3, .5, 0.], [.3, 0., .5], [.9, .1, .1]], dtype=torch.double, requires_grad=True)
    b = torch.tensor([[.2, .1, .1]], dtype=torch.double, requires_grad=True)
    surface = MaterialEditSurfaceV1(RealizedMaterialRecordsV1(a, torch.zeros(4, 8),
        torch.zeros(2, 8), torch.tensor([0, 3, 4])), torch.tensor([[0, 1, 2], [0, 2, 3]]),
        torch.tensor([[0, 0, -1], [0, 1, -1], [1, 0, -1], [2, 0, 0]]),
        torch.tensor([[0, 0], [1, 0]]), torch.tensor([[0, 1, 2], [-1, -1, -1]]), b)
    w = torch.tensor([[.5, .5], [.5, .5], [.5, .5], [1., 0.]], dtype=torch.double, requires_grad=True)
    m = torch.eye(4, dtype=torch.double).repeat(2, 1, 1)
    m[1, 0, 3] = .6
    return surface, w, m.requires_grad_()


def test_retained_inverse_and_added_bind_identity():
    s, w, m = fixture()
    b = edited_bind_vertices_v1(s, w, m, min_singular_value=.01, chunk=2)
    torch.testing.assert_close(b[:3], s.bank.xyz[:3] - torch.tensor([.3, 0., 0.], dtype=b.dtype))
    assert torch.equal(b[-1:], s.generated_bind_xyz)
    # ADD's mismatch cannot be hidden by re-solving its own bind coordinate.
    posed, loss = edited_canonical_cycle_v1(b, w, m, s.bank.xyz, torch.ones(4))
    torch.testing.assert_close(posed[:3], s.bank.xyz[:3])
    torch.testing.assert_close(loss, torch.tensor(.7**2/4, dtype=b.dtype))
    (loss + b.square().sum()).backward()
    for p in (s.bank.xyz, s.generated_bind_xyz, w, m):
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0


def test_invalid_lineage_and_singular_retained_hold():
    s, w, m = fixture()
    bad = replace(s, vertex_lineage=s.vertex_lineage[[3, 1, 2, 0]])
    with pytest.raises(ValueError, match='ADDED_ADDRESS_DOMAIN'):
        edited_bind_vertices_v1(bad, w, m, min_singular_value=.01)
    m = torch.eye(4, dtype=torch.double).repeat(2, 1, 1)
    m[1, 0, 0] = m[1, 1, 1] = -1
    with pytest.raises(ValueError, match='SINGULAR_HOLD'):
        edited_bind_vertices_v1(s, w, m, min_singular_value=.01)


def test_cycle_uses_fresh_skin_and_measured_mass():
    s, w, m = fixture()
    b = edited_bind_vertices_v1(s, w, m, min_singular_value=.01)
    _, exact = edited_canonical_cycle_v1(b, w, m, s.bank.xyz, torch.tensor([1., 1., 1., 0.]))
    assert exact < 1e-28
    fresh = torch.tensor([[1., 0.]]*4, dtype=w.dtype)
    _, changed = edited_canonical_cycle_v1(b, fresh, m, s.bank.xyz, torch.tensor([1., 1., 1., 0.]))
    torch.testing.assert_close(changed, torch.tensor(.09, dtype=b.dtype))
