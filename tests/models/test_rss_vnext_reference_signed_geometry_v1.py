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


def test_proposal_only_queries_observed_vertices_and_reports_missed_island():
    from models.rss_vnext.reference_signed_geometry_v1 import (
        scan_reference_proposal_v1, compare_reference_proposal_coverage_v1,
    )
    from models.rss_vnext.sparse_layer_sign_scan_v1 import scan_exhaustive_signed_grid_v1
    # Small island lies on fine grid but between coarse lattice points.
    def field(x):
        main = torch.linalg.vector_norm(x + .5, dim=-1) - .23
        island = torch.linalg.vector_norm(x - .75, dim=-1) - .065
        return torch.minimum(main, island)
    device = torch.device("cpu")
    kw = dict(resolution=(32,32,32),device=device,scene_dtype=torch.float32,query_chunk=1024)
    negative, observed, cubes = scan_reference_proposal_v1(
        field, coarse_resolution=(4,4,4), **kw)
    full = scan_exhaustive_signed_grid_v1(field, **kw)
    result = compare_reference_proposal_coverage_v1(
        negative=negative, observed=observed, exhaustive_negative=full,
        resolution=kw["resolution"])
    assert result["proposal_crossing_cube_count"] == len(cubes)
    assert result["missed_crossing_cube_count"] > 0
    assert result["evaluated_vertex_count"] < result["fine_vertex_count"]
    assert not negative[~observed].any()


def test_proposal_crossings_match_exhaustive_when_all_vertices_observed():
    from models.rss_vnext.reference_signed_geometry_v1 import proposal_surface_cube_ids_v1
    from models.rss_vnext.experts.iris.vnext.flexicubes_sparse_v1 import exhaustive_surface_cube_ids_v1
    g = torch.Generator().manual_seed(123)
    n = torch.rand(4,5,6,generator=g) < .3
    kw = dict(resolution=(3,4,5))
    torch.testing.assert_close(proposal_surface_cube_ids_v1(n,torch.ones_like(n),**kw),
                               exhaustive_surface_cube_ids_v1(n,**kw))
    observed = torch.ones_like(n)
    n = torch.zeros_like(n)
    n[1,1,1] = True
    observed[2,1,1] = False
    with pytest.raises(ValueError,match="NEGATIVE_FRONTIER"):
        proposal_surface_cube_ids_v1(n,observed,**kw)
