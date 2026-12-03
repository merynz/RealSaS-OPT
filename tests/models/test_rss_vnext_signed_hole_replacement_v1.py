import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext.flexicubes_surface_evidence import (
    signed_hole_loss_v1, signed_grid_shape_v1, signed_surface_hole_regularizer_v1,
)


def test_reference_directed_edge_loss_and_gradient():
    x=torch.tensor([[[[.5,-.2,1.]]]],requires_grad=True)
    actual=signed_hole_loss_v1(x)
    torch.testing.assert_close(actual,torch.nn.functional.softplus(x[0,0,0,[0,2]]).sum())
    actual.backward()
    torch.testing.assert_close(x.grad.flatten(),torch.tensor([torch.sigmoid(torch.tensor(.5)),0.,torch.sigmoid(torch.tensor(1.))]))
    eligible=torch.tensor([[[[True,True,False]]]])
    torch.testing.assert_close(signed_hole_loss_v1(x,eligible=eligible),torch.nn.functional.softplus(x[0,0,0,0]))


def test_live_witness_only_complete_signed_grid_and_no_fake_open_closure():
    xyz=torch.cartesian_prod(torch.arange(2.),torch.arange(3.),torch.arange(4.))[None]
    field=(xyz[...,0]-.5).requires_grad_()
    w=SimpleNamespace(source_policy="SIGNED_HYPOTHESIS_ONLY",sparse_product_resolution=None,
                      sample_grid_xyz=xyz,signed_field_grid=field)
    assert signed_grid_shape_v1(xyz)==(2,3,4)
    loss=signed_surface_hole_regularizer_v1(w,expected_cells=(1,2,3))
    torch.testing.assert_close(loss,torch.nn.functional.softplus(torch.tensor(.5))*12)
    loss.backward()
    assert not field.grad[:,:12].any() and field.grad[:,12:].min()>0
    with pytest.raises(ValueError,match="GRID_RESOLUTION_DRIFT"):
        signed_surface_hole_regularizer_v1(w,expected_cells=(2,2,3))
    w.sample_grid_xyz=xyz.flip(1)
    with pytest.raises(ValueError,match="GRID_ORDER"):
        signed_surface_hole_regularizer_v1(w,expected_cells=(1,2,3))
    w.sample_grid_xyz=xyz
    w.source_policy="OPEN_UDF"
    with pytest.raises(ValueError,match="DENSE_SIGNED_FIELD_REQUIRED"):
        signed_surface_hole_regularizer_v1(w,expected_cells=(1,2,3))
    w.source_policy="SIGNED_HYPOTHESIS_ONLY"
    w.sparse_product_resolution=(1,2,3)
    with pytest.raises(ValueError,match="DENSE_SIGNED_FIELD_REQUIRED"):
        signed_surface_hole_regularizer_v1(w,expected_cells=(1,2,3))
