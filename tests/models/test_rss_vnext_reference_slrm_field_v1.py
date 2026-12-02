import pytest
import torch
from models.rss_vnext.reference_slrm_field_v1 import (
    sample_reference_carrier_v1, ReferenceGridV1, ReferenceNeRFFieldV1,
    ReferenceMeshFieldV1, reference_semantic_signed_v1,
    render_reference_midpoints_v1, render_reference_rays_v1,
    reference_importance_depths_v1,
)


def test_triplane_axis_order_and_zero_padding():
    axis=torch.tensor([-.75,-.25,.25,.75])
    yy,xx=torch.meshgrid(axis,axis,indexing="ij")
    p=(xx+2*yy).expand(1,3,80,4,4).clone()
    xyz=torch.tensor([[[.25,-.25,.75],[3.,3.,3.]]])
    h=sample_reference_carrier_v1(p,xyz)
    torch.testing.assert_close(h[0,0,::80],torch.tensor([-.25,1.75,.25]))
    assert not h[0,1].any()


def test_metric_extent_and_deformation():
    grid=ReferenceGridV1((2,2,4))
    xyz=grid.xyz(torch.tensor([0,22,44]))
    torch.testing.assert_close(xyz,torch.tensor([[-.7,-.7,-1.05],[0.,0.,0.],[.7,.7,1.05]]))
    raw=torch.ones_like(xyz)
    torch.testing.assert_close(grid.deform(xyz,raw)-xyz,raw.tanh()/16)


def test_field_separate_heads_and_ancestor():
    nerf=ReferenceNeRFFieldV1()
    mesh=ReferenceMeshFieldV1()
    state={"state_dict":{"lrm_generator.synthesizer.decoder."+k:v.clone()
                         for k,v in nerf.state_dict().items() if k.startswith("net.")}}
    assert len(nerf.restore_ancestor(state))==8
    state["state_dict"].pop(next(iter(state["state_dict"])))
    with pytest.raises(ValueError,match="ANCESTOR_KEYS"):
        nerf.restore_ancestor(state)
    p=torch.randn(1,3,80,4,4,requires_grad=True)
    xyz=torch.rand(1,8,3)*2-1
    m=mesh(p,xyz)
    assert m["H"].shape==(1,8,240)
    raw=mesh.cube_parameters(m["H"].reshape(1,1,8,240))
    assert raw.shape==(1,1,21)
    (raw.sum()+m["field"].sum()+m["rgb"].sum()).backward()
    assert p.grad is not None and p.grad.abs().sum()>0


def test_semantic_equivalent_and_midpoint_math():
    field=torch.tensor([[-.5,-.5]])
    prob=torch.tensor([[[.7,.1,.1,.1],[.1,.1,.1,.7]]])
    torch.testing.assert_close(reference_semantic_signed_v1(field,prob,1),
                               torch.tensor([[.6,-.5]]))
    torch.testing.assert_close(reference_semantic_signed_v1(field,prob,2),
                               torch.tensor([[.6,.6]]))
    depths=torch.tensor([[[[0.],[1.]]]])
    sigma=torch.ones_like(depths)
    rgb=torch.zeros(1,1,2,3)
    p=torch.tensor([.5,.0,.5,.0]).expand(1,1,2,4)
    out=render_reference_midpoints_v1(rgb=rgb,sigma=sigma,probability=p,depth=depths,level=1)
    torch.testing.assert_close(out["alpha"],torch.tensor([[[.25]]]))
    torch.testing.assert_close(out["rgb"],torch.full((1,1,3),.75))


def test_ray_samples_and_gradient():
    field=ReferenceNeRFFieldV1()
    planes=torch.randn(1,3,80,4,4,requires_grad=True)
    origin=torch.tensor([[[0.,0.,-2.],[2.,0.,-2.]]])
    direction=torch.tensor([[[0.,0.,1.],[0.,0.,1.]]])
    result=render_reference_rays_v1(field,planes,origin,direction,level=0,
                                   generator=torch.Generator().manual_seed(42))
    assert result["sample_depths"].shape==(1,2,128,1)
    assert (result["sample_depths"][...,1:,:]>=result["sample_depths"][...,:-1,:]).all()
    torch.testing.assert_close(result["rgb"][0,1],torch.ones(3))
    result["rgb"].sum().backward()
    assert planes.grad is not None and planes.grad.abs().sum()>0


def test_native_isolated_halo_matches_dense_reference():
    from models.rss_vnext.reference_slrm_field_v1 import reference_grid_signed_query_v1
    from models.rss_vnext.semantic_geometry_prior import isolated_role_grid_halo_v1
    grid=ReferenceGridV1((4,4,4),(2.,2.,2.))
    xyz=grid.xyz(torch.arange(125))[None]
    class Field:
        def __call__(self,planes,x):
            role=(x.abs().amax(-1)<.01)
            logits=x.new_zeros((*x.shape[:-1],4))
            logits[...,2]=4.
            logits[...,3]=role.float()*8.
            return dict(field=x.new_full(x.shape[:-1],-.4),semantic=logits.softmax(-1),logits=logits)
    field=Field()
    p=field(None,xyz)
    expected=isolated_role_grid_halo_v1(p["field"],p["logits"],role_index=3,grid_shape=(5,5,5))
    got=reference_grid_signed_query_v1(field,None,xyz,grid,3)
    torch.testing.assert_close(got,expected)
    assert int((got<0).sum())==7
