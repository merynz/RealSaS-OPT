from __future__ import annotations

import torch
import pytest

from models.rss_vnext.realsas_joint_slrm_render_v1 import (
    STAGE_1,STAGE_2,STAGE_3,RealSaSJointTargetV1,
    render_realsas_joint_rays_v1,render_realsas_joint_from_shared_scene_v1,
    RealSaSFlexiCubesLayerRasterV1,
    realsas_joint_stage_loss_v1,
)


def _rays(*,remove_cover=False):
    # Two aligned samples: near outer red and far inner blue.
    # Strong density; removing outer semantic exposes the rear color.
    density=torch.tensor([[[4.,4.]]],requires_grad=True)
    rgb=torch.tensor([[[[6.,-6.,-6.],[-6.,-6.,6.]]]],requires_grad=True)
    roles=torch.tensor([[[[8.,-8.],[-8.,8.]]]],requires_grad=True)
    keep=torch.tensor([[[not remove_cover,True]]],dtype=torch.bool)
    render=render_realsas_joint_rays_v1(
        density_logit=density,rgb_logit=rgb,role_logits=roles,
        ray_delta=torch.ones((1,1,2)),
        ray_depth=torch.tensor([[[.2,.8]]]),
        inside_cube=torch.ones((1,1,2),dtype=torch.bool),
        keep_roles=keep,
    )
    return render,density,rgb,roles


def _target(stage=STAGE_1):
    return RealSaSJointTargetV1(
        rgb_white=torch.rand((1,1,3)),
        alpha=torch.ones((1,1,1)),
        role_indices=torch.tensor([[1]],dtype=torch.long),
        qualified_rgb_mask=torch.ones((1,1),dtype=torch.bool),
        qualified_mask_mask=torch.ones((1,1),dtype=torch.bool),
        qualified_role_mask=torch.ones((1,1),dtype=torch.bool),
        source_3d_truth_binding_sha256="a"*64,
        layer_name="all" if stage==STAGE_1 else "peeled",
        stage=stage,
    )


def test_occluded_surface_peeling_exposes_inner_rgb_and_semantic_and_geometry_gradients():
    all_view,density,rgb,roles=_rays()
    peeled,_,_,_=_rays(remove_cover=True)
    assert all_view.rgb_premultiplied[0,0,0]>all_view.rgb_premultiplied[0,0,2]
    assert peeled.rgb_premultiplied[0,0,2]>peeled.rgb_premultiplied[0,0,0]
    assert peeled.semantic_posterior[0,0,1]>all_view.semantic_posterior[0,0,1]
    losses=realsas_joint_stage_loss_v1(all_view,_target())
    losses["total"].backward()
    assert density.grad.abs().sum()>0
    assert rgb.grad.abs().sum()>0
    assert roles.grad.abs().sum()>0


def test_nerf_multilayer_loss_never_borrows_mesh_stage_normals_depth():
    render,*_=_rays(remove_cover=True)
    loss=realsas_joint_stage_loss_v1(render,_target(STAGE_2))
    assert set(loss)=={"rgb_mse","mask_mse","semantic_ce","total"}
    assert torch.isfinite(loss["total"])
    with pytest.raises(ValueError,match="MESH_TARGET_ON_NERF_STAGE"):
        realsas_joint_stage_loss_v1(
            render,_target(STAGE_2),
            mesh_raster=object(),
        )


def test_stage3_requires_independent_mesh_render_and_all_3_losses():
    render,*_=_rays()
    with pytest.raises(ValueError,match="STAGE3_REQUIRES_FLEXICUBES_MESH_RENDER"):
        realsas_joint_stage_loss_v1(render,_target(STAGE_3))
    mesh=RealSaSFlexiCubesLayerRasterV1(
        rgb_white_composite=torch.tensor([[[.8,.2,.2]]],requires_grad=True),
        alpha=torch.ones((1,1,1)),
        semantic_posterior=torch.tensor([[[.2,.8]]],requires_grad=True),
        normal_xyz=torch.tensor([[[0.,0.,1.]]],requires_grad=True),
        depth=torch.tensor([[[.6]]],requires_grad=True),
        flexicubes_deformation_regularizer=torch.tensor(.2,requires_grad=True),
        source_scene_prediction_sha256="f"*64,
        mesh_surface_prediction_sha256="e"*64,
        semantic_layer_name="peeled",rasterizer_identity="test-fake-not-prod",
    )
    params=dict(
        mesh_raster=mesh,
        target_normal=torch.tensor([[[0.,1.,0.]]]),
        target_depth=torch.tensor([[[.3]]]),
        qualified_normal_mask=torch.ones((1,1),dtype=torch.bool),
        qualified_depth_mask=torch.ones((1,1),dtype=torch.bool),
    )
    loss=realsas_joint_stage_loss_v1(render,_target(STAGE_3),**params)
    assert torch.allclose(loss["normal_cosine"],torch.tensor(1.))
    assert torch.allclose(loss["depth_l1"],torch.tensor(.3))
    assert torch.allclose(loss["flexicubes_deformation"],torch.tensor(.2))
    loss["total"].backward()
    assert mesh.normal_xyz.grad is not None
    assert mesh.depth.grad is not None
    assert mesh.rgb_white_composite.grad.abs().sum()>0
    assert mesh.semantic_posterior.grad.abs().sum()>0


def test_mesh_stage3_does_not_require_any_nerf_ray_prediction():
    from dataclasses import replace
    mesh=RealSaSFlexiCubesLayerRasterV1(
        rgb_white_composite=torch.ones((1,1,3),requires_grad=True)*.4,
        alpha=torch.ones((1,1,1),requires_grad=True)*.8,
        semantic_posterior=torch.tensor([[[.2,.8]]],requires_grad=True),
        normal_xyz=torch.tensor([[[0.,0.,1.]]],requires_grad=True),
        depth=torch.tensor([[[.6]]],requires_grad=True),
        flexicubes_deformation_regularizer=torch.tensor(.1,requires_grad=True),
        source_scene_prediction_sha256="a"*64,mesh_surface_prediction_sha256="b"*64,
        semantic_layer_name="peeled",rasterizer_identity="nvdiffrast-cpu-standin",
    )
    terms=realsas_joint_stage_loss_v1(
        None,_target(STAGE_3),mesh_raster=mesh,
        target_normal=torch.tensor([[[0.,0.,1.]]]),
        target_depth=torch.tensor([[[.5]]]),
        qualified_normal_mask=torch.ones((1,1),dtype=torch.bool),
        qualified_depth_mask=torch.ones((1,1),dtype=torch.bool),
    )
    terms["total"].backward()
    assert torch.isfinite(terms["total"])
    assert mesh.semantic_posterior.grad.abs().sum()>0
    with pytest.raises(ValueError,match="NERF_STAGE_RAYS_REQUIRED"):
        realsas_joint_stage_loss_v1(None,_target(STAGE_1))


def test_generated_pseudotruth_and_bad_role_mask_rejected():
    from dataclasses import replace
    render,*_=_rays()
    with pytest.raises(ValueError,match="TEACHER_NOT_ADMITTED_3D_RENDER"):
        realsas_joint_stage_loss_v1(
            render,replace(_target(),generated_completion_used_as_truth=True))
    with pytest.raises(ValueError,match="JOINT_RAY_GEOMETRY_OR_ROLE_DOMAIN"):
        render_realsas_joint_rays_v1(
            density_logit=torch.ones((1,1,2)),
            rgb_logit=torch.zeros((1,1,2,3)),
            role_logits=torch.ones((1,1,2,2)),
            ray_delta=torch.ones((1,1,2)),ray_depth=torch.ones((1,1,2)),
            inside_cube=torch.ones((1,1,2),dtype=torch.bool),
            keep_roles=torch.zeros((1,1,2),dtype=torch.bool),
        )


class _MiniIRIS:
    def query(self,planes,points):
        return {"H":points+planes.mean()*0.}


def test_joint_render_from_one_shared_H_not_separate_semantic_graphics_scene():
    import torch.nn as nn
    graphics=nn.Linear(3,5)
    roles=nn.Linear(3,2)
    coords=torch.tensor([[[[.1,.1,.1],[.2,.1,.1]]]],requires_grad=True)
    out=render_realsas_joint_from_shared_scene_v1(
        iris=_MiniIRIS(),
        scene_triplanes=torch.zeros((1,3,2,2,2)),
        sample_xyz=coords,
        ray_delta=torch.full((1,1,2),.25),
        ray_depth=torch.tensor([[[.2,.8]]]),
        ray_direction=torch.tensor([[[0.,0.,1.]]]),
        keep_roles=torch.ones((1,1,2),dtype=torch.bool),
        shared_graphics_head=graphics,
        shared_semantic_role_head=roles,
    )
    (out.rgb_white_composite.sum()+out.semantic_posterior[...,0].sum()).backward()
    assert graphics.weight.grad.abs().sum()>0
    assert roles.weight.grad.abs().sum()>0


def test_no_unknown_generated_pixel_can_gain_source_authority():
    render,*_=_rays()
    assert render.authority=="PREDICTED_SHARED_TRIPLANE_JOINT_FIELDS_NOT_SOURCE_TRUTH"



def test_realsas_stage3_mesh_semantic_graphics_must_not_use_nerf_color():
    from dataclasses import replace
    nerf,*_=_rays()
    mesh=RealSaSFlexiCubesLayerRasterV1(
        rgb_white_composite=torch.tensor([[[.3,.8,.1]]],requires_grad=True),
        alpha=torch.tensor([[[.8]]],requires_grad=True),
        semantic_posterior=torch.tensor([[[.1,.9]]],requires_grad=True),
        normal_xyz=torch.tensor([[[0.,0.,1.]]],requires_grad=True),
        depth=torch.tensor([[[.6]]],requires_grad=True),
        flexicubes_deformation_regularizer=torch.tensor(.1,requires_grad=True),
        source_scene_prediction_sha256="e"*64,
        mesh_surface_prediction_sha256="f"*64,
        semantic_layer_name="peeled",rasterizer_identity="nvdiffrast-standin-cpu",
    )
    target=_target(STAGE_3)
    kwargs=dict(mesh_raster=mesh,target_normal=torch.tensor([[[0.,0.,1.]]]),
        target_depth=torch.tensor([[[.6]]]),
        qualified_normal_mask=torch.ones((1,1),dtype=torch.bool),
        qualified_depth_mask=torch.ones((1,1),dtype=torch.bool))
    loss=realsas_joint_stage_loss_v1(nerf,target,**kwargs)
    changed=replace(nerf,rgb_white_composite=torch.zeros_like(nerf.rgb_white_composite),
        alpha=torch.zeros_like(nerf.alpha),
        semantic_posterior=torch.zeros_like(nerf.semantic_posterior))
    unchanged=realsas_joint_stage_loss_v1(changed,target,**kwargs)
    assert torch.allclose(loss["total"],unchanged["total"])
    loss["total"].backward()
    assert mesh.rgb_white_composite.grad.abs().sum()>0
    assert mesh.alpha.grad.abs().sum()>0
    assert mesh.semantic_posterior.grad.abs().sum()>0


def test_lpips_unknown_pixels_are_not_perceptual_supervision():
    from models.rss_vnext.realsas_joint_slrm_render_v1 import qualified_image_lpips_v1
    def proxy(a,b):
        return torch.nn.functional.avg_pool2d(a-b,2).square().mean()
    a=torch.rand(1,32,3,requires_grad=True)
    z=torch.rand_like(a)
    valid=torch.ones(1,32,dtype=torch.bool)
    valid[:,3:8]=False
    changed=z.clone()
    changed[~valid]=1-changed[~valid]
    loss=qualified_image_lpips_v1(a,z,valid,proxy,(4,4))
    assert torch.equal(loss,qualified_image_lpips_v1(a,changed,valid,proxy,(4,4)))
    loss.backward()
    assert not a.grad[~valid].any()
    assert a.grad[valid].abs().sum()>0


def test_lpips_explicit_views_preserve_known_image_inputs():
    from models.rss_vnext.realsas_joint_slrm_render_v1 import qualified_image_lpips_v1
    a=torch.rand(1,32,3)
    z=torch.rand_like(a)
    valid=torch.ones(1,32,dtype=torch.bool)
    def proxy(x,y):
        assert x.shape==y.shape==(2,3,4,4)
        return (x-y).square().mean()
    loss=qualified_image_lpips_v1(a,z,valid,proxy,(4,4))
    expected=proxy(a.reshape(2,4,4,3).permute(0,3,1,2)*2-1,
                   z.reshape(2,4,4,3).permute(0,3,1,2)*2-1)
    assert torch.equal(loss,expected)
    with pytest.raises(ValueError,match="LPIPS_IMAGE_LAYOUT"):
        qualified_image_lpips_v1(a,z,valid,proxy,(3,3))


def test_lpips_empty_view_never_contributes():
    from models.rss_vnext.realsas_joint_slrm_render_v1 import qualified_image_lpips_v1
    a=torch.rand(1,32,3,requires_grad=True)
    z=torch.rand_like(a)
    valid=torch.ones(1,32,dtype=torch.bool)
    valid[:,:16]=False
    def proxy(x,y):
        assert x.shape==y.shape==(1,3,4,4)
        return (x-y).square().mean()
    loss=qualified_image_lpips_v1(a,z,valid,proxy,(4,4))
    loss.backward()
    assert not a.grad[:,:16].any()
    assert qualified_image_lpips_v1(a,z,torch.zeros_like(valid),proxy,(4,4)).item()==0


def test_reference_semantic_weights_preserve_class_order_and_gradient():
    from models.rss_vnext.realsas_joint_slrm_render_v1 import semantic_weighted_nll_v1, qualified_image_lpips_v1
    p=torch.tensor([[.4,.3,.2,.1],[.1,.2,.6,.1],[.2,.4,.1,.3]],requires_grad=True)
    y=torch.tensor([1,2,3]); w=torch.tensor([1.255,1.758,.913,.650])
    actual=semantic_weighted_nll_v1(p,y,tuple(w.tolist()))
    torch.testing.assert_close(actual,-(w[y]*p[torch.arange(3),y].log()).sum()/w[y].sum())
    actual.backward(); assert p.grad.abs().sum()>0
    with pytest.raises(ValueError,match="EXPLICIT_IMAGE_LAYOUT_REQUIRED"):
        qualified_image_lpips_v1(torch.zeros(1,16,3),torch.zeros(1,16,3),torch.ones(1,16,dtype=torch.bool),lambda a,b:(a-b).square().mean())


def test_full_raster_chunk_recompute_preserves_shared_h_outputs_and_gradients(monkeypatch):
    import copy
    import models.rss_vnext.realsas_joint_slrm_render_v1 as owner
    from torch import nn
    class LiveIRIS(nn.Module):
        def __init__(self):
            super().__init__();self.proj=nn.Linear(3,3)
        def query(self,planes,xyz):
            return {"H":self.proj(xyz)+planes.mean((1,2,3,4))[:,None,None]}
    torch.manual_seed(17)
    iris=LiveIRIS();graphics=nn.Linear(3,5);roles=nn.Linear(3,3)
    other=tuple(copy.deepcopy(x) for x in (iris,graphics,roles))
    pl=torch.randn(1,3,2,2,2,requires_grad=True)
    pl2=pl.detach().clone().requires_grad_()
    xyz=torch.rand(1,13,4,3)*1.6-.8
    delta=torch.full((1,13,4),.2)
    depth=torch.arange(4).float()[None,None].expand(1,13,4)
    keep=torch.tensor([True,False,True])[None,None].expand(1,13,3)
    def run(modules,planes):
        i,g,s=modules
        out=owner.render_realsas_joint_from_shared_scene_v1(
            iris=i,scene_triplanes=planes,sample_xyz=xyz,ray_delta=delta,
            ray_depth=depth,ray_direction=torch.ones(1,13,3),keep_roles=keep,
            shared_graphics_head=g,shared_semantic_role_head=s)
        loss=(out.rgb_white_composite.square().mean()+out.alpha.mean()
              +out.semantic_posterior[...,0].mean()+out.expected_depth.mean())
        loss.backward()
        return out
    expected=run((iris,graphics,roles),pl)
    monkeypatch.setattr(owner,"_MAX_RAY_CHUNK_POINTS",12)
    actual=run(other,pl2)
    for name in ("rgb_premultiplied","rgb_white_composite","alpha","semantic_mass",
                 "semantic_posterior","expected_depth","weights"):
        torch.testing.assert_close(getattr(actual,name),getattr(expected,name),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(pl2.grad,pl.grad,rtol=1e-5,atol=1e-6)
    for a,m in zip((iris,graphics,roles),other):
        for x,y in zip(a.parameters(),m.parameters()):
            torch.testing.assert_close(x.grad,y.grad,rtol=1e-5,atol=1e-6)


def test_peeled_role_support_rejects_contradictory_labels_but_preserves_unknown():
    from dataclasses import replace
    render,*_=_rays(remove_cover=True)
    contradictory=replace(_target(STAGE_2),role_indices=torch.zeros((1,1),dtype=torch.long))
    with pytest.raises(ValueError,match="TEACHER_REMOVED_ROLE_LABEL"):
        realsas_joint_stage_loss_v1(render,contradictory)
    unknown=replace(contradictory,qualified_role_mask=torch.zeros((1,1),dtype=torch.bool))
    assert realsas_joint_stage_loss_v1(render,unknown)["semantic_ce"].item()==0.


@pytest.mark.parametrize("n",[2,8,64,128])
def test_continuous_peeling_is_invariant_under_homogeneous_ray_subdivision(n):
    import torch.nn.functional as F
    raw=torch.tensor(2.,requires_grad=True)
    role=torch.tensor([0.,.6190392],requires_grad=True)
    out=render_realsas_joint_rays_v1(
        density_logit=raw.expand(1,1,n),
        rgb_logit=torch.zeros(1,1,n,3),
        role_logits=role.expand(1,1,n,2),
        ray_delta=torch.full((1,1,n),1./n),
        ray_depth=(torch.arange(n).float()+.5).reshape(1,1,n)/n,
        inside_cube=torch.ones(1,1,n,dtype=torch.bool),
        keep_roles=torch.tensor([[[True,False]]]),
    )
    exact=-torch.expm1(-F.softplus(raw)*role.softmax(0)[0])
    torch.testing.assert_close(out.alpha.squeeze(),exact,rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(out.rgb_white_composite.squeeze(),
                               (1.-.5*exact).expand(3),rtol=1e-6,atol=1e-7)
    torch.testing.assert_close(out.semantic_posterior.squeeze(),role.softmax(0),rtol=1e-6,atol=1e-7)
    actual=torch.autograd.grad(out.alpha.sum(),(raw,role))
    expected=torch.autograd.grad(exact,(raw,role))
    for x,y in zip(actual,expected):
        torch.testing.assert_close(x,y,rtol=1e-6,atol=1e-7)


def test_continuous_peeling_preserves_all_roles_and_masks_outside_cube():
    raw=torch.tensor([[[1.,100.,1.]]],requires_grad=True)
    out=render_realsas_joint_rays_v1(
        density_logit=raw,rgb_logit=torch.zeros(1,1,3,3),
        role_logits=torch.zeros(1,1,3,2),ray_delta=torch.ones(1,1,3),
        ray_depth=torch.arange(3.).reshape(1,1,3),
        inside_cube=torch.tensor([[[True,False,True]]]),
        keep_roles=torch.ones(1,1,2,dtype=torch.bool))
    expected=-torch.expm1(-2*torch.nn.functional.softplus(raw[0,0,0]))
    torch.testing.assert_close(out.alpha.squeeze(),expected)
    assert out.weights[0,0,1].item()==0.
    out.alpha.sum().backward()
    assert raw.grad[0,0,1].item()==0.


def test_native_camera_replay_adaptive_partition_and_shared_renderer():
    from models.rss_vnext import realsas_joint_slrm_render_v1 as owner
    camera=torch.tensor([0.,0.,-2.,1.,0.,0.,0.,1.,0.,0.,0.,1.,2.]).reshape(1,1,13)
    origin,direction,near,far,hit=owner.native_nerf_raster_rays_v1(camera,(8,8))
    assert hit.sum().item()==16
    xyz,delta,depth=owner.native_nerf_uniform_cells_v1(origin,direction,near,far)
    assert torch.equal(owner.qualify_native_nerf_ray_replay_v1(cameras=camera,image_hw=(8,8),
        sample_xyz=xyz,ray_delta=delta,ray_depth=depth,ray_direction=direction),hit)
    with pytest.raises(ValueError,match="RAY_REPLAY_DRIFT"):
        owner.qualify_native_nerf_ray_replay_v1(cameras=camera,image_hw=(8,8),
            sample_xyz=xyz+.01,ray_delta=delta,ray_depth=depth,ray_direction=direction)
    weights=torch.zeros_like(depth); weights[...,10]=1.
    z,ds=owner.native_nerf_adaptive_midpoints_v1(depth,delta,weights)
    assert z.shape[-1]==128
    assert bool((ds>0).all())
    torch.testing.assert_close(ds.sum(-1),far-near)
    torch.testing.assert_close(z[...,0]-.5*ds[...,0],near)
    torch.testing.assert_close(z[...,-1]+.5*ds[...,-1],far)
    torch.testing.assert_close(z[...,1:]-.5*ds[...,1:],z[...,:-1]+.5*ds[...,:-1])
    assert bool(((z[...,1:]-z[...,:-1])>0).all())
    assert bool((ds.amin(-1)<delta[...,0]).all())
    graphics=torch.nn.Linear(3,5); roles=torch.nn.Linear(3,2)
    keep=torch.ones(1,64,2,dtype=torch.bool)
    out=owner.render_realsas_joint_from_shared_scene_v1(iris=_MiniIRIS(),
        scene_triplanes=torch.zeros(1,3,2,2,2),
        sample_xyz=xyz,ray_delta=delta,ray_depth=depth,ray_direction=direction,
        keep_roles=keep,shared_graphics_head=graphics,shared_semantic_role_head=roles,
        adaptive_hit_mask=hit)
    assert out.weights.shape==(1,64,128)
    assert not bool(out.alpha[~hit].any())
    assert bool((out.alpha[hit]>0).all())
    out.rgb_white_composite.sum().backward()
    assert graphics.weight.grad.abs().sum()>0
