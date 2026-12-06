import torch
import pytest
from models.rss_vnext.native_render_membership_v8 import retained_render_mass_v8
from models.rss_vnext.realsas_joint_slrm_render_v1 import render_realsas_joint_rays_v1

def test_nested_extinction_independent_of_physical_role():
    logits=torch.tensor([[[[3.,1.,-2.],[0.,1.,2.]]]],requires_grad=True)
    masses=[retained_render_mass_v8(logits,l) for l in range(3)]
    assert torch.equal(masses[0],torch.ones_like(masses[0])) and not masses[0].requires_grad
    assert bool((masses[0]>=masses[1]).all() and (masses[1]>=masses[2]).all())
    density=torch.zeros(1,1,2);rgb=torch.zeros(1,1,2,3)
    role=torch.tensor([[[[9.,0.,0.,0.],[0.,0.,0.,9.]]]],requires_grad=True)
    keep=torch.ones(1,1,4,dtype=torch.bool)
    kw=dict(density_logit=density,rgb_logit=rgb,role_logits=role,ray_delta=torch.ones_like(density),
        ray_depth=torch.tensor([[[.5,1.5]]]),inside_cube=torch.ones_like(density,dtype=torch.bool),keep_roles=keep)
    outs=[render_realsas_joint_rays_v1(**kw,retention_mass=m) for m in masses]
    assert outs[0].alpha.item()>outs[1].alpha.item()>outs[2].alpha.item()
    changed=render_realsas_joint_rays_v1(**dict(kw,role_logits=role.flip(-1)),retention_mass=masses[1])
    torch.testing.assert_close(changed.alpha,outs[1].alpha)
    assert not torch.equal(changed.semantic_posterior,outs[1].semantic_posterior)
    grad=torch.autograd.grad(outs[1].alpha.sum(),(logits,role),allow_unused=True)
    assert grad[0].norm()>0 and (grad[1] is None or grad[1].norm()==0)
    with pytest.raises(ValueError,match="MASS_DOMAIN"):
        render_realsas_joint_rays_v1(**dict(kw,keep_roles=torch.tensor([[[True,False,True,True]]])),retention_mass=masses[1])


def test_interval_likelihood_and_spatial_collision_withholding():
    from models.rss_vnext.native_render_membership_v8 import MembershipPointTargetsV8,interval_membership_nll_v8
    z=torch.zeros(3,3,requires_grad=True)
    b=torch.tensor([[0,0],[1,2],[0,2]])
    loss=interval_membership_nll_v8(z,b)
    torch.testing.assert_close(loss,torch.tensor([torch.log(torch.tensor(3.)),torch.log(torch.tensor(1.5)),0.]))
    loss.sum().backward()
    assert torch.equal(z.grad[2],torch.zeros(3))
    x=torch.tensor([[0.,0.,0.],[0.,0.,0.],[.1,0.,0.],[.2,0.,0.]])
    t=MembershipPointTargetsV8(x,torch.tensor([[0,0],[2,2],[1,2],[0,2]]),
        torch.tensor([1.,1.,2.,1.],dtype=torch.double),torch.arange(4),"a"*64,"b"*64,"c"*64,"d"*64)
    valid,conflict=t.support()
    assert valid.tolist()==[False,False,True,False]
    assert conflict.tolist()==[True,True,False,False]
    assert t.receipt_fields()["reviewed_area_fraction"]==.4
    assert t.receipt_fields()["conflicting_area_fraction"]==.4


def test_point_loss_queries_actual_shared_h_and_is_loss_side():
    from models.rss_vnext.native_render_membership_v8 import MembershipPointTargetsV8,shared_h_membership_point_loss_v8
    from tests.models.test_rss_vnext_realsas_slrm_training_driver_v1 import _native_c_batch
    from dataclasses import replace
    from models.rss_vnext import RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import SLR_ROLES_V8,SURFACE_ROLE_SCHEMA_V8
    from models.rss_vnext.realsas_scene_conditioning_v1 import encode_realsas_conditioning_into_shared_H_v1
    old,batch,_=_native_c_batch()
    cfg=replace(old.cfg,material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        tessa_surface_requirement="OPTIONAL_RESEARCH",material_record_cell_spacing=.5,
        material_record_max_vertices=4,material_record_code_width=24,
        semantic_role_names=SLR_ROLES_V8,semantic_role_schema_id=SURFACE_ROLE_SCHEMA_V8)
    net=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    _,xy,early=net._observed_pixel_tokens_without_camera(batch.original_source_rgba)
    state=encode_realsas_conditioning_into_shared_H_v1(net,conditioning_rgba=batch.conditioning_rgba,
        conditioning_cameras=batch.conditioning_cameras,source_binding_sha256=batch.source_binding_sha256,
        original_observed_view_count=1,conditioning_authority=batch.conditioning_authority,
        generating_checkpoint_sha256=batch.generating_checkpoint_sha256,conditioning_normals=batch.conditioning_normals,
        original_source_tokens=early.conditioned_image_tokens,original_source_xy=xy)
    target=MembershipPointTargetsV8(torch.tensor([[.1,.2,.3],[.3,.2,.1]]),torch.tensor([[0,0],[1,2]]),
        torch.ones(2,dtype=torch.double),torch.arange(2),"a"*64,"b"*64,"c"*64,"d"*64)
    loss=shared_h_membership_point_loss_v8(net,state.scene_triplanes,target)
    grads=torch.autograd.grad(loss,(net.render_membership_head[-1].weight,net.iris.view_bank.image_projection.weight))
    assert all(bool(torch.isfinite(g).all()) and g.norm()>0 for g in grads)
