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
