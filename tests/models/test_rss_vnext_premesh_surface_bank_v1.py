import torch
from torch import nn
import pytest
from models.rss_vnext.native_surface_flow_v1 import FlowConfig, SurfaceLatentFlow, sobol_slots
from models.rss_vnext.premesh_surface_bank_v1 import generate_premesh_bank
from models.rss_vnext.latent_domain_readout_v1 import LatentDomainReadout
from models.rss_vnext.reference_mechanical_operators_v1 import BodyAlignment
from models.rss_vnext.reference_chain_skin_v1 import ReferenceChainSkin, skin_losses
from models.rss_vnext.reference_skin_geometry_v1 import random_skin_poses


@torch.no_grad()
def legacy_generate(flow,n,*,image,image_xyz,voxel,voxel_xyz,steps,guidance,rig=None,rig_xyz=None,generator=None):
    # Pinned old numerical algorithm, independent of rollout().
    p=next(flow.parameters())
    xyz=sobol_slots(n,p.device,p.dtype)
    x=torch.randn(n,flow.cfg.latent+1,device=p.device,dtype=p.dtype,generator=generator)
    for i in range(steps):
        t=x.new_tensor(1-i/steps)
        v=flow(x,xyz,t,image=image,image_xyz=image_xyz,voxel=voxel,voxel_xyz=voxel_xyz,
               rig=rig,rig_xyz=rig_xyz)
        if guidance!=1.:
            u=flow(x,xyz,t,count=False)
            v=u+guidance*(v-u)
        x=x-v/steps
    active=x[:,-1]>0
    return dict(latent=x[active,:-1],slot_ids=torch.where(active)[0],existence=x[:,-1],slot_xyz=xyz)


def fixture(*,open_gates=False):
    torch.manual_seed(27)
    flow=SurfaceLatentFlow(FlowConfig(24,2,2,32,.25,latent=4,time_dim=8),6,7,rig_dim=5)
    if open_gates:
        # Diagnostic nonzero gates, not a trained model.
        with torch.no_grad():
            for block in flow.blocks:
                block.mod[-1].bias[48:72].fill_(.2)
    image=torch.randn(4,6,requires_grad=True); voxel=torch.randn(6,7,requires_grad=True)
    prior_producer=nn.Linear(6,5)
    prior=prior_producer(torch.randn(3,6))
    kwargs=dict(image=image,image_xyz=torch.rand(4,3)*2-1,voxel=voxel,voxel_xyz=torch.rand(6,3)*2-1,rig=prior,rig_xyz=torch.rand(3,3)*2-1,steps=3,guidance=1.5)
    return flow,prior_producer,kwargs


def bank(flow,kwargs):
    return generate_premesh_bank(flow,count=12,image=kwargs['image'],image_xyz=kwargs['image_xyz'],voxel=kwargs['voxel'],voxel_xyz=kwargs['voxel_xyz'],articulation_prior=kwargs['rig'],prior_xyz=kwargs['rig_xyz'],steps=kwargs['steps'],guidance=kwargs['guidance'],generator=torch.Generator().manual_seed(5))


@pytest.mark.parametrize('guidance',[1.,1.5])
def test_legacy_parity(guidance):
    flow,_,kwargs=fixture(open_gates=True); kwargs['guidance']=guidance
    before=legacy_generate(flow,12,**kwargs,generator=torch.Generator().manual_seed(5))
    after=flow.generate(12,**kwargs,generator=torch.Generator().manual_seed(5))
    diff=bank(flow,kwargs)
    for k in before: torch.testing.assert_close(before[k],after[k],atol=0,rtol=0)
    torch.testing.assert_close(diff.banks.surface[0],after['latent'],atol=0,rtol=0)
    assert not after['latent'].requires_grad and diff.banks.surface.requires_grad
    assert torch.equal(diff.slot_ids,after['slot_ids'])


@pytest.mark.parametrize('open_gates',[False,True])
def test_body_gradient(open_gates):
    flow,prior,kwargs=fixture(open_gates=open_gates); b=bank(flow,kwargs)
    read=LatentDomainReadout(query_dim=6,surface_dim=4,articulation_dim=5,width=8,heads=2)
    body=BodyAlignment(width=8,heads=2,bands=2,layers=2)
    template=torch.tensor([[[0.,0,0],[0.,.3,0],[.2,.4,0]]]); parents=(-1,0,1)
    query=torch.randn(1,5,6)
    pred,_=body(template,read(query,b.banks),parents)
    loss=(pred-template).abs().mean(); loss.backward()
    values=dict(active=len(b.slot_ids),flow_input=float(flow.inp.weight.grad.norm()),flow_output=float(flow.out[-1].weight.grad.norm()),flow_rig=float(flow.rig.weight.grad.norm()),flow_image=float(flow.img.weight.grad.norm()),flow_voxel=float(flow.voxel.weight.grad.norm()),prior=float(prior.weight.grad.norm()))
    print('BODY',open_gates,values)
    assert values['flow_input']>0 and values['flow_output']>0 and values['prior']>0
    for k in ('flow_rig','flow_image','flow_voxel'):
        assert (values[k]>0) if open_gates else (values[k]==0)


def test_native_skin_gradient_from_generated_memory():
    flow,prior,kwargs=fixture(open_gates=True); b=bank(flow,kwargs)
    global_read=LatentDomainReadout(query_dim=6,surface_dim=4,articulation_dim=5,width=8,heads=2)
    dense_read=LatentDomainReadout(query_dim=10,surface_dim=4,articulation_dim=5,width=8,heads=2)
    skin=ReferenceChainSkin(width=8,heads=2,bands=2,structure_first=True,chunk=3)
    # Native query fixture independent of generated slot IDs. Local identity
    # is supplied, not recovered from generated surface or image.
    v=torch.randn(1,7,3)*.2; normal=torch.randn_like(v); native_id=torch.randn(1,7,4,requires_grad=True)
    joints=torch.tensor([[[0.,0,0],[0.,.3,0],[.2,.4,0]]]); parents=(-1,0,1)
    dist=torch.cdist(v,joints)
    out=skin(dense_read(torch.cat((v,normal,native_id),-1),b.banks),global_read(torch.randn(1,5,6),b.banks),joints,parents,dist)
    weights=torch.rand(1,7,3).softmax(-1)
    transforms=random_skin_poses(joints,parents,max_angle_degrees=15,generator=torch.Generator().manual_seed(9))
    terms=skin_losses(out,weights,v,transforms,torch.zeros(1,7,dtype=torch.long),weights=dict(skin=1.,deformation=1.,chain=1.,semantic=1.))
    for name in ('skin','deformation','chain','semantic'):
        grad,=torch.autograd.grad(terms[name],flow.out[-1].weight,retain_graph=True)
        print('INDIVIDUAL',name,float(grad.norm()))
        assert grad.norm()>0 and torch.isfinite(grad).all()
    terms['total'].backward()
    vals=dict(active=len(b.slot_ids),skin_kl=float(terms['skin'].detach()),deformation=float(terms['deformation'].detach()),flow_output=float(flow.out[-1].weight.grad.norm()),flow_rig=float(flow.rig.weight.grad.norm()),flow_image=float(flow.img.weight.grad.norm()),flow_voxel=float(flow.voxel.weight.grad.norm()),native_local=float(native_id.grad.norm()))
    print('SKIN',vals)
    assert len(b.slot_ids)!=len(v[0]) and vals['flow_output']>0 and vals['flow_rig']>0 and vals['native_local']>0
    assert torch.isfinite(out['weights']).all()
