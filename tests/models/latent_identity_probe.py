"""Controlled synthetic impossibility/learnability probe, not real actor quality.
Same geometry, normals, joint and distance cues. Identity cue is supplied by
fixture, NOT inferred from image. No mesh correspondence used.
"""
import json
import torch
from torch import nn
from torch.nn import functional as F
from models.rss_vnext.latent_domain_readout_v1 import LatentBanks, LatentDomainReadout
from models.rss_vnext.reference_chain_skin_v1 import ReferenceChainSkin, skin_losses
from models.rss_vnext.reference_skin_geometry_v1 import random_skin_poses


def run(seed, use_identity, steps=100):
    torch.manual_seed(seed)
    joints=torch.tensor([[[0.,0.,0.],[0.,.3,0.],[.3,0.,0.]]]); parents=(-1,0,0)
    corners=torch.tensor([[-.4,0.,.1],[.4,0.,.1],[0.,.5,.1]])
    z_encoder=nn.Linear(4,4)
    s_encoder=nn.Linear(4,4)
    r_encoder=nn.Linear(3,4)
    global_read=LatentDomainReadout(query_dim=3,surface_dim=4,articulation_dim=4,width=8,heads=2)
    dense_read=LatentDomainReadout(query_dim=10,surface_dim=4,articulation_dim=4,width=8,heads=2)
    skin=ReferenceChainSkin(width=8,heads=2,bands=2,structure_first=True,chunk=32)
    opt=torch.optim.AdamW([p for m in (z_encoder,s_encoder,r_encoder,global_read,dense_read,skin) for p in m.parameters()],lr=.008,weight_decay=0.)
    transforms=random_skin_poses(joints,parents,max_angle_degrees=35,generator=torch.Generator().manual_seed(999))
    def evaluate(count, rng):
        w=torch.rand(count,3,generator=rng); w=w/w.sum(-1,keepdim=True); base=w@corners
        v=base.repeat(2,1)[None]; normal=torch.zeros_like(v); normal[...,2]=1
        cue=torch.cat((torch.ones(count),-torch.ones(count)))[None,:,None]
        if not use_identity: cue=cue*0
        local=z_encoder(torch.cat((v,cue),-1))
        bank_xyz=corners.repeat(2,1)[None]
        bank_cue=torch.tensor([1.,1.,1.,-1.,-1.,-1.])[None,:,None] if use_identity else torch.zeros(1,6,1)
        b=LatentBanks(s_encoder(torch.cat((bank_xyz,bank_cue),-1)),r_encoder(joints))
        distance=torch.cdist(v,joints)
        out=skin(dense_read(torch.cat((v,normal,local),-1),b),global_read(corners[None],b),joints,parents,distance)
        target=F.one_hot(torch.tensor([1]*count+[2]*count),3).float()[None]
        terms=skin_losses(out,target,v,transforms,torch.zeros(1,2*count,dtype=torch.long),weights=dict(skin=1.,deformation=1.,chain=1.,semantic=0.))
        return out,terms,target
    rng=torch.Generator().manual_seed(seed+100)
    for _ in range(steps):
        opt.zero_grad(); out,terms,target=evaluate(8,rng); terms['total'].backward(); opt.step()
    with torch.no_grad():
        out,t,target=evaluate(31,torch.Generator().manual_seed(1234)); p=out['weights']
        return dict(seed=seed,steps=steps,identity=use_identity,skin_kl=float(t['skin']),chain_kl=float(t['chain']),deformation_l1=float(t['deformation']),top1=float((p.argmax(-1)==target.argmax(-1)).float().mean()),sheet_weight_delta=float((p[:,:31]-p[:,31:]).abs().max()))


if __name__=='__main__':
    rows=[run(s,i,n) for n in (100,300) for s in (11,12,13) for i in (False,True)]
    print(json.dumps(rows,indent=2))
