"""Selected V155/V156 AXIS readout architecture; no fitted weights or source lookup."""
import torch
from torch import nn
import torch.nn.functional as F

def _finite(x):
    return bool(torch.isfinite(x).all())

class LatentParentRelationV155(nn.Module):
    """A learned directed pair score on native latent addresses, not joint ordinals."""
    def __init__(self,zwidth):
        super().__init__()
        self.zwidth=zwidth
        self.node=nn.Sequential(nn.Linear(2*(zwidth-3)+3,128),nn.LayerNorm(128),nn.GELU(),nn.Linear(128,48),nn.GELU())
        self.pair=nn.Sequential(nn.Linear(2*48+5,96),nn.GELU(),nn.Linear(96,48),nn.GELU(),nn.Linear(48,1))
        self.root=nn.Sequential(nn.Linear(48,32),nn.GELU(),nn.Linear(32,1))
    def forward(self,z):
        if not (z.ndim==2 and z.shape[1]==self.zwidth and len(z)>0 and _finite(z)):
            raise ValueError("AXIS_NATIVE_LATENT_ADDRESS_DOMAIN")
        p=z[:,:3].float();code=z[:,3:].float()
        p=p-p.mean(0,keepdim=True);p=p/p.abs().amax().clamp_min(1e-5)
        centered=code-code.mean(0,keepdim=True)
        centered=centered/centered.square().mean(0,keepdim=True).sqrt().clamp_min(1e-4)
        raw=F.layer_norm(code,(code.shape[1],))
        h=self.node(torch.cat((raw,centered.clamp(-10,10),p),-1))
        n=len(z); parts=[]
        for i in range(0,n,32):
            q=h[i:i+32];d=p[i:i+32,None]-p[None,:]
            dist=torch.linalg.vector_norm(d,dim=-1,keepdim=True)
            f=torch.cat((q[:,None].expand(-1,n,-1),h[None,:].expand(len(q),-1,-1),
                         d,dist,torch.log1p(10*dist)),-1)
            parts.append(self.pair(f).squeeze(-1).float())
        pair=torch.cat(parts,0)
        pair=pair.masked_fill(torch.eye(n,device=z.device,dtype=torch.bool),-torch.inf)
        return torch.cat((pair,self.root(h).float()),-1)

class LatentMechanicsResidualV156(nn.Module):
    """One shared raw Z readout, zero residual on the original owners at init."""
    def __init__(self,zwidth):
        super().__init__();self.zwidth=zwidth
        self.node=nn.Sequential(nn.Linear(2*(zwidth-3)+6,192),nn.LayerNorm(192),nn.GELU(),nn.Linear(192,128),nn.GELU())
        self.bind=nn.Linear(128,15);self.pose=nn.Linear(128,12);self.origin=nn.Linear(128,3)
        for h in (self.bind,self.pose,self.origin):nn.init.zeros_(h.weight);nn.init.zeros_(h.bias)
    def forward(self,z):
        if not (z.ndim==2 and z.shape[1]==self.zwidth and len(z)>0 and _finite(z)):
            raise ValueError("AXIS_NATIVE_LATENT_ADDRESS_DOMAIN")
        p=z[:,:3].float();code=z[:,3:].float()
        pc=p-p.mean(0,keepdim=True);pc=pc/pc.abs().amax().clamp_min(1e-5)
        centered=code-code.mean(0,keepdim=True)
        centered=centered/centered.square().mean(0,keepdim=True).sqrt().clamp_min(1e-4)
        raw=F.layer_norm(code,(code.shape[1],))
        h=self.node(torch.cat((raw,centered.clamp(-10,10),p,pc),-1))
        return self.bind(h).float(),self.pose(h).float(),self.origin(h.mean(0)).float()


def activate_native_latent_readout_v181(model):
    """Install selected modules before optimizer construction, on AXIS."""
    axis=model.axis
    domain=model.tessa.material_domain
    if (not axis.config.factorized_native_graph or
            getattr(axis,"v155_latent_parent",None) is not None or
            getattr(axis,"v156_latent_mechanics",None) is not None):
        raise ValueError("AXIS_NATIVE_LATENT_READOUT_SELECTION")
    ref=axis.kind_embedding.weight
    axis.v155_latent_parent=LatentParentRelationV155(domain.latent).to(device=ref.device,dtype=torch.float32)
    axis.v156_latent_mechanics=LatentMechanicsResidualV156(domain.latent).to(device=ref.device,dtype=torch.float32)
    axis.v155_latent_parent.train(axis.training)
    axis.v156_latent_mechanics.train(axis.training)


def apply_native_mechanics_residual_v181(head,z,bind,pose):
    """ONE owner forward shared by live fit, cached fit and free replay."""
    from ...material_bind_relation_v1 import NativeMaterialBindRelationV1
    db,dp,do=head(z)
    return NativeMaterialBindRelationV1(bind.xyz,bind.parameters+db),dict(
        translation=pose["translation"]+dp[:,:3],
        rotation6d=pose["rotation6d"]+dp[:,3:9],
        logscale=pose["logscale"]+dp[:,9:12],
        output_origin_offset=pose["output_origin_offset"]+do)

