from __future__ import annotations
"""Explicit mesh latent generation; geometry conditioning is replaceable.

Reference: arXiv:2607.28675 §2.2--2.3. Stage-I scaffold model is retained as
a reference option; BUSTED supplies the IRIS-derived scaffold and carrier
instead of synthesizing a second independent image-to-shape authority.
Unpublished dimensions/schedule details are explicit caller configuration.
"""
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .native_surface_autoencoder_v1 import SetAttention, fourier_xyz


def grid_xyz(res,device,dtype):
    a=(torch.arange(res,device=device,dtype=dtype)+.5)*(2/res)-1
    return torch.stack(torch.meshgrid(a,a,a,indexing="ij"),-1).reshape(-1,3)


def voxel_shuffle3d(x,r=2):
    b,c,d,h,w=x.shape
    if c%(r**3):raise ValueError("VOXEL_SHUFFLE_CHANNELS")
    return x.reshape(b,c//(r**3),r,r,r,d,h,w).permute(0,1,5,2,6,3,7,4).reshape(b,c//r**3,d*r,h*r,w*r)


class VoxelResBlock(nn.Module):
    def __init__(self,c):
        super().__init__()
        self.n1=nn.GroupNorm(1,c)
        self.n2=nn.GroupNorm(1,c)
        self.c1=nn.Conv3d(c,c,3,padding=1)
        self.c2=nn.Conv3d(c,c,3,padding=1)
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self,x):
        return x+self.c2(F.silu(self.n2(self.c1(F.silu(self.n1(x))))))


class OccupancyVoxelVAE(nn.Module):
    """64^3 -> spatial Gaussian 8 x 16^3 -> 64^3.
    Channel widths are explicit first-party choices, not published parity.
    """
    def __init__(self,widths,*,resolution=64,latent=8):
        super().__init__()
        if len(widths)!=3 or resolution%4 or min(widths)<=0:
            raise ValueError("VOXEL_VAE_CONFIG")
        self.resolution=resolution
        self.latent=latent
        self.input=nn.Conv3d(1,widths[0],3,padding=1)
        self.enc=nn.ModuleList(nn.Sequential(VoxelResBlock(c),VoxelResBlock(c)) for c in widths)
        self.down=nn.ModuleList(nn.Conv3d(a,b,3,stride=2,padding=1) for a,b in zip(widths,widths[1:]))
        self.posterior=nn.Conv3d(widths[-1],2*latent,3,padding=1)
        self.decode_in=nn.Conv3d(latent,widths[-1],3,padding=1)
        rev=tuple(reversed(widths))
        self.dec=nn.ModuleList(nn.Sequential(VoxelResBlock(c),VoxelResBlock(c)) for c in rev)
        self.up=nn.ModuleList(nn.Conv3d(a,8*b,3,padding=1) for a,b in zip(rev,rev[1:]))
        self.output=nn.Conv3d(widths[0],1,3,padding=1)

    def encode(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(1,)+(self.resolution,)*3:
            raise ValueError("VOXEL_OCCUPANCY_SHAPE")
        x=self.input(x)
        for i,block in enumerate(self.enc):
            x=block(x)
            if i<len(self.down):x=self.down[i](x)
        mean,logvar=self.posterior(x).chunk(2,1)
        return mean,logvar.clamp(-20,10)

    def decode(self,z):
        x=self.decode_in(z)
        for i,block in enumerate(self.dec):
            x=block(x)
            if i<len(self.up):x=voxel_shuffle3d(self.up[i](x))
        return self.output(x)

    def loss(self,x,*,generator=None):
        m,l=self.encode(x)
        eps=torch.randn(m.shape,device=m.device,dtype=m.dtype,generator=generator)
        rec=self.decode(m+(.5*l).exp()*eps)
        bce=F.binary_cross_entropy_with_logits(rec,x)
        kl=.5*(m.square()+l.exp()-1-l).mean()
        return dict(loss=bce+1.e-4*kl,bce=bce,kl=kl,logits=rec)


def scalar_embed(x,dim):
    n=dim//2
    f=torch.exp(-math.log(10000.)*torch.arange(n,device=x.device,dtype=torch.float32)/max(n-1,1))
    a=x.float().reshape(1,1)*f.reshape(1,-1)
    out=torch.cat((a.sin(),a.cos()),-1)
    return F.pad(out,(0,dim-out.shape[-1])).to(x.dtype)


class AdaptiveBlock(nn.Module):
    def __init__(self,d,heads,ratio,*,cross=False):
        super().__init__()
        self.n1=nn.LayerNorm(d,elementwise_affine=False)
        self.n2=nn.LayerNorm(d,elementwise_affine=False)
        self.self_attention=SetAttention(d,heads)
        self.cross=SetAttention(d,heads) if cross else None
        self.cross_norm=nn.LayerNorm(d) if cross else None
        self.mod=nn.Sequential(nn.SiLU(),nn.Linear(d,6*d))
        self.ff_in=nn.Linear(d,2*d*ratio)
        self.ff_out=nn.Linear(d*ratio,d)
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)

    def forward(self,h,pos,condition,context=None):
        a,b,g,c,d,k=self.mod(condition).chunk(6,-1)
        q=self.n1(h)*(1+b)+a
        h=h+g*self.self_attention(q,q,pos,pos)
        if self.cross is not None:
            if context is not None and len(context):
                h=h+self.cross(self.cross_norm(h),context)
        u,v=self.ff_in(self.n2(h)*(1+d)+c).chunk(2,-1)
        return h+k*self.ff_out(F.silu(u)*v)


@dataclass(frozen=True)
class FlowConfig:
    width: int
    heads: int
    layers: int
    max_slots: int
    padding_ratio: float
    # Exact paper values for CFG; pad ratio and Stage-II widths unpublished.
    mlp_ratio: int=4
    latent: int=32
    time_dim: int=256

    def __post_init__(self):
        if (min(self.width,self.heads,self.layers,self.max_slots,self.mlp_ratio,self.latent,self.time_dim)<1
            or self.width%self.heads or not 0<=self.padding_ratio<1):
            raise ValueError("FLOW_CONFIG")


def sobol_slots(n,device,dtype):
    if n<1:raise ValueError("SOBOL_SLOT_COUNT")
    return (torch.quasirandom.SobolEngine(3,scramble=False).draw(n)*2-1).to(device=device,dtype=dtype)


@dataclass(frozen=True)
class SlotTargets:
    clean: Tensor
    slot_xyz: Tensor
    vertex_to_slot: Tensor


def exact_slot_targets(z,xyz,n,*,max_cost_elements):
    """Minimum squared distance assignment. Offline preprocessing only.
    No nearest-neighbor GT/student surface transfer. Assignment is made to
    fixed Sobol addresses before the student is evaluated. Explicit resource
    bound: large production OT backend must replace this CPU implementation.
    """
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if xyz.shape!=(len(z),3) or n<len(z) or n*len(z)>max_cost_elements:
        raise ValueError("OT_ADDRESS_OR_WORKSPACE_EXCEEDED")
    if not len(z) or not bool(torch.isfinite(xyz).all()):
        raise ValueError("OT_SOURCE_DOMAIN")
    slot=sobol_slots(n,z.device,z.dtype)
    with torch.no_grad():
        a=xyz.detach().double().cpu().numpy()
        b=slot.detach().double().cpu().numpy()
        cost=(a*a).sum(1)[:,None]+(b*b).sum(1)[None]-2*a@b.T
        rows,cols=linear_sum_assignment(cost)
        if not np.array_equal(rows,np.arange(len(z))):raise RuntimeError("OT_NOT_INJECTIVE")
        ix=torch.tensor(cols,device=z.device,dtype=torch.long)
    clean=torch.cat((z.new_zeros(n,z.shape[-1]),z.new_full((n,1),-1.)),1)
    clean=clean.index_copy(0,ix,torch.cat((z,z.new_ones(len(z),1)),1))
    return SlotTargets(clean,slot,ix)


class ScaffoldFlow(nn.Module):
    """Reference Stage I. Default paper dimensions 1536, 28, 12."""
    def __init__(self,image_dim,*,width=1536,layers=28,heads=12,latent=8,time_dim=256):
        super().__init__()
        self.latent=latent
        self.time_dim=time_dim
        self.inp=nn.Linear(latent,width)
        self.img=nn.Linear(image_dim,width)
        self.time=nn.Sequential(nn.Linear(time_dim,width),nn.SiLU(),nn.Linear(width,width))
        self.blocks=nn.ModuleList(AdaptiveBlock(width,heads,4,cross=True) for _ in range(layers))
        self.out=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,latent))

    def forward(self,x,xyz,t,image):
        h=self.inp(x)
        e=self.time(scalar_embed(t,self.time_dim))
        ctx=self.img(image) if image is not None else None
        for b in self.blocks:h=b(h,xyz,e,ctx)
        return self.out(h)

    def loss(self,clean,xyz,image,*,generator=None,drop_image=.2):
        if not 0<=drop_image<=1:raise ValueError("SCAFFOLD_CFG")
        noise=torch.randn(clean.shape,device=clean.device,dtype=clean.dtype,generator=generator)
        t=torch.randn((),device=clean.device,dtype=clean.dtype,generator=generator).sigmoid()
        image=image if bool(torch.rand((),device=clean.device,generator=generator)>=drop_image) else None
        return F.mse_loss(self((1-t)*clean+t*noise,xyz,t,image),noise-clean)

    @torch.no_grad()
    def generate(self,xyz,image,*,steps,guidance,generator=None):
        if steps<1:raise ValueError("SCAFFOLD_STEPS")
        x=torch.randn((len(xyz),self.latent),device=xyz.device,dtype=xyz.dtype,generator=generator)
        for i in range(steps):
            t=x.new_tensor(1-i/steps)
            v=self(x,xyz,t,image)
            if guidance!=1:
                u=self(x,xyz,t,None)
                v=u+guidance*(v-u)
            x=x-v/steps
        return x


class SurfaceLatentFlow(nn.Module):
    """Single-stream Stage II: existence, count, 3D RoPE, image/scaffold CFG."""
    def __init__(self,cfg,image_dim,voxel_dim,*,rig_dim=None):
        super().__init__()
        self.cfg=cfg
        d=cfg.width
        self.inp=nn.Linear(cfg.latent+1,d)
        self.img=nn.Linear(image_dim,d)
        self.voxel=nn.Linear(voxel_dim,d)
        # First-party rig conditioning: same predicted pre-mesh AXIS context
        # at training and inference. Never feed teacher-forced JOINT tokens
        # or native skin weights into the generative flow.
        self.rig=nn.Linear(rig_dim,d) if rig_dim is not None else None
        self.time=nn.Sequential(nn.Linear(cfg.time_dim,d),nn.SiLU(),nn.Linear(d,d))
        self.count=nn.Sequential(nn.Linear(cfg.time_dim,d),nn.SiLU(),nn.Linear(d,d))
        self.blocks=nn.ModuleList(AdaptiveBlock(d,cfg.heads,cfg.mlp_ratio) for _ in range(cfg.layers))
        self.out=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,cfg.latent+1))

    def forward(self,x,xyz,t,*,image=None,image_xyz=None,voxel=None,voxel_xyz=None,rig=None,rig_xyz=None,count=True):
        n=len(x)
        if (x.shape!=(n,self.cfg.latent+1) or xyz.shape!=(n,3)
            or not 1<=n<=self.cfg.max_slots):
            raise ValueError("LATENT_FLOW_SLOT_DOMAIN")
        h=[self.inp(x)]
        pos=[xyz]
        if image is not None:
            if image_xyz is None or image_xyz.shape!=(len(image),3):raise ValueError("IMAGE_PE")
            h.append(self.img(image));pos.append(image_xyz)
        if voxel is not None:
            if voxel_xyz is None or voxel_xyz.shape!=(len(voxel),3):raise ValueError("VOXEL_PE")
            h.append(self.voxel(voxel));pos.append(voxel_xyz)
        if rig is not None:
            if (self.rig is None or rig.ndim!=2 or not len(rig)
                or rig.shape[-1]!=self.rig.in_features or rig_xyz is None
                or rig_xyz.shape!=(len(rig),3)
                or rig.device!=x.device or rig_xyz.device!=x.device
                or not bool(torch.isfinite(rig).all()) or not bool(torch.isfinite(rig_xyz).all())):
                raise ValueError("FLOW_RIG_CONTEXT_DOMAIN")
            h.append(self.rig(rig));pos.append(rig_xyz)
        elif rig_xyz is not None:
            raise ValueError("FLOW_RIG_POSITION_WITHOUT_TOKENS")
        h=torch.cat(h,0);pos=torch.cat(pos,0)
        c=self.time(scalar_embed(t,self.cfg.time_dim))
        if count:c=c+self.count(scalar_embed(x.new_tensor(n/self.cfg.max_slots),self.cfg.time_dim))
        for b in self.blocks:h=b(h,pos,c)
        return self.out(h[:n])

    def loss(self,targets,*,image,image_xyz,voxel,voxel_xyz,rig=None,rig_xyz=None,generator=None):
        if self.rig is not None and (rig is None or rig_xyz is None):
            raise ValueError("FLOW_PREDICTED_RIG_CONTEXT_REQUIRED")
        clean=targets.clean
        noise=torch.randn(clean.shape,device=clean.device,dtype=clean.dtype,generator=generator)
        # t=0 clean, t=1 noise. One logit-normal timestep per asset.
        t=torch.randn((),device=clean.device,dtype=clean.dtype,generator=generator).sigmoid()
        x=(1-t)*clean+t*noise
        mask=torch.rand(4,device=clean.device,generator=generator)
        all_drop=bool(mask[3]<.05)
        im=image if not all_drop and bool(mask[0]>=.2) else None
        vox=voxel if not all_drop and bool(mask[1]>=.3) else None
        # Keep the pre-mesh rig context for conditional examples; the
        # jointly unconditional branch drops all conditions including rig.
        # No additional unreported independent dropout probability.
        out=self(x,targets.slot_xyz,t,image=im,image_xyz=image_xyz,voxel=vox,
                 voxel_xyz=voxel_xyz,rig=None if all_drop else rig,
                 rig_xyz=None if all_drop else rig_xyz,count=not all_drop and bool(mask[2]>=.2))
        return F.mse_loss(out,noise-clean)

    @torch.no_grad()
    def generate(self,n,*,image,image_xyz,voxel,voxel_xyz,steps,guidance,rig=None,rig_xyz=None,generator=None):
        if not 1<=n<=self.cfg.max_slots or steps<1:
            raise ValueError("GENERATION_POLICY")
        if self.rig is not None and (rig is None or rig_xyz is None):
            raise ValueError("FLOW_PREDICTED_RIG_CONTEXT_REQUIRED")
        p=next(self.parameters())
        xyz=sobol_slots(n,p.device,p.dtype)
        x=torch.randn(n,self.cfg.latent+1,device=p.device,dtype=p.dtype,generator=generator)
        # Explicit first-party Euler solver: no unpublished solver claim.
        for i in range(steps):
            t=x.new_tensor(1-i/steps)
            v=self(x,xyz,t,image=image,image_xyz=image_xyz,voxel=voxel,voxel_xyz=voxel_xyz,
                   rig=rig,rig_xyz=rig_xyz)
            if guidance!=1.:
                u=self(x,xyz,t,count=False)
                v=u+guidance*(v-u)
            x=x-v/steps
        active=x[:,-1]>0
        return dict(latent=x[active,:-1],slot_ids=torch.where(active)[0],
                    existence=x[:,-1],slot_xyz=xyz)
