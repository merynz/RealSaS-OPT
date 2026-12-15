"""V128 native dual skin representation diagnostic, not production dispatch."""
import torch
from torch import nn


class DualSkinLatentV128(nn.Module):
    """Same architecture for geometry-prior and source-relation encoders.

    The mixing matrix is encoder-only. Decoder takes fixed-dimensional latents,
    never the mixing matrix, source support, or an ordinal joint identifier.
    """
    def __init__(self, vertex_dim, joint_dim, code_dim=16, latent_dim=16, hidden=64):
        super().__init__()
        self.latent_dim=latent_dim
        self.vertex_encoder=nn.Sequential(nn.LayerNorm(vertex_dim),nn.Linear(vertex_dim,hidden),nn.GELU())
        self.vertex_out=nn.Linear(hidden+3,latent_dim)
        self.joint_norm=nn.LayerNorm(joint_dim)
        self.joint_encoder=nn.Sequential(nn.Linear(joint_dim+6+code_dim,hidden),nn.GELU(),nn.Linear(hidden,latent_dim),nn.Tanh())
        self.relation=nn.Sequential(nn.Linear(4*latent_dim,hidden),nn.GELU(),nn.Linear(hidden,2))
        nn.init.zeros_(self.relation[-1].weight)
        nn.init.zeros_(self.relation[-1].bias)

    def encode_joints(self,jh,piv,par,code):
        return self.joint_encoder(torch.cat((self.joint_norm(jh),piv,piv-par,code.flatten(1)),dim=-1))

    def encode_vertices(self,h,xyz,joint_latent,mix):
        # B: source-free geometric prior; C: true normalized source skin.
        # H residual is matched and bounded in both arms.
        context=.25*torch.tanh(self.vertex_out(torch.cat((self.vertex_encoder(h),xyz),dim=-1)))
        return mix.float()@joint_latent+context

    def decode_latents(self,zv,zj):
        a=zv[:,None,:].expand(-1,len(zj),-1)
        b=zj[None,:,:].expand(len(zv),-1,-1)
        out=self.relation(torch.cat((a,b,a-b,a*b),dim=-1))
        return out[...,0],out[...,1]


def geometry_mix_v128(distance):
    """Fixed, source-free matched mixing control, reference-diagonal units."""
    return torch.softmax(-distance.float()/.05,dim=-1)
