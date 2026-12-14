"""Native MIRA support-address candidate (V108).

Source-free indexed geometry + current H/AXIS/FSQ features. No source
weight, reviewed PART labels, bone name or hard candidate mask enters
forward. This is an experimental component of the single MIRA owner;
not a configured production policy until actual qualification.
"""
from __future__ import annotations
import math
import torch
from torch import nn, Tensor
import torch.nn.functional as F


@torch.no_grad()
def native_pair_geometry_v1(xyz:Tensor,pivots:Tensor,parents:tuple[int,...],geodesic:Tensor)->Tensor:
    """Eight dimensionless per-vertex/per-joint cues in native addresses.

    Uses the same reference chart as the decoder. The incoming segment is
    only a distance cue, not a claim about actual joint support.
    """
    if (xyz.ndim!=2 or xyz.shape[-1]!=3 or pivots.ndim!=2 or pivots.shape[-1]!=3
            or len(parents)!=len(pivots) or geodesic.shape!=(len(xyz),len(pivots))
            or not len(xyz) or not len(pivots) or any(p< -1 or p>=i for i,p in enumerate(parents))
            or any(t.device!=xyz.device or not torch.is_floating_point(t) or not bool(torch.isfinite(t).all())
                   for t in (xyz,pivots,geodesic)) or bool((geodesic<0).any())):
        raise ValueError("V108_PAIR_GEOMETRY_DOMAIN")
    x=xyz.float();j=pivots.float();g=geodesic.float()
    diag=(x.amax(0)-x.amin(0)).norm()
    if not bool(diag>1e-8):raise ValueError("V108_PAIR_GEOMETRY_SCALE")
    starts=j[torch.tensor([i if p<0 else p for i,p in enumerate(parents)],device=j.device)]
    vec=j-starts;den=vec.square().sum(-1)
    scale=.005*diag
    chunks=[]
    for begin in range(0,len(x),512):
        v=x[begin:begin+512]
        delta=v[:,None,:]-j
        pd=delta.norm(dim=-1)
        rel=v[:,None,:]-starts
        t=((rel*vec).sum(-1)/den.clamp_min(1e-15)).clamp(0,1)
        t=torch.where(den>1e-15,t,torch.zeros_like(t))
        sd=(rel-t[...,None]*vec).norm(dim=-1)
        gd=g[begin:begin+len(v)]
        ratio=torch.log1p(pd/scale)-torch.log1p(pd.amin(-1,keepdim=True)/scale)
        chunks.append(torch.cat((delta/diag,torch.stack((torch.log1p(pd/scale),torch.log1p(sd/scale),
                     torch.log1p(gd/scale),t,ratio),dim=-1)),dim=-1))
    return torch.cat(chunks,dim=0)


class NativeJointSupportFieldV1(nn.Module):
    """Separate support evidence and relative weight score, one output simplex."""
    def __init__(self,vertex_dim:int,joint_dim:int,code_width:int,*,width:int=32):
        super().__init__()
        self.geometry=nn.Sequential(nn.Linear(8,width),nn.GELU(),nn.Linear(width,1))
        self.query=nn.Sequential(nn.LayerNorm(vertex_dim),nn.Linear(vertex_dim,width,bias=False))
        self.key=nn.Sequential(nn.LayerNorm(joint_dim+code_width),nn.Linear(joint_dim+code_width,width,bias=False))
        self.pivot_gain=nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.geometry[-1].weight);nn.init.zeros_(self.geometry[-1].bias)
        nn.init.zeros_(self.query[-1].weight)

    def forward(self,geometry,vertex_h,joint_h,codes,*,pivot_only=False):
        if (geometry.ndim!=3 or geometry.shape[-1]!=8 or vertex_h.ndim!=2 or joint_h.ndim!=2
                or codes.ndim!=3 or geometry.shape[:2]!=(len(vertex_h),len(joint_h))
                or len(codes)!=len(joint_h)):
            raise ValueError("V108_SUPPORT_ADDRESS")
        prior=-self.pivot_gain*geometry[...,3]
        if pivot_only:return prior
        q=self.query(vertex_h)
        k=self.key(torch.cat((joint_h,codes.flatten(1)),dim=-1))
        return prior+self.geometry(geometry).squeeze(-1)+(q@k.T)/math.sqrt(q.shape[-1])


def support_field_loss_v1(logits,target,area):
    """Balanced positive/negative support classification, supervision only.

    Every positive influence is an exact known address in the retained full
    native skin tensor. A zero is a known zero there, not an unknown PART.
    No target label participates in forward gating.
    """
    if logits.ndim!=2 or logits.shape!=target.shape or area.shape!=(len(logits),):
        raise ValueError("V108_SUPPORT_LOSS_SHAPE")
    pos=target.detach()>0
    neg=~pos
    pc=pos.sum(-1);nc=neg.sum(-1)
    pp=(F.softplus(-logits.float())*pos).sum(-1)/pc.clamp_min(1)
    nn=(F.softplus(logits.float())*neg).sum(-1)/nc.clamp_min(1)
    both=(pc>0).float()+(nc>0).float()
    return (area.detach().float()*(pp+nn)/both.clamp_min(1)).sum()


def combine_skin_support_v1(weight_logits,support_logits,*,pivot_only=False):
    """No hard pruning: a learned support prior modulates the same simplex."""
    if weight_logits.shape!=support_logits.shape or weight_logits.ndim!=2:
        raise ValueError("V108_SUPPORT_COMBINE_SHAPE")
    prior=support_logits if pivot_only else F.logsigmoid(support_logits)
    # subtract a row-wise constant: exact baseline parity at zero init
    prior=prior-prior.mean(-1,keepdim=True)
    return (weight_logits+prior).softmax(-1)
