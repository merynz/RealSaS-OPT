"""Sparse learned local refinement for CORE_TAIL coordinate events.

A refinement head conditions on the selected coarse cell and axis. Only
wide coordinates are evaluated. A narrow cell has the unique neutral fine
token. The coarse/fine codec is unchanged; no implicit clipping or
checkpoint migration. This module is not itself a new AXIS sequence ABI.
"""
from __future__ import annotations
from dataclasses import dataclass
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .rig_coordinate_lattice_v1 import RigCoordinateLatticeV1

FINE_CENTER=512
FINE_BINS=1025

@dataclass(frozen=True)
class ActiveCoordinateRefinementV1:
    coarse: Tensor
    positions: Tensor
    logits: Tensor

class AXISCoordinateRefinementHeadV1(nn.Module):
    def __init__(self, hidden_dim:int):
        super().__init__()
        if type(hidden_dim) is not int or hidden_dim<1:
            raise ValueError("AXIS_FINE_HIDDEN_DIM")
        self.hidden_dim=hidden_dim
        self.register_buffer("grid",RigCoordinateLatticeV1().torch_grid(
            device="cpu",dtype=torch.float64),persistent=False)
        self.cell_embedding=nn.Embedding(1024,hidden_dim)
        self.axis_embedding=nn.Embedding(3,hidden_dim)
        self.predictor=nn.Sequential(nn.LayerNorm(hidden_dim),nn.Linear(hidden_dim,hidden_dim),
                                     nn.GELU(),nn.Linear(hidden_dim,FINE_BINS))

    def _widths(self,coarse:Tensor):
        if (coarse.dtype!=torch.long or coarse.ndim<1 or coarse.shape[-1]!=3
            or bool(((coarse<0)|(coarse>=1024)).any())):
            raise ValueError("AXIS_FINE_COARSE_ADDRESS")
        # A float64 lattice is authoritative even if the network was cast
        # to BF16/FP16; reconstruct from the immutable specification.
        g=RigCoordinateLatticeV1().torch_grid(device=coarse.device,dtype=torch.float64)
        c=g[coarse]
        lo=(c-g[(coarse-1).clamp(min=0)])*.5
        hi=(g[(coarse+1).clamp(max=1023)]-c)*.5
        active=torch.maximum(lo,hi)>1./255.+1e-12
        return c,lo,hi,active

    @torch.no_grad()
    def encode(self,xyz:Tensor):
        if (xyz.ndim<1 or xyz.shape[-1]!=3 or not xyz.is_floating_point()
            or not bool(torch.isfinite(xyz).all()) or bool((xyz.abs()>256).any())):
            raise ValueError("AXIS_FINE_COORDINATE_DOMAIN")
        x=xyz.double().contiguous()
        g=RigCoordinateLatticeV1().torch_grid(device=x.device,dtype=torch.float64)
        r=torch.searchsorted(g,x).clamp(max=1023);l=(r-1).clamp(min=0)
        coarse=torch.where(x-g[l]<=g[r]-x,l,r)
        c,lo,hi,active=self._widths(coarse)
        d=x-c;w=torch.where(d<0,lo,hi)
        z=d/torch.where(w>0,w,torch.ones_like(w))
        if bool((z.abs()>1+1e-10).any()):
            raise ValueError("AXIS_FINE_CELL_DRIFT")
        fine=torch.where(active,(z*FINE_CENTER).round(),torch.zeros_like(z)).long()+FINE_CENTER
        return coarse,fine

    def decode(self,coarse:Tensor,fine:Tensor):
        c,lo,hi,active=self._widths(coarse)
        if (fine.shape!=coarse.shape or fine.device!=coarse.device or fine.dtype!=torch.long
            or bool(((fine<0)|(fine>=FINE_BINS)).any())
            or bool((fine[~active]!=FINE_CENTER).any())):
            raise ValueError("AXIS_FINE_TOKEN")
        d=(fine.double()-FINE_CENTER)/FINE_CENTER
        if bool((((d<0)&(lo==0))|((d>0)&(hi==0))).any()):
            raise ValueError("AXIS_FINE_EMPTY_HALF")
        return c+d*torch.where(d<0,lo,hi)

    def radius(self,coarse:Tensor):
        _,lo,hi,active=self._widths(coarse)
        w=torch.maximum(lo,hi)
        return torch.where(active,w/(2*FINE_CENTER),w).norm(dim=-1)

    def forward(self,hidden:Tensor,coarse:Tensor)->ActiveCoordinateRefinementV1:
        # The caller supplies ONLY coordinate-bearing event rows (and the
        # preceding causal state); no padding or non-coordinate token.
        if (hidden.shape!=(*coarse.shape[:-1],self.hidden_dim)
            or hidden.device!=coarse.device or not hidden.is_floating_point()):
            raise ValueError("AXIS_FINE_HIDDEN_ADDRESS")
        _,lo,hi,active=self._widths(coarse)
        flat=coarse.reshape(-1,3)
        positions=active.reshape(-1,3).nonzero(as_tuple=False)
        rows,axes=positions.unbind(1)
        x=hidden.reshape(-1,self.hidden_dim)[rows]
        h=x+self.cell_embedding(flat[rows,axes])+self.axis_embedding(axes)
        logits=self.predictor(h)
        bins=torch.arange(FINE_BINS,device=coarse.device)
        low=lo.reshape(-1,3)[rows,axes];high=hi.reshape(-1,3)[rows,axes]
        legal=((low[:,None]>0)|(bins>=FINE_CENTER))&((high[:,None]>0)|(bins<=FINE_CENTER))
        logits=logits.masked_fill(~legal,float("-inf"))
        return ActiveCoordinateRefinementV1(coarse,positions,logits)

    def loss(self,result:ActiveCoordinateRefinementV1,fine:Tensor):
        # Validate all addresses including neutral tokens in narrow cells.
        self.decode(result.coarse,fine)
        rows,axes=result.positions.unbind(1)
        if not len(rows):
            # Differentiable empty reduction, no fabricated supervision.
            return result.logits.sum()
        target=fine.reshape(-1,3)[rows,axes]
        return F.cross_entropy(result.logits.float(),target)

    @torch.no_grad()
    def predict(self,result:ActiveCoordinateRefinementV1):
        fine=torch.full_like(result.coarse,FINE_CENTER)
        rows,axes=result.positions.unbind(1)
        if len(rows):
            fine.reshape(-1,3)[rows,axes]=result.logits.argmax(-1)
        self.decode(result.coarse,fine)
        return fine

    def straight_through_decode(self,result:ActiveCoordinateRefinementV1):
        # Forward is the exact emitted discrete coordinate. Backward
        # differentiates the local categorical expectation only, NOT a
        # fabricated gradient through the coarse-cell argmax.
        fine=self.predict(result)
        hard=self.decode(result.coarse,fine)
        rows,axes=result.positions.unbind(1)
        if not len(rows):
            return hard
        c,lo,hi,_=self._widths(result.coarse)
        d=(torch.arange(FINE_BINS,device=hard.device,dtype=torch.float64)-FINE_CENTER)/FINE_CENTER
        low=lo.reshape(-1,3)[rows,axes,None];high=hi.reshape(-1,3)[rows,axes,None]
        offsets=d[None]*torch.where(d[None]<0,low,high)
        soft=(result.logits.float().softmax(-1).double()*offsets).sum(-1)
        delta=torch.zeros_like(hard).reshape(-1,3)
        delta[rows,axes]=soft-soft.detach()
        return hard+delta.reshape_as(hard)
