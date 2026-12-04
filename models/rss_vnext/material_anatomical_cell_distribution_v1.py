from __future__ import annotations

"""Observation-conditioned full-support integer cells, not a bounded lattice."""
import torch
from torch import Tensor, nn
import torch.nn.functional as F


class AnatomicalCellDistributionV1(nn.Module):
    """Mixture of discretized logistic product laws in anatomical cell units.

    Shared learned mixture lets coordinates correlate without enumerating a cube.
    Every finite integer triple has nonzero mathematical probability. Count and
    iid cell draws remain trial assumptions. Float64 probability and explicit
    precision HOLD are numerical guards, not a physical extent prior.
    """
    def __init__(self,width:int,components:int=8):
        super().__init__()
        if width<1 or components<1:
            raise ValueError("MATERIAL_ANATOMICAL_CELL_CONFIG")
        self.components=components
        self.query=nn.Parameter(torch.randn(components,width)*.02)
        self.read=nn.MultiheadAttention(width,1,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,7))

    def parameters_from_memory(self,memory):
        q=self.query[None]
        y=self.head(q+self.read(q,memory,memory,need_weights=False)[0])[0].double()
        logits,location,raw_scale=y[:,0],y[:,1:4],y[:,4:7]
        scale=F.softplus(raw_scale)+.25
        if not bool(torch.isfinite(y).all() and torch.isfinite(scale).all()):
            raise ValueError("MATERIAL_ANATOMICAL_CELL_NONFINITE")
        return logits,location,scale

    @staticmethod
    def log_prob(cells:Tensor,params):
        logits,location,scale=params
        if (cells.ndim!=2 or cells.shape[1]!=3 or cells.dtype!=torch.long
                or cells.device!=location.device or bool(((cells<=-(2**53))|(cells>=2**53)).any())):
            raise ValueError("MATERIAL_ANATOMICAL_CELL_DOMAIN")
        delta=cells.double()[:,None]-location[None]
        lower=(delta-.5)/scale[None]
        upper=(delta+.5)/scale[None]
        # log(sigmoid(upper)-sigmoid(lower)) with no subtractive cancellation.
        logmass=F.logsigmoid(upper)+F.logsigmoid(-lower)+torch.log(-torch.expm1(-1./scale))[None]
        return torch.logsumexp(logits.log_softmax(-1)[None]+logmass.sum(-1),dim=-1)

    @staticmethod
    @torch.no_grad()
    def sample(params,count:int,*,generator=None):
        logits,location,scale=params
        if type(count) is not int or count<1:
            raise ValueError("MATERIAL_ANATOMICAL_CELL_COUNT")
        k=torch.multinomial(logits.softmax(0),count,replacement=True,generator=generator)
        u=torch.rand((count,3),dtype=torch.float64,device=location.device,generator=generator)
        # Only handle the exact PRNG endpoint; no spatial clipping.
        u=u.clamp_min(torch.finfo(u.dtype).tiny)
        x=(location[k]+scale[k]*(u.log()-torch.log1p(-u))).round()
        if not bool(torch.isfinite(x).all()) or bool((x.abs()>=2**53).any()):
            raise ValueError("MATERIAL_ANATOMICAL_CELL_PRECISION_HOLD")
        cells=x.long()
        ix=torch.arange(count,device=cells.device)
        for axis in (2,1,0):
            ix=ix[torch.argsort(cells[ix,axis],stable=True)]
        return cells[ix]
