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


class AnatomicalActorStructureDistributionV2(nn.Module):
    """Shared actor mode couples P, J and the entire cell multiset.

    Exact mixture likelihood; no donor geometry, count clipping or teacher
    support enters generation. Cells remain iid conditional on the shared
    mode, not marginally iid. Full integer support is preserved.
    """
    def __init__(self,width,heads,modes,components,record_cap,joint_cap):
        super().__init__()
        self.modes,self.components=modes,components
        self.mode_query=nn.Parameter(torch.randn(modes,width)*.02)
        self.cell_query=nn.Parameter(torch.randn(components,width)*.02)
        self.mode_read=nn.MultiheadAttention(width,heads,batch_first=True)
        self.cell_read=nn.MultiheadAttention(width,heads,batch_first=True)
        self.mode_head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,3))
        self.cell_head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,7))
        with torch.no_grad():
            import math
            self.mode_head[-1].bias[1:].copy_(torch.tensor([.5*math.log(record_cap),.5*math.log(joint_cap)]))

    def parameters_from_memory(self,memory,*,chunk=256):
        from .material_component_bank_v1 import project_full_bank_kv_v1,read_projected_full_bank_v1
        def read(att,q):
            return read_projected_full_bank_v1(att,q,project_full_bank_kv_v1(att,memory),max_query_chunk=chunk)
        mode=self.mode_query[None]+read(self.mode_read,self.mode_query[None])
        h=self.mode_head(mode)[0].double()
        rates=h[:,1:].exp().clamp_min(1e-6)
        q=(mode[:, :,None]+self.cell_query[None,None]).reshape(1,self.modes*self.components,-1)
        y=self.cell_head(q+read(self.cell_read,q))[0].double().reshape(self.modes,self.components,7)
        cells=tuple((v[:,0],v[:,1:4],F.softplus(v[:,4:])+ .25) for v in y.unbind(0))
        if not bool(torch.isfinite(h).all() and torch.isfinite(rates).all() and torch.isfinite(y).all()):
            raise ValueError("MATERIAL_RECORD_FLOW_STRUCTURE_NONFINITE")
        return rates,(h[:,0],cells)

    @staticmethod
    def count_log_prob(rates,counts):
        return counts*rates.log()-rates-torch.lgamma(counts+1)

    def count_posterior(self,rates,params,counts):
        return (params[0].log_softmax(0)+self.count_log_prob(rates,counts).sum(-1)).softmax(0)

    def nll(self,indices,joint_count,rates,params):
        from torch.utils.checkpoint import checkpoint
        unique,hist=torch.unique(indices,dim=0,return_counts=True)
        hist=hist.double()
        counts=rates.new_tensor([len(indices)-1,joint_count-1])
        cp=self.count_log_prob(rates,counts)
        logprior=params[0].log_softmax(0)
        record_nll=-torch.logsumexp(logprior+cp[:,0],0)
        joint_nll=-torch.logsumexp((logprior+cp[:,0]).log_softmax(0)+cp[:,1],0)
        coefficient=torch.lgamma(hist.sum()+1)-torch.lgamma(hist+1).sum()
        def block(x,h,logits,loc,scale):
            return (AnatomicalCellDistributionV1.log_prob(x,(logits,loc,scale))*h).sum()
        log_cells=[]
        for mode in params[1]:
            parts=[checkpoint(block,x,h,*mode,use_reentrant=False) if torch.is_grad_enabled() else block(x,h,*mode)
                   for x,h in zip(unique.split(4096),hist.split(4096))]
            log_cells.append(torch.stack(parts).sum()+coefficient)
        cell_nll=-torch.logsumexp((logprior+cp.sum(-1)).log_softmax(0)+torch.stack(log_cells),0)
        return dict(record_count_nll=record_nll,joint_count_nll=joint_nll,cell_nll=cell_nll,
            structure_nll=record_nll+joint_nll+cell_nll)
