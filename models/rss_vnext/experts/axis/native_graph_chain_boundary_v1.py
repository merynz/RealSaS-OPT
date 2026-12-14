"""Graph-first mechanical CHAIN boundary candidate. No source labels in readout."""
from __future__ import annotations
from collections import Counter
import torch
from torch import nn, Tensor

def chain_boundary_sites_v1(paths):
    """Sites are triples of consecutive joints inside each maximal path."""
    return tuple((p[i-1],p[i],p[i+1]) for p in paths for i in range(1,len(p)-1))

def split_chain_boundaries_v1(paths, decisions):
    sites=chain_boundary_sites_v1(paths)
    if len(decisions)!=len(sites) or any(type(x) is not bool for x in decisions):
        raise ValueError("AXIS_CHAIN_BOUNDARY_DECISION_DOMAIN")
    result=[];k=0
    for path in paths:
        start=0
        for i in range(1,len(path)-1):
            if decisions[k]:
                result.append(tuple(path[start:i+1]));start=i
            k+=1
        result.append(tuple(path[start:]))
    edges=lambda xs:Counter((a,b) for p in xs for a,b in zip(p,p[1:]))
    if edges(paths)!=edges(result):
        raise ValueError("AXIS_CHAIN_BOUNDARY_EDGE_DRIFT")
    return tuple(result)

class NativeGraphChainBoundaryV1(nn.Module):
    """Predict cuts at degree-two interior sites, not new skeleton edges."""
    def __init__(self,width:int,category_count:int):
        super().__init__()
        self.width=width;self.category_count=category_count
        self.readout=nn.Sequential(nn.LayerNorm(3*(width+category_count)),
            nn.Linear(3*(width+category_count),width),nn.GELU(),nn.Linear(width,1))

    def forward(self,hidden:Tensor,morphology_logits:Tensor,sites):
        if hidden.ndim!=2 or hidden.shape[1]!=self.width or morphology_logits.shape!=(len(hidden),self.category_count):
            raise ValueError("AXIS_CHAIN_BOUNDARY_FEATURE_DOMAIN")
        if not sites:
            return hidden.new_empty((0,),dtype=torch.float32)
        ix=torch.as_tensor(sites,device=hidden.device,dtype=torch.long)
        if ix.shape!=(len(sites),3) or bool(((ix<0)|(ix>=len(hidden))).any()):
            raise ValueError("AXIS_CHAIN_BOUNDARY_SITE_DOMAIN")
        rows=torch.cat((hidden,morphology_logits.float().softmax(-1).to(hidden)),dim=-1)
        return self.readout(rows[ix].flatten(1)).float().squeeze(-1)

    @staticmethod
    def qualified_loss(logits,labels,known):
        if logits.shape!=labels.shape or known.shape!=labels.shape or known.dtype!=torch.bool:
            raise ValueError("AXIS_CHAIN_BOUNDARY_TARGET_DOMAIN")
        losses=[]
        for value in (False,True):
            mask=known&(labels==value)
            if bool(mask.any()):
                losses.append(torch.nn.functional.binary_cross_entropy_with_logits(logits[mask],labels[mask].float()))
        if not losses:
            raise ValueError("AXIS_CHAIN_BOUNDARY_NO_REVIEW")
        return torch.stack(losses).mean()
