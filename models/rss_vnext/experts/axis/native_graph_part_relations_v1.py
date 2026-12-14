"""Graph-first PART proposals: membership and symmetric relations, not ordinal prediction.

Review labels enter objective only. Typed PART ordinals are assigned after grouping.
All proposed groups are connected in the existing chain-overlap graph; complete-link
prevents a single positive bridge from merging mutually incompatible chains.
"""
from __future__ import annotations
import math
import torch
from torch import nn, Tensor
from torch.nn import functional as F

class NativeGraphPartRelationsV1(nn.Module):
    def __init__(self,width:int,category_count:int):
        super().__init__()
        self.width=width
        self.category_count=category_count
        self.path=nn.Sequential(nn.LayerNorm(3*(width+category_count)),
            nn.Linear(3*(width+category_count),width),nn.GELU(),nn.LayerNorm(width))
        self.membership=nn.Linear(width,1)
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.bias=nn.Parameter(torch.zeros(()))

    def forward(self,hidden:Tensor,morphology_logits:Tensor,paths):
        if hidden.ndim!=2 or hidden.shape[1]!=self.width or morphology_logits.shape!=(len(hidden),self.category_count) or not paths:
            raise ValueError("AXIS_GRAPH_PART_FEATURE_DOMAIN")
        if any(len(p)<2 or any(type(j) is not int or not 0<=j<len(hidden) for j in p) for p in paths):
            raise ValueError("AXIS_GRAPH_PART_PATH_DOMAIN")
        h=torch.cat((hidden,morphology_logits.float().softmax(-1).to(hidden)),-1)
        f=self.path(torch.stack([torch.cat((h[p[0]],h[list(p)].mean(0),h[p[-1]])) for p in paths]))
        q,k=self.query(f).float(),self.key(f).float()
        z=q@k.T/math.sqrt(self.width)
        return dict(membership=self.membership(f).float().squeeze(-1),relation=(z+z.T)*.5+self.bias.float())

    @staticmethod
    def qualified_loss(out,part_ids,body_mask):
        a,b=out["membership"],out["relation"];n=len(a)
        if part_ids.shape!=(n,) or body_mask.shape!=(n,) or body_mask.dtype!=torch.bool or part_ids.dtype!=torch.long or bool((part_ids < -1).any()) or bool((body_mask&(part_ids>=0)).any()):
            raise ValueError("AXIS_GRAPH_PART_REVIEW_DOMAIN")
        p=part_ids>=0
        def balanced(z,pos,neg):
            terms=[]
            if bool(pos.any()):terms.append(F.softplus(-z[pos]).mean())
            if bool(neg.any()):terms.append(F.softplus(z[neg]).mean())
            return torch.stack(terms).mean() if terms else z.sum()*0.
        known=p[:,None]&p[None,:]
        upper=torch.triu(torch.ones((n,n),device=a.device,dtype=torch.bool),diagonal=1)
        same=part_ids[:,None]==part_ids[None,:]
        return balanced(a,p,body_mask)+balanced(b,known&upper&same,known&upper&~same)

@torch.no_grad()
def propose_graph_parts_v1(paths,out):
    """Complete-link connected grouping, then connected traversal for serialization.

    Unknown at inference is a prediction, not a source mask. No source labels
    or source group count enters. The ordering of equivalent ties is a local
    naming convention based on the supplied path identities.
    """
    n=len(paths);a=out["membership"];b=out["relation"]
    if a.shape!=(n,) or b.shape!=(n,n) or not bool(torch.isfinite(a).all() and torch.isfinite(b).all()) or len(set(paths))!=n:
        raise ValueError("AXIS_GRAPH_PART_OUTPUT_DOMAIN")
    scores=b.detach().cpu().double().tolist(); sets=[set(p) for p in paths]
    active=(a>=0).tolist();groups=[(i,) for i,v in enumerate(active) if v]
    def canonical(group):return tuple(sorted(paths[i] for i in group))
    while True:
        options=[]
        for x,g in enumerate(groups):
            for y in range(x+1,len(groups)):
                h=groups[y]
                if not any(sets[i]&sets[j] for i in g for j in h):continue
                score=min(scores[i][j] for i in g for j in h)
                if score>=0:options.append((-score,canonical(g+h),x,y))
        if not options:break
        _,_,x,y=min(options)
        groups[x]=groups[x]+groups[y];groups.pop(y)
    ordered=[];part=[]
    for pid,g in enumerate(sorted(groups,key=canonical)):
        rest=set(g);first=min(rest,key=lambda i:paths[i]);rest.remove(first)
        seen=set(sets[first]);order=[first]
        while rest:
            choices=[i for i in rest if seen&sets[i]]
            if not choices:raise ValueError("AXIS_GRAPH_PART_DISCONNECTED")
            i=min(choices,key=lambda i:paths[i]);rest.remove(i);seen.update(sets[i]);order.append(i)
        ordered.extend(order);part.extend([pid]*len(order))
    unknown=sorted((i for i,v in enumerate(active) if not v),key=lambda i:paths[i])
    ordered.extend(unknown);part.extend([-1]*len(unknown))
    return tuple(ordered),tuple(part)
