"""V90 graph-first capacity candidate; not an admitted production policy.

The input is the existing frozen native articulation bank, one row per joint.
No source parent, coordinates, role labels, ordinal embedding or teacher prefix
enters forward. The root score is a learned extra column; self edges forbidden.
Raw graph validity is measured before any constrained decoding or repair.
"""
from __future__ import annotations

import math
import torch
from torch import nn, Tensor
from torch.nn import functional as F


class NativeGraphFirstCandidateV1(nn.Module):
    def __init__(self, width: int, coord_bins: int, heads: int = 8):
        super().__init__()
        if width % heads or width < heads or coord_bins < 2:
            raise ValueError("AXIS_GRAPH_FIRST_CONFIG")
        self.width=width
        self.coord_bins=coord_bins
        self.norm=nn.LayerNorm(width)
        self.context=nn.TransformerEncoderLayer(
            width,heads,dim_feedforward=2*width,dropout=0.,
            activation="gelu",batch_first=True,norm_first=True)
        self.coord=nn.Linear(width,3*coord_bins)
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.root=nn.Linear(width,1)

    def forward(self, rows: Tensor, *, contextual: bool) -> dict[str, Tensor]:
        if (rows.ndim!=2 or rows.shape[1]!=self.width or rows.shape[0]<1
                or not bool(torch.isfinite(rows).all())):
            raise ValueError("AXIS_GRAPH_FIRST_BANK_DOMAIN")
        h=self.norm(rows)
        if contextual:
            h=self.context(h[None])[0]
        n=h.shape[0]
        coord=self.coord(h).reshape(n,3,self.coord_bins).float()
        pair=(self.query(h).float()@self.key(h).float().T)/math.sqrt(self.width)
        pair=pair.masked_fill(torch.eye(n,device=h.device,dtype=torch.bool),float("-inf"))
        parent=torch.cat((pair,self.root(h).float()),dim=-1)
        return {"coord_logits":coord,"parent_logits":parent,"hidden":h}

    def objective(self, out: dict[str,Tensor], coords: Tensor, parents: Tensor):
        n=out["parent_logits"].shape[0]
        if (coords.shape!=(n,3) or parents.shape!=(n,) or coords.dtype!=torch.long
            or parents.dtype!=torch.long or bool(((parents < -1)|(parents>=n)).any())
            or bool((parents==torch.arange(n,device=parents.device)).any())
            or bool(((coords<0)|(coords>=self.coord_bins)).any())):
            raise ValueError("AXIS_GRAPH_FIRST_TARGET_DOMAIN")
        p=torch.where(parents<0,n,parents)
        c=F.cross_entropy(out["coord_logits"].reshape(-1,self.coord_bins),coords.reshape(-1))
        a=F.cross_entropy(out["parent_logits"],p)
        return c+a,{"coord_ce":c,"parent_ce":a}


V94_PARENT_MARGIN_POLICY="V94_PARENT_SOFTPLUS_MARGIN1_WEIGHT4_ACTOR_MEAN_V1"


def native_parent_margin_loss_v94(logits,parents):
    """V94 loss shape, normalized per actor for moving heterogeneous banks."""
    n=len(parents)
    if (not n or logits.shape!=(n,n+1) or parents.shape!=(n,) or parents.dtype!=torch.long
            or parents.device!=logits.device or bool(((parents < -1)|(parents>=n)).any())
            or bool((parents==torch.arange(n,device=parents.device)).any())):
        raise ValueError("AXIS_V94_MARGIN_DOMAIN")
    invalid=torch.eye(n,n+1,device=logits.device,dtype=torch.bool)
    if not bool(torch.isfinite(logits[~invalid]).all()):
        raise ValueError("AXIS_V94_MARGIN_NONFINITE")
    p=torch.where(parents<0,n,parents)
    true=logits.gather(1,p[:,None]).squeeze(1)
    if n==1:
        return true.sum()*0.
    wrong=invalid.scatter(1,p[:,None],True)
    rival=logits.masked_fill(wrong,-torch.inf).amax(-1)
    return 4.*F.softplus(1.+rival-true).mean()


def native_graph_order_v1(parents: tuple[int,...], *, allow_forest: bool=False):
    """Deterministic parent-before-child serialization; never modify edges.
    Return None for illegal graph. Sibling order is a naming choice only.
    """
    n=len(parents)
    if not n or any(type(p) is not int or p < -1 or p>=n or p==i
                    for i,p in enumerate(parents)):
        return None
    children=[[] for _ in parents]
    roots=[]
    for i,p in enumerate(parents):
        if p==-1:roots.append(i)
        else:children[p].append(i)
    if not roots or (not allow_forest and len(roots)!=1):
        return None
    order=list(roots)
    for i in order:
        order.extend(children[i])
    return tuple(order) if len(order)==n else None


class NativeFactorizedGraphReadoutV1(nn.Module):
    """Compact V92 readout: independent coordinate and contextual parent paths.

    No duplicated inactive attention or prediction heads from the two court
    models. Row identities belong to the native articulation bank, not to
    source ordinals. This is an explicit candidate, not the default ABI.
    """
    def __init__(self,width:int,coord_bins:int,heads:int=8):
        super().__init__()
        if width%heads or width<heads or coord_bins<2:
            raise ValueError("AXIS_FACTORIZED_GRAPH_CONFIG")
        self.width=width; self.coord_bins=coord_bins
        self.coord_norm=nn.LayerNorm(width)
        self.parent_norm=nn.LayerNorm(width)
        self.context=nn.TransformerEncoderLayer(width,heads,dim_feedforward=2*width,
            dropout=0.,activation="gelu",batch_first=True,norm_first=True)
        self.coord=nn.Linear(width,3*coord_bins)
        self.query=nn.Linear(width,width,bias=False)
        self.key=nn.Linear(width,width,bias=False)
        self.root=nn.Linear(width,1)

    def forward(self,rows:Tensor,*,contextual:bool=True)->dict[str,Tensor]:
        if not contextual or rows.ndim!=2 or rows.shape[1]!=self.width or not len(rows) or not bool(torch.isfinite(rows).all()):
            raise ValueError("AXIS_FACTORIZED_GRAPH_BANK_DOMAIN")
        c=self.coord_norm(rows)
        h=self.context(self.parent_norm(rows)[None])[0]
        n=len(rows)
        z=self.coord(c).reshape(n,3,self.coord_bins).float()
        pair=(self.query(h).float()@self.key(h).float().T)/math.sqrt(self.width)
        pair=pair.masked_fill(torch.eye(n,device=h.device,dtype=torch.bool),float("-inf"))
        return dict(coord_logits=z,parent_logits=torch.cat((pair,self.root(h).float()),-1),
                    hidden=h,coord_hidden=c)

    def objective(self,out,coords,parents,*,parent_margin_v94=False):
        # Opt-in live feature margin objective; fixed-bank V94 SVD weights
        # are intentionally NOT transported into the coupled optimizer.
        if type(parent_margin_v94) is not bool:
            raise ValueError("AXIS_V94_MARGIN_POLICY")
        total,terms=NativeGraphFirstCandidateV1.objective(self,out,coords,parents)
        if parent_margin_v94:
            margin=native_parent_margin_loss_v94(out["parent_logits"],parents)
            terms={**terms,"parent_margin_v94":margin}
            total=total+margin
        return total,terms

    def import_v92_branches(self,coord_state,parent_state):
        """Exact trained parameter transport. No label/target assignment."""
        selected={}
        for dest,src,state in (("coord_norm","norm",coord_state),("coord","coord",coord_state),
             ("parent_norm","norm",parent_state),("context","context",parent_state),
             ("query","query",parent_state),("key","key",parent_state),("root","root",parent_state)):
            for name in getattr(self,dest).state_dict():
                selected[dest+"."+name]=state[src+"."+name]
        self.load_state_dict(selected,strict=True)

    @torch.no_grad()
    def serialize_graph(self,out,*,allow_forest:bool=False):
        """Raw argmax graph; hold illegal graphs. Never change a predicted edge."""
        n=out["coord_logits"].shape[0]
        c=out["coord_logits"];p=out["parent_logits"]
        if (c.shape!=(n,3,self.coord_bins) or p.shape!=(n,n+1) or not n
                or c.device!=p.device or not bool(torch.isfinite(c).all())):
            raise ValueError("AXIS_FACTORIZED_GRAPH_OUTPUT_DOMAIN")
        mask=torch.eye(n,n+1,device=p.device,dtype=torch.bool)
        if not bool(torch.isfinite(p[~mask]).all()) or bool(torch.isnan(p[mask]).any()) or bool(torch.isposinf(p[mask]).any()):
            raise ValueError("AXIS_FACTORIZED_GRAPH_LOGIT_DOMAIN")
        pi=p.argmax(-1)
        parents=tuple(torch.where(pi==n,-1,pi).tolist())
        order=native_graph_order_v1(parents,allow_forest=allow_forest)
        if order is None:
            raise ValueError("AXIS_FACTORIZED_RAW_GRAPH_HOLD")
        inv={v:i for i,v in enumerate(order)}
        causal_parents=tuple(-1 if parents[k]<0 else inv[parents[k]] for k in order)
        coords=out["coord_logits"].argmax(-1)
        return dict(native_parents=parents,order=order,causal_parents=causal_parents,
                    native_coords=coords,causal_coords=coords[list(order)])


__all__=["NativeGraphFirstCandidateV1","NativeFactorizedGraphReadoutV1","native_graph_order_v1","native_parent_margin_loss_v94","V94_PARENT_MARGIN_POLICY"]

