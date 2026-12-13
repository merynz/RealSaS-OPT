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


__all__=["NativeGraphFirstCandidateV1","native_graph_order_v1"]
