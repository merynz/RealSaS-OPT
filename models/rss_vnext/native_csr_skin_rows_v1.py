from __future__ import annotations

"""Loss-only native skin rows, with no full V x J target allocation.

This operator preserves every source-positive joint. An independently
reviewed native-to-AXIS joint permutation is required at the boundary.
It neither admits a teacher nor qualifies the dense student geodesic budget.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
from .native_face_layer_truth_v1 import tensor_sha256_v1
from hashlib import sha256
import json

SCHEMA="RSSvNext.NativeCSRSourceSkinRows.v1"

@dataclass(frozen=True)
class NativeCSRSourceSkinRowsV1:
    indptr:Tensor
    columns:Tensor
    weights:Tensor
    support:Tensor
    native_palette_nodes:Tensor
    axis_native_nodes:Tensor

    @property
    def shape(self):
        return (len(self.support),len(self.axis_native_nodes))

    def validate(self):
        p,c,w,s,n,a=self.indptr,self.columns,self.weights,self.support,self.native_palette_nodes,self.axis_native_nodes
        v,j=self.shape
        if (not 1<=j<=4096 or v<1 or p.shape!=(v+1,) or p.dtype!=torch.long
            or c.ndim!=1 or c.dtype!=torch.long or w.shape!=c.shape or not w.is_floating_point()
            or s.shape!=(v,) or s.dtype!=torch.bool or n.shape!=(j,) or a.shape!=(j,)
            or n.dtype!=torch.long or a.dtype!=torch.long
            or any(t.device!=w.device for t in (p,c,s,n,a))
            or w.requires_grad or not bool(torch.isfinite(w).all()) or bool((w<=0).any())
            or int(p[0])!=0 or int(p[-1])!=len(c) or bool((p[1:]<p[:-1]).any())
            or bool(((c<0)|(c>=j)).any()) or bool((n<0).any()) or bool((a<0).any())
            or len(torch.unique(n))!=j or len(torch.unique(a))!=j
            or not torch.equal(torch.sort(n).values,torch.sort(a).values)):
            raise ValueError("NATIVE_CSR_SKIN_DOMAIN")
        counts=p[1:]-p[:-1]
        row=torch.repeat_interleave(torch.arange(v,device=w.device),counts)
        if len(c)>1 and bool(((row[1:]==row[:-1])&(c[1:]<=c[:-1])).any()):
            raise ValueError("NATIVE_CSR_SKIN_NONCANONICAL_ROW")
        mass=torch.zeros(v,device=w.device,dtype=torch.float64).scatter_add_(0,row,w.double())
        if not bool(torch.allclose(mass[s],torch.ones_like(mass[s]),atol=1e-6,rtol=0)) or bool((mass[~s]!=0).any()):
            raise ValueError("NATIVE_CSR_SKIN_SUPPORT")
        return self

    def receipt_sha256(self):
        payload={"schema":SCHEMA,**{k:tensor_sha256_v1(getattr(self,k)) for k in (
            "indptr","columns","weights","support","native_palette_nodes","axis_native_nodes")}}
        return sha256(json.dumps(payload,sort_keys=True,separators=(",",":")).encode()).hexdigest()

    @torch.no_grad()
    def dense_rows(self,rows:Tensor,*,max_pairs=4_000_000):
        """Gather only requested source rows in verified AXIS order.

        Unknown rows stay zero and retain their separate support mask.
        Repeated requested addresses are allowed; no source weights are pruned.
        """
        v,j=self.shape;p,c,w=self.indptr,self.columns,self.weights
        if (rows.ndim!=1 or rows.dtype!=torch.long or rows.device!=w.device
            or not len(rows) or bool(((rows<0)|(rows>=v)).any())
            or type(max_pairs) is not int or max_pairs<1 or len(rows)*j>max_pairs):
            raise ValueError("NATIVE_CSR_SKIN_QUERY_BUDGET")
        starts=p[rows];counts=p[rows+1]-starts
        dest=torch.repeat_interleave(torch.arange(len(rows),device=w.device),counts)
        offsets=torch.cumsum(counts,0)-counts
        src=torch.arange(len(dest),device=w.device)-offsets[dest]+starts[dest]
        sorted_nodes,axis_positions=torch.sort(self.axis_native_nodes)
        axis_col=axis_positions[torch.searchsorted(sorted_nodes,self.native_palette_nodes)]
        out=w.new_zeros((len(rows),j))
        out[dest,axis_col[c[src]]]=w[src]
        return out,self.support[rows]

    @torch.no_grad()
    def barycentric(self,tri:Tensor,bary:Tensor,*,max_pairs=4_000_000):
        if (tri.ndim!=2 or tri.shape[-1]!=3 or tri.dtype!=torch.long
            or bary.shape!=tri.shape or tri.device!=self.weights.device or bary.device!=tri.device
            or bary.dtype!=self.weights.dtype or not bool(torch.isfinite(bary).all())
            or bool((bary<0).any()) or not torch.allclose(bary.sum(-1),torch.ones_like(bary[:,0]),atol=1e-6,rtol=0)):
            raise ValueError("NATIVE_CSR_SKIN_BARYCENTRIC")
        target=None;support=None
        for k in range(3):
            rows,known=self.dense_rows(tri[:,k],max_pairs=max_pairs)
            x=rows*bary[:,k,None]
            target=x if target is None else target+x
            support=known if support is None else support&known
        # Keep unsupported samples distinct: no imputed or normalized target.
        return target,support

def native_skin_rows_v1(skin,rows:Tensor):
    if isinstance(skin,NativeCSRSourceSkinRowsV1):
        return skin.dense_rows(rows)[0]
    return skin[rows]

def native_skin_identity_v1(skin):
    if isinstance(skin,NativeCSRSourceSkinRowsV1):
        return skin.receipt_sha256()
    return tensor_sha256_v1(skin)


@torch.no_grad()
def native_skin_stationary_dense_digest_v1(skin):
    """Exact historical [1,V,J] tensor digest without a global dense CSR target.

    D's existing dense export remains the authority. This computes the
    equivalent byte stream in AXIS order, not a new stationary receipt.
    """
    if not isinstance(skin,NativeCSRSourceSkinRowsV1):
        return tensor_sha256_v1(skin[None])
    skin.validate()
    v,j=skin.shape
    header=json.dumps({"dtype":str(skin.weights.dtype),"shape":[1,v,j]},
        sort_keys=True,separators=(",",":")).encode()
    h=sha256(header+b"\x00")
    chunk=min(1024,4_000_000//j)
    for start in range(0,v,chunk):
        rows=torch.arange(start,min(v,start+chunk),device=skin.weights.device)
        values,_=skin.dense_rows(rows)
        h.update(values.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
