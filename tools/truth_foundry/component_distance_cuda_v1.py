"""Opt-in float64 triangle-union UDF candidate. No admission authority.
CPU reference and independent replay stay unchanged. No automatic fallback.
"""
from __future__ import annotations
import numpy as np


def triangle_union_udf_tensor_v1(points, triangles, *, pair_budget=32768, device='cuda'):
    import torch
    q, t = np.asarray(points, np.float64), np.asarray(triangles, np.float64)
    if (q.ndim != 2 or q.shape[1] != 3 or not len(q) or t.ndim != 3
            or t.shape[1:] != (3, 3) or not len(t) or not np.isfinite(q).all()
            or not np.isfinite(t).all() or type(pair_budget) is not int or pair_budget < 1):
        raise ValueError('UDF_INPUT_DOMAIN')
    dev = torch.device(device)
    if dev.type not in ('cpu', 'cuda'):
        raise ValueError('UDF_DEVICE_UNSUPPORTED')
    if dev.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('UDF_CUDA_REQUIRED')
    # Upload query blocks and triangle blocks separately; no Q x T allocation.
    ts = min(len(t), max(1, int(pair_budget**.5)))
    qs = max(1, pair_budget // ts)
    dot = lambda a, b: (a * b).sum(-1)
    def cross(a, b):
        a, b = torch.broadcast_tensors(a, b)
        return torch.linalg.cross(a, b, dim=-1)
    def ratio(a, b):
        return torch.where(b > 0, a / torch.where(b > 0, b, 1.), 0.)
    with torch.inference_mode():
        out = np.full(len(q), np.inf)
        for j in range(0, len(q), qs):
            p = torch.as_tensor(q[j:j+qs], dtype=torch.float64, device=dev)[:, None, :]
            block = torch.full((len(p),), float('inf'), dtype=torch.float64, device=dev)
            for i in range(0, len(t), ts):
                a,b,c = torch.as_tensor(t[i:i+ts], dtype=torch.float64, device=dev).unbind(1)
                n = cross(b-a,c-a)
                nn = dot(n,n)
                best = torch.full((len(p),len(a)), float('inf'), dtype=torch.float64, device=dev)
                for x,y in ((a,b),(b,c),(c,a)):
                    d = y-x
                    rel = p-x
                    u = ratio(dot(rel,d),dot(d,d)).clamp(0,1)
                    delta = rel-u[...,None]*d
                    best = torch.minimum(best,dot(delta,delta))
                h = dot(p-a,n)
                r = ratio(h,nn)
                projected = p-r[...,None]*n
                inside = (nn>0).expand_as(best).clone()
                for x,y in ((a,b),(b,c),(c,a)):
                    inside &= dot(cross(y-x,projected-x),n)>=0
                best = torch.minimum(best,torch.where(inside,h*r,float('inf')))
                block = torch.minimum(block,best.amin(1))
            out[j:j+len(p)] = block.cpu().numpy()
    if not np.isfinite(out).all():
        raise ValueError('UDF_NONFINITE')
    return np.sqrt(np.maximum(out,0))
