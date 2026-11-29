"""Exact triangle-union UDF diagnostics, including degenerate triangles.
No weld, no signed distance, no training admission. Any explicitly supplied coordinate frame; no admission.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def triangle_union_udf(points, triangles, *, pair_budget=32768):
    q, t = np.asarray(points, dtype=np.float64), np.asarray(triangles, dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != 3 or not len(q) or t.ndim != 3 or t.shape[1:] != (3, 3) or not len(t) or not np.isfinite(q).all() or not np.isfinite(t).all() or type(pair_budget) is not int or pair_budget < 1:
        raise ValueError('UDF_INPUT_DOMAIN')
    out = np.full(len(q), np.inf)
    ts = min(len(t), max(1, int(pair_budget**.5)))
    qs = max(1, pair_budget // ts)
    for i in range(0, len(t), ts):
        a,b,c = t[i:i+ts].transpose(1,0,2)
        ab,ac = b-a,c-a
        n = np.cross(ab,ac)
        nn = np.einsum('ij,ij->i',n,n)
        for j in range(0,len(q),qs):
            p = q[j:j+qs,None,:]
            best = np.full((len(p),len(a)),np.inf)
            for x,y in ((a,b),(b,c),(c,a)):
                d=y-x
                dd=np.einsum('ij,ij->i',d,d)
                rel=p-x
                u=np.divide(np.einsum('qti,ti->qt',rel,d),dd,out=np.zeros(best.shape),where=dd>0).clip(0,1)
                delta=rel-u[...,None]*d
                best=np.minimum(best,np.einsum('qti,qti->qt',delta,delta))
            # Project to plane, accept only inside all three oriented half planes.
            rel=p-a
            h=np.einsum('qti,ti->qt',rel,n)
            ratio=np.divide(h,nn,out=np.zeros_like(h),where=nn>0)
            projected=p-ratio[...,None]*n
            inside=np.broadcast_to(nn>0,best.shape).copy()
            for x,y in ((a,b),(b,c),(c,a)):
                side=np.einsum('qti,ti->qt',np.cross(y-x,projected-x),n)
                inside &= side >= 0
            best=np.minimum(best,np.where(inside,h*ratio,np.inf))
            out[j:j+len(p)]=np.minimum(out[j:j+len(p)],best.min(axis=1))
    if not np.isfinite(out).all():
        raise ValueError('UDF_NONFINITE')
    return np.sqrt(np.maximum(out,0))

