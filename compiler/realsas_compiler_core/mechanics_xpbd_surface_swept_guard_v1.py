from __future__ import annotations

"""Conservative rejection of unresolved linear substep self-intersections.

A fixed separating axis whose projections are disjoint at BOTH interval
endpoints certifies separation throughout that linear interval. Bisect if no
certificate is found. Candidate closest points only propose axes; their
distance is never used as a lower bound. Unresolved intervals fail closed.
This is a guard, not a continuous contact projection or trajectory of the
internal Gauss-Seidel iterations.
"""
from dataclasses import dataclass
import numpy as np
from .mechanics_xpbd_surface_self_contact_v1 import (
    SurfaceSelfContactTopologyV1,_closest_triangle,_closest_edges,
)
from .types import QualificationError

MAX_BROADPHASE_VISITS=2_000_000
MAX_INTERVAL_VISITS=131072
MAX_DEPTH=12


@dataclass(frozen=True)
class SweptSelfGuardV1:
    candidate_pairs: int
    interval_visits: int


def certify_linear_surface_sweep_v1(start,end,topology:SurfaceSelfContactTopologyV1,*,max_pairs=16384):
    if set(start)!=set(end) or not start or not 1<=max_pairs<=32768:
        raise QualificationError("XPBD_SELF_SWEEP_DOMAIN_INVALID")
    ids=sorted(start);index={j:i for i,j in enumerate(ids)}
    a=np.asarray([start[j] for j in ids],dtype=np.float64)
    b=np.asarray([end[j] for j in ids],dtype=np.float64)
    if a.shape!=(len(ids),3) or b.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise QualificationError("XPBD_SELF_SWEEP_POSITION_INVALID")
    # Small conservative coordinate error allowance. A large coordinate
    # magnitude can reduce acceptance, never increase the claimed precision.
    eps=1.e-10*max(1.,float(np.max(np.abs(a))),float(np.max(np.abs(b))))
    lo=np.minimum(a,b);hi=np.maximum(a,b)
    faces=[tuple(index[j] for j in f) for f in topology.faces]
    edges=[tuple(index[j] for j in e) for e in topology.edges]
    work=len(ids)*len(faces)+len(edges)*(len(edges)-1)//2
    if work>MAX_BROADPHASE_VISITS:
        raise QualificationError("XPBD_SELF_SWEEP_BROADPHASE_RESOURCE_BOUND")
    def adjacent(x,y):
        return x==y or ids[y] in topology.one_ring.get(ids[x],())
    pairs=[]
    def add(left,right,kind):
        pairs.append((left,right,kind))
        if len(pairs)>max_pairs:
            raise QualificationError("XPBD_SELF_SWEEP_CANDIDATE_RESOURCE_BOUND")
    for f in faces:
        low=np.min(lo[list(f)],axis=0);high=np.max(hi[list(f)],axis=0)
        hits=np.flatnonzero(np.all(hi+eps>=low,axis=1)&np.all(lo-eps<=high,axis=1))
        for v in hits:
            if not any(adjacent(v,j) for j in f):add((int(v),),f,"VT")
    if edges:
        ei=np.asarray(edges,dtype=np.int64)
        el=np.min(lo[ei],axis=1);eh=np.max(hi[ei],axis=1)
        for i,e in enumerate(edges):
            hits=np.flatnonzero(np.all(eh[i+1:]+eps>=el[i],axis=1)&
                np.all(el[i+1:]-eps<=eh[i],axis=1))+i+1
            for j in hits:
                f=edges[j]
                if not any(adjacent(x,y) for x in e for y in f):add(e,f,"EE")
    visits=0
    for left,right,kind in pairs:
        li=list(left);ri=list(right)
        L0,L1=a[li],b[li];R0,R1=a[ri],b[ri]
        stack=[(L0,L1,R0,R1,0)]
        while stack:
            l0,l1,r0,r1,depth=stack.pop()
            visits+=1
            if visits>MAX_INTERVAL_VISITS:
                raise QualificationError("XPBD_SELF_SWEEP_INTERVAL_RESOURCE_BOUND")
            lm=(l0+l1)*.5;rm=(r0+r1)*.5
            axes=list(np.eye(3))
            # Fixed projection axes, tested over both endpoint configurations.
            if kind=="VT":
                axes.append(np.cross(rm[1]-rm[0],rm[2]-rm[0]))
                try:
                    near,_=_closest_triangle(lm[0],*rm)
                    axes.append(lm[0]-near)
                except QualificationError:
                    pass
            else:
                axes.append(np.cross(lm[1]-lm[0],rm[1]-rm[0]))
                try:
                    x,y,_,_=_closest_edges(*lm,*rm)
                    axes.append(x-y)
                except QualificationError:
                    pass
            axes.extend(x-y for x in lm for y in rm)
            separated=False
            for axis in axes:
                norm=float(np.linalg.norm(axis))
                if not np.isfinite(norm) or norm<=1.e-15:continue
                n=axis/norm
                # A consistent ordering at both endpoints is sufficient
                # even if their convex hulls over the full interval overlap.
                lp0,lp1,rp0,rp1=l0@n,l1@n,r0@n,r1@n
                if (min(float(rp0.min()-lp0.max()),float(rp1.min()-lp1.max()))>eps
                    or min(float(lp0.min()-rp0.max()),float(lp1.min()-rp1.max()))>eps):
                    separated=True;break
            if separated:continue
            if depth>=MAX_DEPTH:
                raise QualificationError("XPBD_SELF_SWEEP_UNRESOLVED:"+kind)
            stack.append((lm,l1,rm,r1,depth+1))
            stack.append((l0,lm,r0,rm,depth+1))
    return SweptSelfGuardV1(len(pairs),visits)
