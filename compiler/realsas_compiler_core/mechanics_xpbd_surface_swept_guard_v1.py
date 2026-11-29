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
import math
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
    broadphase_visits: int = 0


class _SweepBoundsIndex:
    """Immutable median BVH; leaf checks preserve the exact reference AABB test."""
    def __init__(self,lo,hi):
        self.lo=lo;self.hi=hi;self.nodes=[]
        self.root=self._build(np.arange(len(lo),dtype=np.int64)) if len(lo) else -1

    def _build(self,indices):
        lo=self.lo[indices].min(axis=0);hi=self.hi[indices].max(axis=0)
        n=len(self.nodes)
        self.nodes.append((lo,hi,indices,None,None))
        if len(indices)>16:
            axis=int(np.argmax(hi-lo))
            centers=.5*self.lo[indices,axis]+.5*self.hi[indices,axis]
            ordered=indices[np.argsort(centers,kind="stable")]
            mid=len(ordered)//2
            self.nodes[n]=(lo,hi,None,self._build(ordered[:mid]),self._build(ordered[mid:]))
        return n

    def query(self,low,high,eps,charge):
        stack=[self.root] if self.root>=0 else [];out=[]
        while stack:
            charge(1)
            lo,hi,indices,left,right=self.nodes[stack.pop()]
            if not (np.all(hi+eps>=low) and np.all(lo-eps<=high)):continue
            if indices is None:
                stack.extend((left,right))
            else:
                charge(len(indices))
                keep=np.all(self.hi[indices]+eps>=low,axis=1)&np.all(self.lo[indices]-eps<=high,axis=1)
                out.extend(indices[keep].tolist())
        return sorted(out)


def certify_linear_surface_sweep_v1(start,end,topology:SurfaceSelfContactTopologyV1,*,max_pairs=16384,
                                    clearance=0.,_reference_scan=False):
    if type(clearance) not in (int,float) or not math.isfinite(clearance) or clearance<0.:
        raise QualificationError("XPBD_SELF_SWEEP_CLEARANCE_INVALID")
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
    # Expand the broadphase by the requested physical clearance; preserve
    # the historical zero-clearance path when it is not requested.
    separation=clearance+eps
    lo=np.minimum(a,b);hi=np.maximum(a,b)
    faces=[tuple(index[j] for j in f) for f in topology.faces]
    edges=[tuple(index[j] for j in e) for e in topology.edges]
    work=0
    def charge(n):
        nonlocal work
        work+=n
        if work>MAX_BROADPHASE_VISITS:
            raise QualificationError("XPBD_SELF_SWEEP_BROADPHASE_RESOURCE_BOUND")
    vertex_index=None if _reference_scan else _SweepBoundsIndex(lo,hi)
    def adjacent(x,y):
        return x==y or ids[y] in topology.one_ring.get(ids[x],())
    pairs=[]
    def add(left,right,kind):
        pairs.append((left,right,kind))
        if len(pairs)>max_pairs:
            raise QualificationError("XPBD_SELF_SWEEP_CANDIDATE_RESOURCE_BOUND")
    for f in faces:
        low=np.min(lo[list(f)],axis=0);high=np.max(hi[list(f)],axis=0)
        if _reference_scan:
            charge(len(ids))
            hits=np.flatnonzero(np.all(hi+separation>=low,axis=1)&np.all(lo-separation<=high,axis=1))
        else:
            hits=vertex_index.query(low,high,separation,charge)
        for v in hits:
            if not any(adjacent(v,j) for j in f):add((int(v),),f,"VT")
    if edges:
        ei=np.asarray(edges,dtype=np.int64)
        el=np.min(lo[ei],axis=1);eh=np.max(hi[ei],axis=1)
        edge_index=None if _reference_scan else _SweepBoundsIndex(el,eh)
        for i,e in enumerate(edges):
            if _reference_scan:
                charge(len(edges)-i-1)
                hits=np.flatnonzero(np.all(eh[i+1:]+separation>=el[i],axis=1)&
                    np.all(el[i+1:]-separation<=eh[i],axis=1))+i+1
            else:
                hits=(j for j in edge_index.query(el[i],eh[i],separation,charge) if j>i)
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
                if (min(float(rp0.min()-lp0.max()),float(rp1.min()-lp1.max()))>separation
                    or min(float(lp0.min()-rp0.max()),float(lp1.min()-rp1.max()))>separation):
                    separated=True;break
            if separated:continue
            if depth>=MAX_DEPTH:
                raise QualificationError("XPBD_SELF_SWEEP_UNRESOLVED:"+kind)
            stack.append((lm,l1,rm,r1,depth+1))
            stack.append((l0,lm,r0,rm,depth+1))
    return SweptSelfGuardV1(len(pairs),visits,work)


@dataclass(frozen=True)
class SweptSelfRecoveryV1:
    accepted_fraction: float
    rejected_attempts: int
    certificate: SweptSelfGuardV1
    moving_pins: bool = False


def recover_linear_surface_sweep_v1(start,end,topology,*,dynamic_ids,clearance,max_pairs,
                                    accept_endpoint,maximum_backtracks=6,allow_moving_pins=False):
    """Return a certified prefix candidate, without modifying caller arrays.

    Only self-contact uncertainty triggers a retry. Resource/domain errors
    propagate. With explicit moving-pin support, every retry retains the
    prescribed pin endpoint and certifies the entire start-to-candidate
    chord (not a prefix of the original full trajectory). Endpoint callback must
    requalify all non-sweep constraints before this candidate is accepted.
    This is displacement limiting, not collision impulse or TOI projection.
    """
    if (type(maximum_backtracks) is not int or not 0<=maximum_backtracks<=8
        or set(start)!=set(end) or not set(dynamic_ids)<=set(start)
        or len(set(dynamic_ids))!=len(dynamic_ids)):
        raise QualificationError("XPBD_SELF_SWEEP_RECOVERY_DOMAIN_INVALID")
    dynamic=set(dynamic_ids)
    if type(allow_moving_pins) is not bool:
        raise QualificationError("XPBD_SELF_SWEEP_RECOVERY_DOMAIN_INVALID")
    moving=any(not np.array_equal(start[j],end[j]) for j in start if j not in dynamic)
    if moving and not allow_moving_pins:
        raise QualificationError("XPBD_SELF_SWEEP_RECOVERY_MOVING_PIN_UNSUPPORTED")
    for attempt in range(maximum_backtracks+1):
        fraction=2.**(-attempt)
        candidate={j:(end[j].copy() if attempt==0 or j not in dynamic else
            start[j]+fraction*(end[j]-start[j])) for j in start}
        try:
            certificate=certify_linear_surface_sweep_v1(start,candidate,topology,
                max_pairs=max_pairs,clearance=clearance)
        except QualificationError as exc:
            if not str(exc).startswith("XPBD_SELF_SWEEP_UNRESOLVED:"):raise
            continue
        if accept_endpoint(candidate):
            return candidate,SweptSelfRecoveryV1(fraction,attempt,certificate,moving)
    raise QualificationError("XPBD_SELF_SWEEP_RECOVERY_UNQUALIFIED")
