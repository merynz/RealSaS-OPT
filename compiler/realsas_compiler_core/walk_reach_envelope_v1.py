"""Conservative uniform root drop for two-link leg endpoint trajectories.
Geometry only: no joint-limit, dynamics, balance or sole-contact authority.
"""
import math
import numpy as np


def plan_uniform_root_drop_v1(hip_paths, foot_paths, segment_lengths, up, *, maximum_drop, reach_margin):
    hips=np.asarray(hip_paths,dtype=float)
    feet=np.asarray(foot_paths,dtype=float)
    lengths=np.asarray(segment_lengths,dtype=float)
    up=np.asarray(up,dtype=float)
    if (hips.ndim!=3 or hips.shape[0]!=2 or hips.shape[2]!=3 or not 2<=hips.shape[1]<=129
        or feet.shape!=hips.shape or lengths.shape!=(2,2) or up.shape!=(3,)
        or not all(np.isfinite(a).all() for a in (hips,feet,lengths,up))
        or np.any(lengths<=1e-10) or abs(np.linalg.norm(up)-1.)>1e-8
        or type(maximum_drop) not in (int,float) or not math.isfinite(maximum_drop) or not 0<=maximum_drop<=100.
        or type(reach_margin) not in (int,float) or not math.isfinite(reach_margin) or reach_margin<0):
        raise ValueError("WALK_REACH_DOMAIN")
    d=hips-feet
    vertical=d@up
    lateral=np.linalg.norm(d-vertical[...,None]*up,axis=-1)
    upper=lengths.sum(axis=1)-reach_margin
    lower=np.abs(lengths[:,0]-lengths[:,1])+reach_margin
    if np.any(upper<=lower) or np.any(lateral>upper[:,None]):
        raise ValueError("WALK_REACH_HORIZONTAL_OR_MARGIN_INFEASIBLE")
    cap=np.sqrt(np.maximum(0.,upper[:,None]**2-lateral**2))
    # Stay on the above-foot branch; this intentionally excludes inverted legs.
    # Upper bounds are convex along piecewise-linear target intervals.
    drop=max(0.,float(np.max(vertical-cap)))
    if drop>maximum_drop or np.any(vertical-drop<0.):
        raise ValueError("WALK_REACH_DROP_INFEASIBLE")
    adjusted=d-drop*up
    norm=np.linalg.norm(adjusted,axis=-1)
    a=adjusted[:,:-1];delta=adjusted[:,1:]-a
    dd=np.sum(delta*delta,axis=-1)
    u=np.clip(np.divide(-np.sum(a*delta,axis=-1),dd,out=np.zeros_like(dd),where=dd>0.),0.,1.)
    min_segment=np.linalg.norm(a+u[...,None]*delta,axis=-1)
    eps=1e-10*max(1.,float(np.max(lengths)))
    if np.any(norm>upper[:,None]+eps) or np.any(min_segment<lower[:,None]-eps):
        raise ValueError("WALK_REACH_ANNULUS_INFEASIBLE")
    return {"uniform_root_drop":drop,"reach_margin":float(reach_margin),
        "maximum_drop":float(maximum_drop),"minimum_segment_distance":min_segment.min(axis=1).tolist(),
        "maximum_key_distance":norm.max(axis=1).tolist(),"lower_reach":lower.tolist(),"upper_reach":upper.tolist(),
        "piecewise_linear_reach_envelope_pass":True,"seed_root_height_preserved":drop==0.,
        "joint_limits_or_balance_proven":False}
