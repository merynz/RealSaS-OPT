"""Conservative uniform root drop for two-link leg endpoint trajectories.
Geometry only: no joint-limit, dynamics, balance or sole-contact authority.
"""
import math
import numpy as np


def plan_uniform_root_drop_v1(hip_paths, foot_paths, segment_lengths, up, *, maximum_drop, reach_margin, minimum_drop=0.):
    hips=np.asarray(hip_paths,dtype=float)
    feet=np.asarray(foot_paths,dtype=float)
    lengths=np.asarray(segment_lengths,dtype=float)
    up=np.asarray(up,dtype=float)
    if (hips.ndim!=3 or hips.shape[0]!=2 or hips.shape[2]!=3 or not 2<=hips.shape[1]<=129
        or feet.shape!=hips.shape or lengths.shape!=(2,2) or up.shape!=(3,)
        or not all(np.isfinite(a).all() for a in (hips,feet,lengths,up))
        or np.any(lengths<=1e-10) or abs(np.linalg.norm(up)-1.)>1e-8
        or type(maximum_drop) not in (int,float) or not math.isfinite(maximum_drop) or not 0<=maximum_drop<=100.
        or type(minimum_drop) not in (int,float) or not math.isfinite(minimum_drop) or not 0<=minimum_drop<=maximum_drop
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
    drop=max(float(minimum_drop),float(np.max(vertical-cap)))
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
    report={"uniform_root_drop":drop,"reach_margin":float(reach_margin),
        "maximum_drop":float(maximum_drop),"minimum_segment_distance":min_segment.min(axis=1).tolist(),
        "maximum_key_distance":norm.max(axis=1).tolist(),"lower_reach":lower.tolist(),"upper_reach":upper.tolist(),
        "piecewise_linear_reach_envelope_pass":True,"seed_root_height_preserved":drop==0.,
        "joint_limits_or_balance_proven":False}
    if minimum_drop>0.:report["minimum_requested_drop"]=float(minimum_drop)
    return report


def plan_fixed_seed_knee_targets_v1(seed_leg, hip_path, foot_path, forward):
    """One fixed knee pole from the seed, projected onto each hip-foot axis.

    Fail closed at ambiguous straight/folded targets or pole singularities.
    This determines joint centers, not twist, limits, balance or contact.
    """
    seed=np.asarray(seed_leg,dtype=float)
    hips=np.asarray(hip_path,dtype=float)
    feet=np.asarray(foot_path,dtype=float)
    forward=np.asarray(forward,dtype=float)
    if (seed.shape!=(3,3) or hips.ndim!=2 or hips.shape[1]!=3 or feet.shape!=hips.shape
        or not 2<=len(hips)<=129 or forward.shape!=(3,)
        or not all(np.isfinite(x).all() for x in (seed,hips,feet,forward))
        or abs(np.linalg.norm(forward)-1.)>1e-8):
        raise ValueError("WALK_KNEE_PLANE_DOMAIN")
    L1,L2=np.linalg.norm(np.diff(seed,axis=0),axis=1)
    rest_axis=seed[2]-seed[0];rest_distance=np.linalg.norm(rest_axis)
    if min(L1,L2,rest_distance)<=1e-10:
        raise ValueError("WALK_KNEE_SEED_DEGENERATE")
    rest_axis/=rest_distance
    pole=seed[1]-seed[0]
    pole-=rest_axis*(pole@rest_axis)
    fallback=np.linalg.norm(pole)<=1e-7*max(L1,L2)
    if fallback:pole=forward-rest_axis*(forward@rest_axis)
    if np.linalg.norm(pole)<=1e-9:
        raise ValueError("WALK_KNEE_SEED_POLE_UNDEFINED")
    pole/=np.linalg.norm(pole)
    result=[]
    for h,f in zip(hips,feet):
        delta=f-h;distance=np.linalg.norm(delta)
        if not abs(L1-L2)<distance<L1+L2:
            raise ValueError("WALK_KNEE_TARGET_SINGULAR_OR_UNREACHABLE")
        axis=delta/distance
        p=pole-axis*(pole@axis);norm=np.linalg.norm(p)
        if norm<=1e-7:
            raise ValueError("WALK_KNEE_POLE_SINGULAR")
        along=(L1*L1+distance*distance-L2*L2)/(2.*distance)
        height2=L1*L1-along*along
        if height2<=1e-20:
            raise ValueError("WALK_KNEE_TARGET_SINGULAR_OR_UNREACHABLE")
        result.append(h+along*axis+math.sqrt(height2)*p/norm)
    return np.asarray(result),{"seed_pole":pole.tolist(),"forward_fallback":bool(fallback)}
