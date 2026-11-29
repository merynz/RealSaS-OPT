"""Bounded vertical root trajectory in a two-link reach envelope.

The linear program selects a least-total-drop key sequence under exact
keywise above-foot annulus constraints and discrete velocity/acceleration
bounds. A separate analytical segment check rejects hidden inner-annulus
violations. This is kinematic planning, not a dynamics or balance proof.
"""
import math
import numpy as np
from scipy.optimize import linprog

POLICY="ADAPTIVE_ROOT_DROP_TRAJECTORY_V1"


def plan_adaptive_root_drop_v1(hip_paths,foot_paths,segment_lengths,up,*,times,
        maximum_drop,reach_margin,maximum_vertical_speed,maximum_key_acceleration,minimum_drop=0.):
    def fail(code):raise ValueError("WALK_ADAPTIVE_REACH_"+code)
    hips=np.asarray(hip_paths,dtype=float);feet=np.asarray(foot_paths,dtype=float)
    lengths=np.asarray(segment_lengths,dtype=float);up=np.asarray(up,dtype=float)
    ts=np.asarray(times,dtype=float)
    if (hips.ndim!=3 or hips.shape[0]!=2 or hips.shape[2]!=3 or not 3<=hips.shape[1]<=129
        or feet.shape!=hips.shape or lengths.shape!=(2,2) or up.shape!=(3,)
        or ts.shape!=(hips.shape[1],) or not all(np.isfinite(x).all() for x in (hips,feet,lengths,up,ts))
        or np.any(lengths<=1e-10) or abs(np.linalg.norm(up)-1.)>1e-8
        or ts[0]!=0. or not 0.<ts[-1]<=60.):
        fail("DOMAIN")
    scalars=(maximum_drop,reach_margin,maximum_vertical_speed,maximum_key_acceleration,minimum_drop)
    if (any(type(x) not in (float,int) or not math.isfinite(x) for x in scalars)
        or not 0.<=minimum_drop<=maximum_drop<=100. or not 0.<=reach_margin<=100.
        or not 0.<maximum_vertical_speed<=100. or not 0.<maximum_key_acceleration<=1000.):
        fail("DOMAIN")
    dt=np.diff(ts);n=len(ts)
    if np.any(dt<=1e-8) or not np.allclose(dt,dt[0],rtol=1e-9,atol=1e-12):
        fail("UNIFORM_TIME_GRID_REQUIRED")
    h=float(dt[0])
    d=hips-feet;vertical=d@up
    lateral=np.linalg.norm(d-vertical[...,None]*up,axis=-1)
    upper=lengths.sum(axis=1)-reach_margin
    lower=np.abs(lengths[:,0]-lengths[:,1])+reach_margin
    if np.any(upper<=lower) or np.any(lateral>upper[:,None]):
        fail("HORIZONTAL_OR_MARGIN_INFEASIBLE")
    # On the above-foot branch the two-link annulus intersects the
    # vertical line in a single interval at each key.
    upper_vertical=np.sqrt(np.maximum(0.,upper[:,None]**2-lateral**2))
    lower_vertical=np.sqrt(np.maximum(0.,lower[:,None]**2-lateral**2))
    lo=np.maximum(minimum_drop,np.max(vertical-upper_vertical,axis=0))
    hi=np.minimum(maximum_drop,np.min(vertical-lower_vertical,axis=0))
    eps=1e-9*max(1.,float(np.max(lengths)))
    if np.any(lo>hi):fail("KEY_INTERVAL_INFEASIBLE")
    A=[];B=[]
    for i in range(n-1):
        row=np.zeros(n);row[i]=-1.;row[i+1]=1.
        A.extend((row,-row));B.extend((maximum_vertical_speed*h,)*2)
    for i in range(n-2):
        row=np.zeros(n);row[i:i+3]=(1.,-2.,1.)
        A.extend((row,-row));B.extend((maximum_key_acceleration*h*h,)*2)
    result=linprog(np.ones(n),A_ub=np.asarray(A),b_ub=np.asarray(B),
        bounds=list(zip(lo,hi)),method="highs",options={"maxiter":2000,
            "primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9})
    if result.status==2:fail("TRAJECTORY_INFEASIBLE")
    if not result.success or result.x is None:fail("OPTIMIZER_FAILED")
    drop=np.asarray(result.x,dtype=float)
    speed=np.diff(drop)/dt
    acceleration=np.diff(speed)/h
    if (drop.shape!=(n,) or not np.isfinite(drop).all() or np.any(drop<lo-eps) or np.any(drop>hi+eps)
        or np.max(np.abs(speed))>maximum_vertical_speed+eps
        or np.max(np.abs(acceleration))>maximum_key_acceleration+eps):
        fail("OPTIMIZER_REPLAY_BOUND")
    # Each relative displacement is exactly affine on the planned key
    # interval. Its max norm is at an endpoint; its min norm is obtained
    # by projecting the origin onto that segment.
    adjusted=d-drop[None,:,None]*up
    norm=np.linalg.norm(adjusted,axis=-1)
    a=adjusted[:,:-1];delta=adjusted[:,1:]-a
    dd=np.sum(delta*delta,axis=-1)
    u=np.clip(np.divide(-np.sum(a*delta,axis=-1),dd,out=np.zeros_like(dd),where=dd>0.),0.,1.)
    min_segment=np.linalg.norm(a+u[...,None]*delta,axis=-1)
    if (np.any(adjusted@up < -eps) or np.any(norm>upper[:,None]+eps)
        or np.any(min_segment<lower[:,None]-eps)):
        fail("ANNULUS_INFEASIBLE")
    return {"policy":POLICY,"sample_times_seconds":ts.tolist(),"root_drop_by_key":drop.tolist(),
        "minimum_actual_drop":float(drop.min()),"maximum_actual_drop":float(drop.max()),
        "mean_actual_drop":float(drop.mean()),"minimum_requested_drop":float(minimum_drop),
        "maximum_drop":float(maximum_drop),"reach_margin":float(reach_margin),
        "minimum_key_drop_bounds":lo.tolist(),"maximum_key_drop_bounds":hi.tolist(),
        "minimum_segment_distance":min_segment.min(axis=1).tolist(),"maximum_key_distance":norm.max(axis=1).tolist(),
        "lower_reach":lower.tolist(),"upper_reach":upper.tolist(),
        "maximum_vertical_speed":float(np.max(np.abs(speed))),
        "maximum_key_acceleration":float(np.max(np.abs(acceleration))),
        "allowed_vertical_speed":float(maximum_vertical_speed),
        "allowed_key_acceleration":float(maximum_key_acceleration),
        "piecewise_linear_reach_envelope_pass":True,
        "key_linear_program_objective":"MINIMUM_SUM_OF_KEY_DROPS",
        "continuous_acceleration_or_balance_proven":False,"joint_limits_or_balance_proven":False}
