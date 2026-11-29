"""Explicit rigid sole pivot planning for finite two-step locomotion.

Toe-off and heel landing are authored kinematic phases, not inferred force
contacts. Both named sole vertices must be rigidly bound to the foot joint.
"""
from collections.abc import Mapping
import math
import numpy as np
from scipy.spatial.transform import Rotation
from .types import QualificationError
from .hashing import content_sha256

POLICY="EXPLICIT_RIGID_SOLE_PIVOT_ROLL_V1"


def _smooth(u):
    return u*u*(3.-2.*u)


def plan_sole_roll_v1(*,mesh,skin,rig,mechanics,seed_joints,feet,forward,up,
        stride,lift,duration,times,request,ground_request):
    def fail(code):raise QualificationError("MOTION_WALK_SOLE_ROLL_"+code)
    if not isinstance(request,Mapping) or set(request)!={"policy","toe_off_rad",
        "heel_strike_rad","maximum_pivot_error"} or request["policy"]!=POLICY:
        fail("REQUEST_DOMAIN")
    for k,limit in (("toe_off_rad",math.pi/4.),("heel_strike_rad",math.pi/4.),
                    ("maximum_pivot_error",.05)):
        x=request[k]
        if type(x) not in (int,float) or not math.isfinite(x) or not 0.<x<=limit:
            fail("SCALAR_DOMAIN")
    if (mesh is None or skin is None or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash or mechanics.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or mechanics.skin_lineage_hash!=skin.skin_lineage_hash or rig.deform_structure_hash!=skin.deform_structure_hash
        or rig.deform_structure_hash!=mechanics.deform_structure_hash):
        fail("PARENT_DRIFT")
    if not isinstance(ground_request,Mapping) or ground_request.get("policy")!="EXPLICIT_SAMPLED_SOLE_GROUND_PLANE_V1":
        fail("GROUND_GATE_REQUIRED")
    plane=ground_request.get("plane_offset")
    if type(plane) not in (int,float) or not math.isfinite(plane) or abs(plane)>100.:
        fail("PLANE_DOMAIN")
    rows=ground_request.get("feet")
    if not isinstance(rows,(list,tuple)) or len(rows)!=2:fail("SOLE_DOMAIN")
    if not 4<=len(mesh.vertices)<=65536 or len(skin.rows)!=len(mesh.vertices):
        fail("RESOURCE_OR_SKIN_DOMAIN")
    vertices={v.canonical_mesh_vertex_id:np.asarray(v.P,dtype=float) for v in mesh.vertices}
    weights={row.canonical_mesh_vertex_id:row.influences for row in skin.rows}
    if len(vertices)!=len(mesh.vertices) or len(weights)!=len(skin.rows):fail("SOLE_DOMAIN")
    forward=np.asarray(forward,dtype=float);up=np.asarray(up,dtype=float)
    lateral=np.cross(up,forward)
    if lateral.shape!=(3,) or not np.isfinite(lateral).all() or abs(np.linalg.norm(lateral)-1.)>1e-8:
        fail("AXIS_DOMAIN")
    if len(times)<9 or (len(times)-1)%8:fail("PHASE_GRID_REQUIRED")
    plans=[];used=set()
    for foot,row in zip(feet,rows):
        if not isinstance(row,Mapping) or set(row)!={"heel_vertex_id","toe_vertex_id"}:fail("SOLE_DOMAIN")
        ids=(row["heel_vertex_id"],row["toe_vertex_id"])
        j=seed_joints[foot];center=np.asarray(j.solved_P,dtype=float)
        rest=np.asarray(j.rest_P,dtype=float);R=np.asarray(j.rotation_basis,dtype=float)
        if not np.allclose(j.scale,(1.,1.,1.),rtol=0.,atol=1e-8):fail("SEED_SCALE_DOMAIN")
        offsets=[]
        for vid in ids:
            if type(vid) is not str or vid in used or vid not in vertices or vid not in weights:fail("SOLE_ADDRESS_DOMAIN")
            used.add(vid)
            w=weights[vid]
            if len(w)!=1 or w[0][0]!=foot or not math.isfinite(float(w[0][1])) or abs(float(w[0][1])-1.)>1e-8:
                fail("RIGID_FOOT_WEIGHT_REQUIRED")
            p=vertices[vid]
            if p.shape!=(3,) or not np.isfinite(p).all():fail("SOLE_VERTEX_DOMAIN")
            offsets.append(R@(p-rest))
        heel,toe=offsets
        if abs(float((center+heel)@up-plane))>1e-7 or abs(float((center+toe)@up-plane))>1e-7:
            fail("SEED_SOLE_NOT_ON_PLANE")
        if float((toe-heel)@forward)<=1e-6:fail("HEEL_TOE_ORDER_DOMAIN")
        plans.append((center,R,heel,toe,ids))
    toe_angle=float(request["toe_off_rad"]);heel_angle=float(request["heel_strike_rad"])
    def rotation(angle):return Rotation.from_rotvec(lateral*angle).as_matrix()
    def state(side,t):
        center,R,heel,toe,_=plans[side]
        u=min(1.,max(0.,2.*t/duration-side))
        end=center+forward*stride
        if u<=.25:
            angle=toe_angle*_smooth(4.*u)
            p=center+toe-rotation(angle)@toe
        elif u>=.75:
            angle=-heel_angle*_smooth(4.*(1.-u))
            p=end+heel-rotation(angle)@heel
        else:
            v=2.*(u-.25);s=_smooth(v)
            angle=(1.-s)*toe_angle-s*heel_angle
            a=center+toe-rotation(toe_angle)@toe
            b=end+heel-rotation(-heel_angle)@heel
            p=(1.-s)*a+s*b+up*lift*16.*v*v*(1.-v)*(1.-v)
        return p,rotation(angle)@R
    def pivot(side,t):
        center,_,heel,toe,ids=plans[side]
        raw=2.*t/duration-side
        if -1e-12<=raw<=.25+1e-12:return ids[1],center+toe
        if .75-1e-12<=raw<=1.+1e-12:return ids[0],center+forward*stride+heel
        return None
    paths=[[state(side,t)[0].tolist() for t in times] for side in range(2)]
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "mesh_lineage_hash":mesh.mesh_lineage_hash,"skin_lineage_hash":skin.skin_lineage_hash,
        "foot_joint_ids":list(feet),"sole_vertex_ids":[list(p[-1]) for p in plans],
        "toe_off_fraction":[0.,.25],"heel_strike_fraction":[.75,1.],
        "toe_off_rad":toe_angle,"heel_strike_rad":heel_angle,
        "maximum_pivot_error":float(request["maximum_pivot_error"]),
        "rigid_anchor_weights_required":True,"contact_forces_or_balance_proven":False}
    return paths,state,pivot,report
