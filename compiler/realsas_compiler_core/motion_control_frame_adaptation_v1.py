from __future__ import annotations

"""Lower rest-frame retarget keys into the actual Mechanics control chart.

The target rig and its control hierarchy are separate graphs. Derive desired
anchor poses using mapped deform ancestry, target rest offsets and retargeted
relative skin deltas, then invert the declared parent-control transform.
The resulting keys are candidates, not source-motion visual proof.
"""

import numpy as np
from scipy.spatial.transform import Rotation

from .mechanics_control_solver_v1 import ControlTransformIRV1, solve_control_pose_v1
from .types import QualificationError

POLICY="MECHANICS_PARENT_CONTROL_FRAME_V1"
MAX_JOINT_SAMPLES=1_000_000


def adapt_retarget_control_frames_v1(*,rig,target_frames,translated,target_joint_to_control):
    def fail(code):
        raise QualificationError("MOTION_CONTROL_FRAME_"+code)
    joints={j.canonical_joint_id:j for j in rig.joints}
    controls={c.canonical_control_id:c for c in rig.controls}
    if len(joints)!=len(rig.joints) or len(controls)!=len(rig.controls):
        fail("ADDRESS_DRIFT")
    if not translated or set(translated)!=set(target_joint_to_control):
        fail("MAPPING_DOMAIN")
    first=next(iter(translated.values()))
    times=tuple(k["time_seconds"] for k in first)
    if not times or len(times)*max(len(joints),len(controls))>MAX_JOINT_SAMPLES:
        fail("RESOURCE_BOUND")
    if any(tuple(k["time_seconds"] for k in keys)!=times for keys in translated.values()):
        fail("TIME_GRID_DRIFT")
    def order(parents):
        remaining=set(parents);ready=set();out=[]
        while remaining:
            batch=sorted(k for k in remaining if parents[k] is None or parents[k] in ready)
            if not batch:fail("HIERARCHY_INVALID")
            ready.update(batch);remaining.difference_update(batch);out.extend(batch)
        return out
    jp={j:joints[j].parent_canonical_joint_id for j in joints}
    cp={c:controls[c].parent_canonical_control_id for c in controls}
    joint_order=order(jp);control_order=order(cp)
    mapped_parent={}
    for jid in translated:
        cur=jp[jid]
        while cur is not None and cur not in translated:cur=jp[cur]
        mapped_parent[jid]=cur
    p_rest={jid:np.asarray(j.P,dtype=float) for jid,j in joints.items()}
    c_rest={cid:np.asarray(c.rest_P,dtype=float) for cid,c in controls.items()}
    frames={jid:np.asarray(target_frames[jid].rotation_matrix,dtype=float) for jid in translated}
    if any(f.shape!=(3,3) or not np.isfinite(f).all() or
        not np.allclose(f.T@f,np.eye(3),rtol=0.,atol=1e-6) or np.linalg.det(f)<.999999
        for f in frames.values()):
        fail("JOINT_BASIS_INVALID")
    mapped_controls={cid:jid for jid,cid in target_joint_to_control.items()}
    if len(mapped_controls)!=len(translated):fail("MAPPING_DOMAIN")
    output={jid:[] for jid in translated}
    pos_error=0.;rot_error=0.
    pos_tol=1e-7*max(1.,float(np.linalg.norm(np.ptp(np.stack(list(p_rest.values())),axis=0))))
    for i,time in enumerate(times):
        desired={}
        for jid in joint_order:
            if jid not in translated:continue
            key=translated[jid][i]
            F=frames[jid]
            R=F@Rotation.from_quat(key["local_rotation_quat_xyzw"]).as_matrix()@F.T
            delta=F@np.asarray(key["local_translation_xyz"],dtype=float)
            if not np.allclose(key["local_scale_xyz"],1.,rtol=0.,atol=1e-9):
                fail("SCALE_UNSUPPORTED")
            parent=mapped_parent[jid]
            if parent is None:desired[jid]=(p_rest[jid]+delta,R)
            else:
                P,Q=desired[parent]
                desired[jid]=(P+Q@(p_rest[jid]-p_rest[parent]+delta),Q@R)
        world={};states=[]
        for cid in control_order:
            parent=cp[cid]
            pp,pr=(np.zeros(3),np.eye(3)) if parent is None else world[parent]
            parent_rest=np.zeros(3) if parent is None else c_rest[parent]
            jid=mapped_controls.get(cid)
            if jid is None:
                world[cid]=(pp+pr@(c_rest[cid]-parent_rest),pr)
                continue
            P,R=desired[jid]
            # A direct control transforms the joint about its own rest pivot.
            pivot=P-R@(p_rest[jid]-c_rest[cid])
            local_t=parent_rest+pr.T@(pivot-pp)-c_rest[cid]
            local_r=pr.T@R
            q=Rotation.from_matrix(local_r).as_quat()
            if output[jid] and q@np.asarray(output[jid][-1]["local_rotation_quat_xyzw"])<0:q=-q
            output[jid].append(dict(time_seconds=time,local_rotation_quat_xyzw=q.tolist(),
                local_translation_xyz=local_t.tolist(),local_scale_xyz=[1.,1.,1.]))
            states.append(ControlTransformIRV1(cid,translation=tuple(local_t),
                rotation_quat_wxyz=(q[3],q[0],q[1],q[2])))
            world[cid]=(pivot,R)
        # The real solver includes all direct owners and the actual constraint
        # program. An incompatible program cannot silently pass the adapter.
        pose=solve_control_pose_v1(rig,tuple(states))
        solved={j.canonical_joint_id:j for j in pose.joints}
        for jid,(P,R) in desired.items():
            j=solved[jid]
            pos_error=max(pos_error,float(np.linalg.norm(np.asarray(j.solved_P)-P)))
            rot_error=max(rot_error,float(np.max(np.abs(np.asarray(j.rotation_basis)-R))))
        if not np.isfinite([pos_error,rot_error]).all() or pos_error>pos_tol or rot_error>1e-6:
            fail("MECHANICS_ANCHOR_REPLAY_DRIFT")
    return output,{"policy":POLICY,"key_count":len(times),"mapped_anchor_count":len(translated),
        "max_anchor_position_error":pos_error,"max_anchor_rotation_matrix_error":rot_error,
        "target_rest_offsets_preserved_in_goal_construction":True,
        "continuous_time_equivalence_proven":False,
        "source_visual_parity_proven":False}
