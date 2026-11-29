from __future__ import annotations

"""Explicit planted anchor correction by a shared root translation.

This bounded operator does not infer contacts, solve leg IK, or change the
canonical rig. It rejects incompatible simultaneous contacts and verifies
actual Mechanics output at keys and interval midpoints.
"""
from collections.abc import Mapping
from dataclasses import replace
import math
import numpy as np

from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_ir_v1 import qualify_control_motion_v1, seal_control_motion_proposal_v1
from .control_motion_runtime_v2 import sample_control_transforms_v2
from .mechanics_control_solver_v1 import solve_control_pose_v1, prepare_articulation_graph_v1
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_PLANTED_ANCHOR_ROOT_TRANSLATION_V1"
MAX_JOINT_SAMPLES=1_000_000


def correct_planted_anchor_root_v1(proposal, *, rig, mechanics, request):
    def fail(code):
        raise QualificationError("MOTION_CONTACT_ROOT_"+code)
    required={"policy","root_control_id","contacts","position_tolerance","maximum_root_correction"}
    if (not isinstance(request,Mapping) or not required<=set(request)
        or set(request)-required-{"transition"} or request["policy"]!=POLICY):
        fail("REQUEST_DOMAIN")
    tol=request["position_tolerance"];cap=request["maximum_root_correction"]
    if (type(tol) not in (float,int) or type(cap) not in (float,int)
        or not math.isfinite(tol) or not math.isfinite(cap) or not 0.<tol<=cap
        or cap>1.e4):
        fail("TOLERANCE_DOMAIN")
    transition=request.get("transition")
    if "transition" in request:
        if (not isinstance(transition,Mapping) or set(transition)!={
                "duration_seconds","maximum_correction_speed","maximum_correction_velocity_jump"}
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<=0. for v in transition.values())
            or transition["duration_seconds"]>proposal.duration_seconds):
            fail("TRANSITION_POLICY_INVALID")
        # Loop seams need a cyclic trajectory solve, not a silent fade to zero.
        if proposal.loop:fail("LOOP_TRANSITION_UNSUPPORTED")
    base=qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics)
    root_id=request["root_control_id"]
    controls={c.canonical_control_id:c for c in rig.controls}
    joints={j.canonical_joint_id:j for j in rig.joints}
    if type(root_id) is not str or root_id not in controls:
        fail("ROOT_CONTROL_UNKNOWN")
    root=controls[root_id]
    if (root.control_kind!="ROOT" or root.parent_canonical_control_id is not None
        or len(rig.deform_root_joint_ids)!=1
        or root.target_canonical_joint_ids!=rig.deform_root_joint_ids):
        fail("SINGLE_ROOT_CONTROL_REQUIRED")
    # All controls must inherit the corrected translation. No detached
    # world-space handles may silently move independently of the root.
    for cid in controls:
        cur=cid;seen=set()
        while cur!=root_id:
            if cur is None or cur in seen or cur not in controls:
                fail("DETACHED_CONTROL_UNSUPPORTED")
            seen.add(cur);cur=controls[cur].parent_canonical_control_id
    tracks={t.canonical_control_id:t for t in proposal.tracks}
    if root_id not in tracks:
        fail("ROOT_TRACK_REQUIRED")
    track=tracks[root_id]
    times=tuple(k.time_seconds for k in track.keys)
    if (not times or times[0]!=0. or times[-1]!=proposal.duration_seconds
        or any(tuple(k.time_seconds for k in t.keys)!=times for t in proposal.tracks)
        or (2*len(times)-1)*len(joints)>MAX_JOINT_SAMPLES):
        fail("SAMPLE_GRID_OR_RESOURCE_BOUND")
    rows=request["contacts"]
    if not isinstance(rows,(list,tuple)) or not 1<=len(rows)<=64:
        fail("CONTACT_DOMAIN")
    contacts=[]
    for row in rows:
        if not isinstance(row,Mapping) or set(row)!={"joint_id","start_seconds","end_seconds","world_position"}:
            fail("CONTACT_DOMAIN")
        jid=row["joint_id"];start=row["start_seconds"];end=row["end_seconds"]
        p=row["world_position"]
        if (type(jid) is not str or jid not in joints
            or type(start) not in (float,int) or type(end) not in (float,int)
            or start not in times or end not in times or end<=start
            or not isinstance(p,(list,tuple)) or len(p)!=3
            or any(type(x) not in (float,int) or not math.isfinite(x) for x in p)):
            fail("CONTACT_DOMAIN")
        contacts.append((jid,start,end,np.asarray(p,dtype=float)))
    def active(t):
        return [(jid,p) for jid,a,b,p in contacts if a<=t<=b]
    graph=prepare_articulation_graph_v1(rig)
    # Preserve exact endpoint sampling while auditing a looping clip.
    original=replace(mint_canonical_motion_v2(base),loop=False)
    def solve(motion,t):
        states=sample_control_transforms_v2(motion,rig=rig,mechanics=mechanics,time_seconds=t)
        pose=solve_control_pose_v1(rig,states,prepared_articulation=graph)
        return pose,{j.canonical_joint_id:j for j in pose.joints}
    corrections=[];contact_mask=[];max_before=0.
    for key in track.keys:
        t=key.time_seconds
        _,by=solve(original,t)
        offsets=[p-np.asarray(by[j].solved_P) for j,p in active(t)]
        d=np.mean(offsets,axis=0) if offsets else np.zeros(3)
        if offsets:
            max_before=max(max_before,max(float(np.linalg.norm(x)) for x in offsets))
            if any(np.linalg.norm(x-d)>tol for x in offsets):
                fail("INCOMPATIBLE_SIMULTANEOUS_CONTACTS")
        if not np.isfinite(d).all() or np.linalg.norm(d)>cap:
            fail("CORRECTION_BOUND")
        corrections.append(d)
        contact_mask.append(bool(offsets))
    transition_report=None
    if transition is not None:
        # Preserve hard contact keys. In free gaps blend neighboring boundary
        # offsets over actual time; long gaps return to the authored trajectory.
        # These are sampled smoothstep values, not a new spline runtime.
        width=float(transition["duration_seconds"])
        anchors=[i for i,on in enumerate(contact_mask) if on]
        if not anchors:fail("TRANSITION_CONTACT_REQUIRED")
        def smooth(u):
            u=min(1.,max(0.,u))
            return u*u*(3.-2.*u)
        bounds=[-1,*anchors,len(times)]
        changed=0
        for l,r in zip(bounds,bounds[1:]):
            if r<=l+1:continue
            for i in range(l+1,r):
                t=times[i]
                if l>=0 and r<len(times) and times[r]-times[l]<=2.*width:
                    u=smooth((t-times[l])/(times[r]-times[l]))
                    d=(1.-u)*corrections[l]+u*corrections[r]
                else:
                    d=np.zeros(3)
                    if l>=0:d=d+(1.-smooth((t-times[l])/width))*corrections[l]
                    if r<len(times):d=d+(1.-smooth((times[r]-t)/width))*corrections[r]
                if not np.isfinite(d).all() or np.linalg.norm(d)>cap:
                    fail("CORRECTION_BOUND")
                corrections[i]=d
                changed+=int(np.any(d!=0.))
        slopes=np.diff(np.asarray(corrections),axis=0)/np.diff(np.asarray(times))[:,None]
        max_speed=float(np.max(np.linalg.norm(slopes,axis=1)))
        max_jump=float(np.max(np.linalg.norm(np.diff(slopes,axis=0),axis=1))) if len(slopes)>1 else 0.
        if (not np.isfinite([max_speed,max_jump]).all()
            or max_speed>transition["maximum_correction_speed"]
            or max_jump>transition["maximum_correction_velocity_jump"]):
            fail("TRANSITION_VELOCITY_BOUND")
        transition_report={
            "policy":"FREE_GAP_SMOOTHSTEP_KEY_OFFSETS_V1",
            "duration_seconds":width,"free_keys_adjusted":changed,
            "maximum_piecewise_linear_correction_speed":max_speed,
            "maximum_piecewise_linear_correction_velocity_jump":max_jump,
            "hard_contact_keys_modified_by_transition":False,
            "continuous_derivative_proven":False,
        }
    new_keys=[replace(k,translation=tuple(map(float,np.asarray(k.translation)+d)))
        for k,d in zip(track.keys,corrections)]
    new_track=replace(track,keys=tuple(new_keys))
    candidate=seal_control_motion_proposal_v1(replace(proposal,
        tracks=tuple(new_track if t.canonical_control_id==root_id else t for t in proposal.tracks)))
    corrected=replace(mint_canonical_motion_v2(qualify_control_motion_v1(candidate,
        rig=rig,mechanics=mechanics)),loop=False)
    probes=sorted(set(times)|{(a+b)*.5 for a,b in zip(times,times[1:])})
    # Verify the root correction is a rigid translation of the entire solved
    # character, not accidental limb stretching or orientation drift.
    max_after=0.;max_shape=0.;max_rotation=0.;contact_samples=0
    correction_columns=np.asarray(corrections).T
    for t in probes:
        pa,a=solve(original,t);pb,b=solve(corrected,t)
        expected=np.array([np.interp(t,times,correction_columns[k]) for k in range(3)])
        for jid in joints:
            x,y=a[jid],b[jid]
            max_shape=max(max_shape,float(np.linalg.norm(np.asarray(y.solved_P)-x.solved_P-expected)))
            max_rotation=max(max_rotation,float(np.max(np.abs(np.asarray(x.rotation_basis)-y.rotation_basis))))
            if not np.allclose(x.scale,y.scale,rtol=0.,atol=1e-8):fail("REPLAY_SCALE_DRIFT")
        if (len(pa.constraint_residuals)!=len(pb.constraint_residuals)
            or any(x!=y or abs(u-v)>tol for (x,u),(y,v) in zip(pa.constraint_residuals,pb.constraint_residuals))):
            fail("REPLAY_CONSTRAINT_DRIFT")
        for jid,target in active(t):
            contact_samples+=1
            max_after=max(max_after,float(np.linalg.norm(np.asarray(b[jid].solved_P)-target)))
        if (not np.isfinite([max_after,max_shape,max_rotation]).all()
            or max_after>tol or max_shape>min(tol,1e-6) or max_rotation>1e-6):
            fail("CONTACT_OR_RIGID_REPLAY_DRIFT")
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "base_proposal_sha256":proposal.proposal_lineage_hash,
        "contact_count":len(contacts),"contact_probe_count":contact_samples,
        "maximum_authored_key_contact_error_before":max_before,
        "maximum_sampled_contact_error_after":max_after,
        "maximum_rigid_translation_error":max_shape,
        "maximum_rotation_matrix_error":max_rotation,
        "maximum_root_correction":max(float(np.linalg.norm(d)) for d in corrections),
        "continuous_contact_proven":False,"source_contact_inferred":False,
        "leg_ik_correction_performed":False,"source_visual_parity_proven":False,
        **({"transition_report":transition_report} if transition_report is not None else {})}
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(candidate,metadata={
        **candidate.metadata,"contact_root_correction_report":report}))
