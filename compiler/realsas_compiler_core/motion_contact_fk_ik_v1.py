from __future__ import annotations

"""Bounded multi-contact IK in the existing animator FK control chart.

The ordinary target-only multi-goal solver does not consume authored FK
motion. This operator instead optimizes explicit existing spherical FK
controls against the real direct-control Mechanics execution. No new rig,
root translation, inferred contacts or constraint/limit authority.
"""
from collections.abc import Mapping
from dataclasses import replace
import math
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_ir_v1 import (ControlMotionKeyProposalIRV1,ControlMotionTrackProposalIRV1,
    qualify_control_motion_v1,seal_control_motion_proposal_v1)
from .control_motion_runtime_v2 import sample_control_transforms_v2
from .mechanics_control_solver_v1 import (ControlTransformIRV1,solve_control_pose_v1,
    prepare_articulation_graph_v1)
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_PLANTED_ANCHOR_FK_IK_V1"
MAX_WORK=12_000_000
MAX_NFEV=80


def correct_planted_anchor_fk_ik_v1(proposal, *, rig, mechanics, request):
    def fail(code):
        raise QualificationError("MOTION_CONTACT_FK_IK_"+code)
    if (not isinstance(request,Mapping) or set(request)!={"policy","fk_control_ids","contacts",
        "position_tolerance","maximum_rotation_correction_rad"} or request["policy"]!=POLICY):
        fail("REQUEST_DOMAIN")
    tol=request["position_tolerance"];cap=request["maximum_rotation_correction_rad"]
    if (type(tol) not in (float,int) or type(cap) not in (float,int)
        or not math.isfinite(tol) or not math.isfinite(cap) or not 0.<tol<=.1 or not 0.<cap<=math.pi):
        fail("TOLERANCE_DOMAIN")
    base=qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics)
    if rig.constraints:
        fail("CONSTRAINED_RIG_UNSUPPORTED")
    controls={c.canonical_control_id:c for c in rig.controls}
    joints={j.canonical_joint_id:j for j in rig.joints}
    frames={f.canonical_joint_id:f for f in rig.local_frames}
    selected=request["fk_control_ids"]
    if (not isinstance(selected,(tuple,list)) or not 1<=len(selected)<=8
        or any(type(c) is not str or c not in controls for c in selected)
        or len(set(selected))!=len(selected)):
        fail("CONTROL_DOMAIN")
    selected=tuple(sorted(selected))
    roots=[]
    for cid in selected:
        c=controls[cid]
        if c.control_kind!="FK" or len(c.target_canonical_joint_ids)!=1:
            fail("EXACT_FK_CONTROL_REQUIRED")
        jid=c.target_canonical_joint_ids[0];f=frames.get(jid)
        if (jid not in joints or f is None or set(f.dof_labels)!={"RX","RY","RZ"}
            or len(f.dof_labels)!=3 or f.metadata.get("rotation_limits_rad",{})
            or joints[jid].parent_canonical_joint_id is None):
            fail("UNLIMITED_SPHERICAL_NONROOT_JOINT_REQUIRED")
        if not np.allclose(c.rest_P,joints[jid].P,rtol=0.,atol=1e-9):
            fail("CONTROL_PIVOT_MISMATCH")
        roots.append(jid)
    if len(set(roots))!=len(roots):fail("CONTROL_OWNERSHIP_COLLISION")
    tracks={t.canonical_control_id:t for t in proposal.tracks}
    times=tuple(k.time_seconds for k in proposal.tracks[0].keys) if proposal.tracks else ()
    dofs=3*len(selected)
    if (not times or times[0]!=0. or times[-1]!=proposal.duration_seconds or len(times)>256
        or any(tuple(k.time_seconds for k in t.keys)!=times for t in proposal.tracks)
        or len(times)*len(joints)*(dofs+1)*MAX_NFEV>MAX_WORK):
        fail("SAMPLE_GRID_OR_RESOURCE_BOUND")
    if any(not np.allclose(k.scale,(1.,1.,1.),rtol=0.,atol=1e-10)
            for t in proposal.tracks for k in t.keys):
        fail("ANIMATED_SCALE_UNSUPPORTED")
    graph=prepare_articulation_graph_v1(rig)
    affected=set();stack=list(roots)
    while stack:
        j=stack.pop()
        if j in affected:continue
        affected.add(j);stack.extend(graph.children[j])
    protected=sorted(set(joints)-affected)
    rows=request["contacts"]
    if not isinstance(rows,(list,tuple)) or not 1<=len(rows)<=16:fail("CONTACT_DOMAIN")
    contacts=[]
    for row in rows:
        if not isinstance(row,Mapping) or set(row)!={"joint_id","start_seconds","end_seconds","world_position"}:
            fail("CONTACT_DOMAIN")
        jid=row["joint_id"];a=row["start_seconds"];b=row["end_seconds"];p=row["world_position"]
        if (type(jid) is not str or jid not in affected or type(a) not in (int,float)
            or type(b) not in (int,float) or a not in times or b not in times or b<=a
            or not isinstance(p,(list,tuple)) or len(p)!=3
            or any(type(x) not in (int,float) or not math.isfinite(x) for x in p)):
            fail("CONTACT_DOMAIN")
        contacts.append((jid,a,b,np.asarray(p,dtype=float)))
    def active(t):
        return [(j,p) for j,a,b,p in contacts if a<=t<=b]
    original=replace(mint_canonical_motion_v2(base),loop=False)
    def sample(m,t):
        return {s.canonical_control_id:s for s in sample_control_transforms_v2(
            m,rig=rig,mechanics=mechanics,time_seconds=t)}
    def solve(states):
        pose=solve_control_pose_v1(rig,tuple(states.values()),prepared_articulation=graph)
        return {j.canonical_joint_id:j for j in pose.joints}
    def qrot(q):
        return Rotation.from_quat((q[1],q[2],q[3],q[0]))
    def modified(states,x):
        out=dict(states)
        for i,cid in enumerate(selected):
            old=states.get(cid,ControlTransformIRV1(cid))
            rot=qrot(old.rotation_quat_wxyz)*Rotation.from_rotvec(x[3*i:3*i+3])
            q=rot.as_quat()
            out[cid]=replace(old,rotation_quat_wxyz=(float(q[3]),*map(float,q[:3])))
        return out
    # Component bounds are conservative: even the corner of the box is
    # within the requested geodesic correction cap.
    bound=cap/math.sqrt(3.)
    generated={c:[] for c in selected}
    max_before=0.;eval_count=0
    for t in times:
        states=sample(original,t);before=solve(states);goals=active(t)
        x=np.zeros(dofs)
        if goals:
            max_before=max(max_before,max(float(np.linalg.norm(np.asarray(before[j].solved_P)-p))
                for j,p in goals))
            def residual(v):
                nonlocal eval_count
                eval_count+=1
                if eval_count*len(joints)>MAX_WORK:fail("OPTIMIZER_RESOURCE_BOUND")
                pose=solve(modified(states,v))
                return np.concatenate([*(np.asarray(pose[j].solved_P)-p for j,p in goals),
                    1e-6*v])
            opt=least_squares(residual,x,bounds=(-bound,bound),method="trf",
                max_nfev=MAX_NFEV,xtol=1e-11,ftol=1e-11,gtol=1e-11)
            x=opt.x
            after=solve(modified(states,x))
            if any(np.linalg.norm(np.asarray(after[j].solved_P)-p)>tol for j,p in goals):
                fail("CONTACT_TARGET_UNREACHABLE")
        new=modified(states,x)
        for cid in selected:
            state=new[cid];q=np.asarray(state.rotation_quat_wxyz)
            if generated[cid] and q@np.asarray(generated[cid][-1].rotation_quat_wxyz)<0:q=-q
            prior=tracks[cid].keys[len(generated[cid])] if cid in tracks else ControlMotionKeyProposalIRV1(t)
            generated[cid].append(replace(prior,rotation_quat_wxyz=tuple(map(float,q))))
    updated=dict(tracks)
    for cid,keys in generated.items():
        if cid in tracks:updated[cid]=replace(tracks[cid],keys=tuple(keys))
        else:updated[cid]=ControlMotionTrackProposalIRV1("CONTACT_FK_IK:"+cid,cid,tuple(keys),
            metadata={"derived_contact_correction":True})
    candidate=seal_control_motion_proposal_v1(replace(proposal,tracks=tuple(updated.values())))
    corrected=replace(mint_canonical_motion_v2(qualify_control_motion_v1(candidate,
        rig=rig,mechanics=mechanics)),loop=False)
    probes=sorted(set(times)|{(a+b)*.5 for a,b in zip(times,times[1:])})
    max_after=0.;max_length=0.;max_protected=0.;max_protected_rotation=0.;max_angle=0.;count=0
    for t in probes:
        a_states=sample(original,t);b_states=sample(corrected,t)
        a=solve(a_states);b=solve(b_states)
        for cid in selected:
            old=a_states.get(cid,ControlTransformIRV1(cid))
            new=b_states[cid]
            max_angle=max(max_angle,float((qrot(old.rotation_quat_wxyz).inv()*qrot(new.rotation_quat_wxyz)).magnitude()))
        for jid,joint in joints.items():
            parent=joint.parent_canonical_joint_id
            if parent is not None:
                la=np.linalg.norm(np.asarray(a[jid].solved_P)-a[parent].solved_P)
                lb=np.linalg.norm(np.asarray(b[jid].solved_P)-b[parent].solved_P)
                max_length=max(max_length,float(abs(la-lb)))
            if not np.allclose(a[jid].scale,b[jid].scale,rtol=0.,atol=1e-8):
                fail("SCALE_DRIFT")
        for jid in protected:
            max_protected=max(max_protected,float(np.linalg.norm(np.asarray(a[jid].solved_P)-b[jid].solved_P)))
            max_protected_rotation=max(max_protected_rotation,float(np.max(np.abs(
                np.asarray(a[jid].rotation_basis)-b[jid].rotation_basis))))
        for j,p in active(t):
            count+=1;max_after=max(max_after,float(np.linalg.norm(np.asarray(b[j].solved_P)-p)))
        if (not np.isfinite([max_after,max_length,max_protected,max_protected_rotation,max_angle]).all()
            or max_after>tol or max(max_length,max_protected)>min(tol,1e-6)
            or max_protected_rotation>1e-6 or max_angle>cap+1e-8):
            fail("SAMPLED_CONTACT_OR_POSE_DRIFT")
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "base_proposal_sha256":proposal.proposal_lineage_hash,"fk_control_ids":list(selected),
        "protected_joint_ids":protected,"contact_probe_count":count,"optimizer_forward_evaluations":eval_count,
        "maximum_key_contact_error_before":max_before,"maximum_sampled_contact_error_after":max_after,
        "maximum_baseline_segment_length_drift":max_length,"maximum_protected_position_drift":max_protected,
        "maximum_protected_rotation_drift":max_protected_rotation,"maximum_rotation_correction_rad":max_angle,
        "root_track_modified":False,"continuous_contact_proven":False,
        "source_contact_inferred":False,"source_visual_parity_proven":False}
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(candidate,metadata={
        **candidate.metadata,"contact_fk_ik_report":report}))
