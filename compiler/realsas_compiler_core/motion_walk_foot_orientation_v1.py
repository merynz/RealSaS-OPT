from __future__ import annotations

"""Explicit ankle orientation in the existing control chart, not sole contact.

The seed joint's world rotation is held during stance and pitched about an
explicit world lateral axis during swing. Replays verify that the orientation
edit does not move the ankle centers or change the non-foot articulation.
"""
from collections.abc import Mapping
from dataclasses import replace
import math
import numpy as np
from scipy.spatial.transform import Rotation

from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_ir_v1 import (ControlMotionKeyProposalIRV1,ControlMotionTrackProposalIRV1,
    qualify_control_motion_v1,seal_control_motion_proposal_v1)
from .control_motion_runtime_v2 import prepare_control_motion_v2,sample_control_transforms_v2
from .mechanics_control_solver_v1 import (
    ControlTransformIRV1,control_world_transforms_v1,prepare_articulation_graph_v1,solve_control_pose_v1,
)
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_STANCE_SEED_ORIENTATION_SWING_PITCH_V1"


def apply_walk_foot_orientation_v1(proposal,*,seed,rig,mechanics,feet,forward,up,request,sole_roll_state=None):
    def fail(code):raise QualificationError("MOTION_WALK_FOOT_ORIENTATION_"+code)
    required={"policy","foot_control_ids","swing_pitch_rad","orientation_tolerance_rad",
        "maximum_local_correction_rad","maximum_key_rotation_step_rad"}
    if not isinstance(request,Mapping) or set(request)!=required or request["policy"]!=POLICY:
        fail("REQUEST_DOMAIN")
    def scalar(k,lo,hi,include_zero=False):
        v=request[k]
        if type(v) not in (int,float) or not math.isfinite(v) or v>hi or (v<lo if include_zero else v<=lo):
            fail("SCALAR_DOMAIN")
        return float(v)
    pitch=scalar("swing_pitch_rad",-math.pi/3.,math.pi/3.,True)
    if sole_roll_state is not None and pitch!=0.:fail("SOLE_ROLL_PITCH_CONFLICT")
    tol=scalar("orientation_tolerance_rad",0.,.15)
    cap=scalar("maximum_local_correction_rad",0.,math.pi)
    step_cap=scalar("maximum_key_rotation_step_rad",0.,math.pi)
    ids=request["foot_control_ids"]
    if (not isinstance(ids,(tuple,list)) or len(ids)!=2 or any(type(x) is not str for x in ids)
        or len(set(ids))!=2 or len(feet)!=2 or len(set(feet))!=2):
        fail("CONTROL_DOMAIN")
    if rig.constraints or rig.chains:fail("CONSTRAINED_OR_CHAIN_RIG_UNSUPPORTED")
    graph=prepare_articulation_graph_v1(rig)
    joints={j.canonical_joint_id:j for j in rig.joints}
    controls={c.canonical_control_id:c for c in rig.controls}
    frames={f.canonical_joint_id:f for f in rig.local_frames}
    owners={jid:cid for jid,cid,_ in graph.direct_rows}
    subtrees=[]
    for cid,foot in zip(ids,feet):
        c=controls.get(cid);j=joints.get(foot);f=frames.get(foot)
        if (c is None or j is None or f is None or c.control_kind!="FK"
            or c.target_canonical_joint_ids!=(foot,) or owners.get(foot)!=cid
            or j.parent_canonical_joint_id is None
            or c.parent_canonical_control_id!=owners.get(j.parent_canonical_joint_id)
            or not np.allclose(c.rest_P,j.P,rtol=0.,atol=1e-9)
            or set(f.dof_labels)!={"RX","RY","RZ"} or len(f.dof_labels)!=3
            or f.metadata.get("rotation_limits_rad")):
            fail("EXACT_UNLIMITED_ANKLE_CONTROL_REQUIRED")
        subtree={foot};todo=[foot]
        while todo:
            children=graph.children[todo.pop()]
            subtree.update(children);todo.extend(children)
        subtrees.append(subtree)
    if subtrees[0]&subtrees[1]:fail("FOOT_SUBTREE_OVERLAP")
    # Descendants may rotate with a foot only if no outside joint is driven by
    # that control subtree. Verify actual replay even after this static check.
    for cid,subtree in zip(ids,subtrees):
        for jid,owner in owners.items():
            current=owner
            while current is not None and current!=cid:
                current=controls[current].parent_canonical_control_id
            if current==cid and jid not in subtree:fail("CONTROL_SUBTREE_ESCAPE")
    base=mint_canonical_motion_v2(qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics))
    prepared=prepare_control_motion_v2(base,rig=rig,mechanics=mechanics)
    tracks={t.canonical_control_id:t for t in proposal.tracks}
    if not tracks:fail("SAMPLE_GRID_DOMAIN")
    times=tuple(k.time_seconds for k in next(iter(tracks.values())).keys)
    if (not 2<=len(times)<=129 or times[0]!=0. or times[-1]!=base.duration_seconds
        or any(tuple(k.time_seconds for k in tr.keys)!=times for tr in tracks.values())):
        fail("SAMPLE_GRID_DOMAIN")
    probes=sorted(set(times)|{(a+b)*.5 for a,b in zip(times,times[1:])})
    if (len(times)+2*len(probes))*(len(joints)+len(controls))>2_000_000:
        fail("REPLAY_RESOURCE_BOUND")
    seed_pose=solve_control_pose_v1(rig,sample_control_transforms_v2(seed,rig=rig,
        mechanics=mechanics,time_seconds=0.),prepared_articulation=graph)
    seed_by={j.canonical_joint_id:j for j in seed_pose.joints}
    seed_rot=[np.asarray(seed_by[f].rotation_basis) for f in feet]
    lateral=np.cross(up,forward)
    if lateral.shape!=(3,) or not np.isfinite(lateral).all() or abs(np.linalg.norm(lateral)-1.)>1e-8:
        fail("WORLD_AXIS_DOMAIN")
    def desired(side,t):
        if sole_roll_state is not None:return sole_roll_state(side,t)[1]
        u=min(1.,max(0.,2.*t/base.duration_seconds-side))
        # Signed pitch is zero at each swing boundary, with zero derivative.
        # It is relative to the seed rotation, not an inferred sole frame.
        return Rotation.from_rotvec(lateral*(pitch*16.*u*u*(1.-u)*(1.-u))).as_matrix()@seed_rot[side]
    def sample(clip,t,p):
        return sample_control_transforms_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t,prepared=p)
    def qrot(q):return Rotation.from_quat([q[1],q[2],q[3],q[0]])
    def angular(a,b):return float(Rotation.from_matrix(a.T@b).magnitude())
    missing=tuple(cid for cid in ids if cid not in tracks)
    generated={cid:[] for cid in ids};peak_step=0.
    for i,t in enumerate(times):
        states=sample(base,t,prepared)
        cw=control_world_transforms_v1(rig,states)
        for side,cid in enumerate(ids):
            parent=controls[cid].parent_canonical_control_id
            if parent is None or not np.allclose(cw[parent][2],(1.,1.,1.),rtol=0.,atol=1e-8):
                fail("PARENT_SCALE_OR_CHART_DOMAIN")
            rotation=Rotation.from_matrix(cw[parent][1].T@desired(side,t))
            xyzw=rotation.as_quat();q=np.array([xyzw[3],*xyzw[:3]])
            if generated[cid]:
                prior=np.asarray(generated[cid][-1].rotation_quat_wxyz)
                if prior@q<0:q=-q
                peak_step=max(peak_step,float((qrot(prior).inv()*rotation).magnitude()))
            prior_key=tracks[cid].keys[i] if cid in tracks else ControlMotionKeyProposalIRV1(t)
            generated[cid].append(replace(prior_key,rotation_quat_wxyz=tuple(map(float,q))))
    if peak_step>step_cap+1e-8:fail("KEY_ROTATION_STEP_BOUND")
    updated=tuple(replace(tr,keys=tuple(generated[tr.canonical_control_id]))
        if tr.canonical_control_id in generated else tr for tr in proposal.tracks)
    updated+=tuple(ControlMotionTrackProposalIRV1("WALK_FOOT_ORIENTATION:"+cid,cid,
        tuple(generated[cid])) for cid in missing)
    candidate=seal_control_motion_proposal_v1(replace(proposal,tracks=updated))
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(candidate,rig=rig,mechanics=mechanics))
    cp=prepare_control_motion_v2(motion,rig=rig,mechanics=mechanics)
    protected=set(joints)-set.union(*subtrees)
    peak_error=0.;peak_position=0.;peak_protected=0.;peak_length=0.;peak_correction=0.
    for t in probes:
        a_states=sample(base,t,prepared);b_states=sample(motion,t,cp)
        a={j.canonical_joint_id:j for j in solve_control_pose_v1(rig,a_states,prepared_articulation=graph).joints}
        b={j.canonical_joint_id:j for j in solve_control_pose_v1(rig,b_states,prepared_articulation=graph).joints}
        aa={s.canonical_control_id:s for s in a_states};bb={s.canonical_control_id:s for s in b_states}
        for side,(cid,foot) in enumerate(zip(ids,feet)):
            peak_error=max(peak_error,angular(np.asarray(b[foot].rotation_basis),desired(side,t)))
            peak_position=max(peak_position,float(np.linalg.norm(np.asarray(a[foot].solved_P)-b[foot].solved_P)))
            peak_correction=max(peak_correction,float((qrot(aa.get(cid,ControlTransformIRV1(cid)).rotation_quat_wxyz).inv()*
                qrot(bb[cid].rotation_quat_wxyz)).magnitude()))
        for jid in protected:
            peak_protected=max(peak_protected,float(np.linalg.norm(np.asarray(a[jid].solved_P)-b[jid].solved_P)),
                angular(np.asarray(a[jid].rotation_basis),np.asarray(b[jid].rotation_basis)))
        for jid,j in joints.items():
            parent=j.parent_canonical_joint_id
            if parent is not None:
                la=np.linalg.norm(np.asarray(a[jid].solved_P)-a[parent].solved_P)
                lb=np.linalg.norm(np.asarray(b[jid].solved_P)-b[parent].solved_P)
                peak_length=max(peak_length,float(abs(la-lb)))
            if not np.allclose(a[jid].scale,b[jid].scale,rtol=0.,atol=1e-8):fail("SCALE_DRIFT")
        if (not np.isfinite([peak_error,peak_position,peak_protected,peak_length,peak_correction]).all()
            or peak_error>tol or max(peak_position,peak_protected,peak_length)>1e-6 or peak_correction>cap+1e-8):
            fail(f"SAMPLED_REPLAY_BOUND:t={t:.17g}:orientation={peak_error:.9g}:ankle={peak_position:.9g}:"
                f"protected={peak_protected:.9g}:length={peak_length:.9g}:correction={peak_correction:.9g}")
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "base_proposal_sha256":proposal.proposal_lineage_hash,"seed_motion_lineage_hash":seed.motion_lineage_hash,
        "foot_joint_ids":list(feet),"foot_control_ids":list(ids),"sample_times_seconds":probes,
        "materialized_default_foot_control_tracks":list(missing),
        "maximum_orientation_error_rad":peak_error,"maximum_ankle_position_drift":peak_position,
        "maximum_protected_pose_drift":peak_protected,"maximum_segment_length_drift":peak_length,
        "maximum_local_correction_rad":peak_correction,"maximum_key_rotation_step_rad":peak_step,
        "swing_pitch_axis_world":lateral.tolist(),"seed_orientation_is_sole_contact_truth":False,
        "continuous_contact_proven":False,"ground_clearance_proven":False}
    if sole_roll_state is not None:report["orientation_profile"]="EXPLICIT_SOLE_PIVOT_ROLL"
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(candidate,metadata={
        **candidate.metadata,"foot_orientation_report":report}))
