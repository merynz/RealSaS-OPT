from __future__ import annotations

"""Explicit phase-coupled upper-body FK motion with protected pose replay.

Authored counter-motion, not inferred anatomy, momentum or balance control.
All edits stay in existing animator control tracks.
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
from .mechanics_control_solver_v1 import (ControlTransformIRV1,control_world_transforms_v1,
    prepare_articulation_graph_v1,solve_control_pose_v1)
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_PHASE_COUPLED_UPPER_BODY_V1"


def apply_walk_upper_body_v1(proposal,*,seed,rig,mechanics,feet,forward,up,request):
    def fail(code):raise QualificationError("MOTION_WALK_UPPER_BODY_"+code)
    required={"policy","torso_control_id","arm_control_ids","torso_yaw_rad","arm_swing_rad",
        "maximum_key_rotation_step_rad","maximum_profile_error_rad"}
    if not isinstance(request,Mapping) or set(request)!=required or request["policy"]!=POLICY:
        fail("REQUEST_DOMAIN")
    for k,limit in (("torso_yaw_rad",math.pi/4.),("arm_swing_rad",math.pi/2.),
                    ("maximum_key_rotation_step_rad",math.pi),("maximum_profile_error_rad",.1)):
        x=request[k]
        if type(x) not in (float,int) or not math.isfinite(x) or not 0.<x<=limit:
            fail("SCALAR_DOMAIN")
    torso=request["torso_control_id"];arms=request["arm_control_ids"]
    if (type(torso) is not str or not isinstance(arms,(tuple,list)) or len(arms)!=2
        or any(type(x) is not str for x in arms) or len(set((torso,*arms)))!=3):
        fail("CONTROL_DOMAIN")
    if rig.constraints or rig.chains:fail("CONSTRAINED_OR_CHAIN_RIG_UNSUPPORTED")
    graph=prepare_articulation_graph_v1(rig)
    joints={j.canonical_joint_id:j for j in rig.joints}
    controls={c.canonical_control_id:c for c in rig.controls}
    frames={f.canonical_joint_id:f for f in rig.local_frames}
    owners={jid:cid for jid,cid,_ in graph.direct_rows}
    ids=(torso,*arms);mapped=[]
    for cid in ids:
        c=controls.get(cid)
        if c is None or c.control_kind!="FK" or len(c.target_canonical_joint_ids)!=1:
            fail("EXACT_FK_CONTROL_REQUIRED")
        jid=c.target_canonical_joint_ids[0];j=joints.get(jid);f=frames.get(jid)
        if (j is None or f is None or j.parent_canonical_joint_id is None or owners.get(jid)!=cid
            or c.parent_canonical_control_id!=owners.get(j.parent_canonical_joint_id)
            or not np.allclose(c.rest_P,j.P,rtol=0.,atol=1e-9)
            or len(f.dof_labels)!=3 or set(f.dof_labels)!={"RX","RY","RZ"}
            or f.metadata.get("rotation_limits_rad")):
            fail("EXACT_UNLIMITED_FK_CONTROL_REQUIRED")
        mapped.append(jid)
    def subtree(jid):
        out={jid};todo=[jid]
        while todo:
            children=graph.children[todo.pop()]
            out.update(children);todo.extend(children)
        return out
    upper=subtree(mapped[0]);arm_subtrees=[subtree(x) for x in mapped[1:]]
    if (not set(mapped[1:])<=upper or mapped[0] in set.union(*arm_subtrees)
        or arm_subtrees[0]&arm_subtrees[1] or len(feet)!=2 or len(set(feet))!=2
        or any(f not in joints or f in upper for f in feet)):
        fail("UPPER_LOWER_SUBTREE_DOMAIN")
    protected=set(joints)-upper
    for jid,owner in owners.items():
        if jid not in protected:continue
        current=owner
        while current is not None:
            if current in ids:fail("CONTROL_SUBTREE_ESCAPE")
            current=controls[current].parent_canonical_control_id
    base=mint_canonical_motion_v2(qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics))
    if base.intent!="PROCEDURAL_WALK" or base.loop:fail("WALK_DOMAIN")
    prep=prepare_control_motion_v2(base,rig=rig,mechanics=mechanics)
    seed_prep=prepare_control_motion_v2(seed,rig=rig,mechanics=mechanics)
    def sample(clip,t,p):
        return sample_control_transforms_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t,prepared=p)
    seed_states=sample(seed,0.,seed_prep)
    seed_cw=control_world_transforms_v1(rig,seed_states)
    seed_pose={j.canonical_joint_id:j for j in solve_control_pose_v1(rig,seed_states,
        prepared_articulation=graph).joints}
    up=np.asarray(up,dtype=float);forward=np.asarray(forward,dtype=float)
    lateral=np.cross(up,forward)
    if (up.shape!=(3,) or forward.shape!=(3,) or not np.isfinite(lateral).all()
        or abs(np.linalg.norm(up)-1.)>1e-8 or abs(np.linalg.norm(forward)-1.)>1e-8
        or abs(np.linalg.norm(lateral)-1.)>1e-8):fail("AXIS_DOMAIN")
    arm_separation=(np.asarray(seed_pose[mapped[2]].solved_P)-seed_pose[mapped[1]].solved_P)@lateral
    foot_separation=(np.asarray(seed_pose[feet[1]].solved_P)-seed_pose[feet[0]].solved_P)@lateral
    if abs(arm_separation)<=1e-7 or abs(foot_separation)<=1e-7 or arm_separation*foot_separation<=0.:
        fail("ARM_FOOT_SIDE_ORDER_DOMAIN")
    # The axis is expressed in the parent control's seed frame. Applying a
    # local delta preserves inherited motion, rather than world-locking arms.
    axes={}
    for cid,axis in zip(ids,(up,lateral,lateral)):
        parent=controls[cid].parent_canonical_control_id
        if not np.allclose(seed_cw[parent][2],(1.,1.,1.),rtol=0.,atol=1e-8):
            fail("SEED_PARENT_SCALE_DOMAIN")
        axes[cid]=seed_cw[parent][1].T@axis
    yaw=float(request["torso_yaw_rad"]);swing=float(request["arm_swing_rad"])
    # Positive lateral pitch swings a hanging arm backward. Reverse torso
    # yaw when ordered feet/arms run in the opposite lateral direction.
    amplitude={torso:-math.copysign(yaw,float(arm_separation)),arms[0]:swing,arms[1]:-swing}
    def profile(cid,t):
        return Rotation.from_rotvec(axes[cid]*(amplitude[cid]*math.sin(2.*math.pi*t/base.duration_seconds)))
    def rot(q):return Rotation.from_quat([q[1],q[2],q[3],q[0]])
    tracks={tr.canonical_control_id:tr for tr in proposal.tracks}
    if not tracks:fail("SAMPLE_GRID_DOMAIN")
    times=tuple(k.time_seconds for k in next(iter(tracks.values())).keys)
    if (not 9<=len(times)<=129 or times[0]!=0. or times[-1]!=base.duration_seconds
        or any(tuple(k.time_seconds for k in tr.keys)!=times for tr in tracks.values())):
        fail("SAMPLE_GRID_DOMAIN")
    probes=sorted(set(times)|{(a+b)*.5 for a,b in zip(times,times[1:])})
    if (len(times)+2*len(probes))*(len(joints)+len(controls))>2_000_000:
        fail("REPLAY_RESOURCE_BOUND")
    generated={cid:[] for cid in ids};peak_step=0.
    for i,t in enumerate(times):
        states={s.canonical_control_id:s for s in sample(base,t,prep)}
        for cid in ids:
            state=states.get(cid,ControlTransformIRV1(cid))
            q=profile(cid,t)*rot(state.rotation_quat_wxyz)
            xyzw=q.as_quat();wxyz=np.array([xyzw[3],*xyzw[:3]])
            if generated[cid]:
                previous=np.asarray(generated[cid][-1].rotation_quat_wxyz)
                if previous@wxyz<0:wxyz=-wxyz
                peak_step=max(peak_step,float((rot(previous).inv()*q).magnitude()))
            key=tracks[cid].keys[i] if cid in tracks else ControlMotionKeyProposalIRV1(t)
            generated[cid].append(replace(key,rotation_quat_wxyz=tuple(map(float,wxyz))))
    if peak_step>request["maximum_key_rotation_step_rad"]+1e-8:fail("KEY_ROTATION_STEP_BOUND")
    missing=[cid for cid in ids if cid not in tracks]
    updated=tuple(replace(tr,keys=tuple(generated[tr.canonical_control_id]))
        if tr.canonical_control_id in generated else tr for tr in proposal.tracks)
    updated+=tuple(ControlMotionTrackProposalIRV1("WALK_UPPER_BODY:"+cid,cid,tuple(generated[cid]))
        for cid in missing)
    candidate=seal_control_motion_proposal_v1(replace(proposal,tracks=updated))
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(candidate,rig=rig,mechanics=mechanics))
    cp=prepare_control_motion_v2(motion,rig=rig,mechanics=mechanics)
    profile_error=0.;protected_pos=0.;protected_rot=0.;length_drift=0.
    for t in probes:
        a_states=sample(base,t,prep);b_states=sample(motion,t,cp)
        aa={s.canonical_control_id:s for s in a_states};bb={s.canonical_control_id:s for s in b_states}
        a={j.canonical_joint_id:j for j in solve_control_pose_v1(rig,a_states,prepared_articulation=graph).joints}
        b={j.canonical_joint_id:j for j in solve_control_pose_v1(rig,b_states,prepared_articulation=graph).joints}
        for cid,jid in zip(ids,mapped):
            old=aa.get(cid,ControlTransformIRV1(cid));new=bb[cid]
            parent=joints[jid].parent_canonical_joint_id
            actual=Rotation.from_matrix(np.asarray(b[parent].rotation_basis).T@np.asarray(b[jid].rotation_basis))
            baseline=Rotation.from_matrix(np.asarray(a[parent].rotation_basis).T@np.asarray(a[jid].rotation_basis))
            expected=profile(cid,t)*baseline
            profile_error=max(profile_error,float((expected.inv()*actual).magnitude()))
            if (not np.allclose(old.translation,new.translation,rtol=0.,atol=1e-9)
                or not np.allclose(old.scale,new.scale,rtol=0.,atol=1e-9)):
                fail("CONTROL_TRANSLATION_OR_SCALE_DRIFT")
        for jid in protected:
            protected_pos=max(protected_pos,float(np.linalg.norm(np.asarray(a[jid].solved_P)-b[jid].solved_P)))
            protected_rot=max(protected_rot,float(Rotation.from_matrix(
                np.asarray(a[jid].rotation_basis).T@np.asarray(b[jid].rotation_basis)).magnitude()))
        for jid,j in joints.items():
            parent=j.parent_canonical_joint_id
            if parent is not None:
                la=np.linalg.norm(np.asarray(a[jid].solved_P)-a[parent].solved_P)
                lb=np.linalg.norm(np.asarray(b[jid].solved_P)-b[parent].solved_P)
                length_drift=max(length_drift,float(abs(la-lb)))
            if not np.allclose(a[jid].scale,b[jid].scale,rtol=0.,atol=1e-8):fail("SCALE_DRIFT")
        if (not np.isfinite([profile_error,protected_pos,protected_rot,length_drift]).all()
            or profile_error>request["maximum_profile_error_rad"]
            or max(protected_pos,protected_rot,length_drift)>1e-6):
            fail(f"SAMPLED_REPLAY_BOUND:t={t:.17g}:profile={profile_error:.9g}:"
                f"protected_pos={protected_pos:.9g}:protected_rot={protected_rot:.9g}:length={length_drift:.9g}")
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "base_proposal_sha256":proposal.proposal_lineage_hash,"seed_motion_lineage_hash":seed.motion_lineage_hash,
        "control_ids":list(ids),"joint_ids":mapped,"protected_joint_ids":sorted(protected),
        "materialized_default_control_tracks":missing,"sample_times_seconds":probes,
        "parent_seed_axes":{cid:axis.tolist() for cid,axis in axes.items()},
        "signed_phase_amplitudes_rad":amplitude,"maximum_sampled_profile_error_rad":profile_error,
        "maximum_protected_position_drift":protected_pos,"maximum_protected_rotation_drift":protected_rot,
        "maximum_segment_length_drift":length_drift,"maximum_key_rotation_step_rad":peak_step,
        "dynamic_balance_or_momentum_proven":False,"automatic_anatomical_mapping_performed":False}
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(candidate,metadata={**candidate.metadata,
        "upper_body_counter_motion_report":report}))
