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
from scipy.spatial.transform import Rotation, Slerp
from .motion_rotation_readout_v1 import readout_direction_rotation_v1, solve_bounded_sequence_v1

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
    required={"policy","fk_control_ids","contacts","position_tolerance","maximum_rotation_correction_rad"}
    if (not isinstance(request,Mapping) or not required<=set(request)
        or set(request)-required-{"root_translation","trajectory_targets","sequence_refinement"} or request["policy"]!=POLICY):
        fail("REQUEST_DOMAIN")
    sequence=request.get("sequence_refinement")
    if "sequence_refinement" in request:
        if (not isinstance(sequence,Mapping)
            or not {"baseline_weight","temporal_weight"}<=set(sequence)
            or set(sequence)-{"baseline_weight","temporal_weight","direction_targets"}
            or any(type(sequence[k]) not in (int,float) or not math.isfinite(sequence[k])
                or not 0.<sequence[k]<=1.e4 for k in ("baseline_weight","temporal_weight"))):
            fail("SEQUENCE_REFINEMENT_DOMAIN")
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
    roots=[];charts={};dofs=0
    for cid in selected:
        c=controls[cid]
        if c.control_kind!="FK" or len(c.target_canonical_joint_ids)!=1:
            fail("EXACT_FK_CONTROL_REQUIRED")
        jid=c.target_canonical_joint_ids[0];f=frames.get(jid)
        if jid not in joints or f is None or joints[jid].parent_canonical_joint_id is None:
            fail("UNLIMITED_SPHERICAL_NONROOT_JOINT_REQUIRED")
        labels=tuple(f.dof_labels);limits=f.metadata.get("rotation_limits_rad",{})
        if len(labels)==3 and set(labels)=={"RX","RY","RZ"} and not limits:
            charts[cid]=(slice(dofs,dofs+3),None,None)
            dofs+=3
        elif len(labels)==1 and labels[0] in ("RX","RY","RZ"):
            label=labels[0]
            if not isinstance(limits,Mapping) or set(limits)!={label}:
                fail("HINGE_EXPLICIT_LIMIT_REQUIRED")
            raw=limits[label]
            if (not isinstance(raw,(tuple,list)) or len(raw)!=2
                or any(type(v) not in (int,float) or not math.isfinite(v) for v in raw)
                or not -math.pi<raw[0]<raw[1]<math.pi or raw[1]-raw[0]>=math.pi):
                fail("HINGE_LIMIT_CHART_INVALID")
            F=np.asarray(f.basis,dtype=float)
            if (F.shape!=(3,3) or not np.isfinite(F).all()
                or not np.allclose(F.T@F,np.eye(3),rtol=0.,atol=1e-8)
                or np.linalg.det(F)<.999999):
                fail("HINGE_BASIS_INVALID")
            # Mechanics FK rotations live in parent-control rest object axes.
            # Require exact deform-parent control ownership, with matching
            # pivots; otherwise the local joint chart is not authoritative.
            parent=joints[jid].parent_canonical_joint_id
            pc=controls.get(c.parent_canonical_control_id)
            if (pc is None or pc.control_kind not in ("ROOT","FK")
                or pc.target_canonical_joint_ids!=(parent,)
                or not np.allclose(pc.rest_P,joints[parent].P,rtol=0.,atol=1e-9)):
                fail("HINGE_PARENT_CONTROL_CHART_UNSUPPORTED")
            charts[cid]=(slice(dofs,dofs+1),F[:,("RX","RY","RZ").index(label)],tuple(raw))
            dofs+=1
        else:
            fail("UNLIMITED_SPHERICAL_NONROOT_JOINT_REQUIRED")
        if not np.allclose(c.rest_P,joints[jid].P,rtol=0.,atol=1e-9):
            fail("CONTROL_PIVOT_MISMATCH")
        roots.append(jid)
    if len(set(roots))!=len(roots):fail("CONTROL_OWNERSHIP_COLLISION")
    tracks={t.canonical_control_id:t for t in proposal.tracks}
    root_id=None;root_span=None;root_cap=0.
    if "root_translation" in request:
        config=request["root_translation"]
        if (not isinstance(config,Mapping) or set(config)!={"root_control_id","maximum_root_correction"}
            or type(config["root_control_id"]) is not str or config["root_control_id"] not in controls
            or type(config["maximum_root_correction"]) not in (int,float)
            or not math.isfinite(config["maximum_root_correction"])
            or not 0.<config["maximum_root_correction"]<=1.e4):
            fail("ROOT_TRANSLATION_DOMAIN")
        root_id=config["root_control_id"];root=controls[root_id]
        if (root.control_kind!="ROOT" or root.parent_canonical_control_id is not None
            or len(rig.deform_root_joint_ids)!=1 or root.target_canonical_joint_ids!=rig.deform_root_joint_ids
            or root_id not in tracks):
            fail("ROOT_TRANSLATION_SINGLE_AUTHORED_ROOT_REQUIRED")
        for cid in controls:
            cur=cid;seen=set()
            while cur!=root_id:
                if cur is None or cur in seen or cur not in controls:
                    fail("ROOT_TRANSLATION_DETACHED_CONTROL")
                seen.add(cur);cur=controls[cur].parent_canonical_control_id
        root_cap=float(config["maximum_root_correction"])
        root_span=slice(dofs,dofs+3);dofs+=3
    times=tuple(k.time_seconds for k in proposal.tracks[0].keys) if proposal.tracks else ()
    if (not times or times[0]!=0. or times[-1]!=proposal.duration_seconds or len(times)>256
        or any(tuple(k.time_seconds for k in t.keys)!=times for t in proposal.tracks)
        or len(times)*len(joints)*(dofs+1)*MAX_NFEV>MAX_WORK):
        fail("SAMPLE_GRID_OR_RESOURCE_BOUND")
    if any(not np.allclose(k.scale,(1.,1.,1.),rtol=0.,atol=1e-10)
            for t in proposal.tracks for k in t.keys):
        fail("ANIMATED_SCALE_UNSUPPORTED")
    graph=prepare_articulation_graph_v1(rig)
    direct_owner={jid:cid for jid,cid,_ in graph.direct_rows}
    if root_id is not None and direct_owner.get(rig.deform_root_joint_ids[0])!=root_id:
        fail("ROOT_TRANSLATION_DIRECT_OWNER_MISMATCH")
    for cid,(_,axis,_) in charts.items():
        if axis is None:continue
        j=controls[cid].target_canonical_joint_ids[0]
        parent=joints[j].parent_canonical_joint_id
        if direct_owner.get(j)!=cid or direct_owner.get(parent)!=controls[cid].parent_canonical_control_id:
            fail("HINGE_DIRECT_OWNER_MISMATCH")
    affected=set();stack=list(roots)
    while stack:
        j=stack.pop()
        if j in affected:continue
        affected.add(j);stack.extend(graph.children[j])
    protected=sorted(set(joints)-affected)
    rows=request["contacts"]
    if not isinstance(rows,(list,tuple)) or len(rows)>16 or (not rows and "trajectory_targets" not in request and not (sequence and sequence.get("direction_targets"))):fail("CONTACT_DOMAIN")
    contacts=[]
    for row in rows:
        if not isinstance(row,Mapping) or set(row)!={"joint_id","start_seconds","end_seconds","world_position"}:
            fail("CONTACT_DOMAIN")
        jid=row["joint_id"];a=row["start_seconds"];b=row["end_seconds"];p=row["world_position"]
        if (type(jid) is not str or jid not in (joints if root_id is not None else affected) or type(a) not in (int,float)
            or type(b) not in (int,float) or a not in times or b not in times or b<=a
            or not isinstance(p,(list,tuple)) or len(p)!=3
            or any(type(x) not in (int,float) or not math.isfinite(x) for x in p)):
            fail("CONTACT_DOMAIN")
        contacts.append((jid,a,b,np.asarray(p,dtype=float)))
    trajectories=[]
    if "trajectory_targets" in request:
        rows=request["trajectory_targets"]
        if not isinstance(rows,(tuple,list)) or not 1<=len(rows)<=8:
            fail("TRAJECTORY_DOMAIN")
        seen=set()
        for row in rows:
            if not isinstance(row,Mapping) or set(row)!={"joint_id","world_positions"}:
                fail("TRAJECTORY_DOMAIN")
            jid=row["joint_id"];points=row["world_positions"]
            if (type(jid) is not str or jid in seen
                or jid not in (joints if root_id is not None else affected)
                or not isinstance(points,(tuple,list)) or len(points)!=len(times)
                or any(not isinstance(p,(tuple,list)) or len(p)!=3
                    or any(type(v) not in (int,float) or not math.isfinite(v) or abs(v)>1e4 for v in p)
                    for p in points)):
                fail("TRAJECTORY_DOMAIN")
            seen.add(jid);trajectories.append((jid,np.asarray(points,dtype=float).T))
    def active(t):
        out=[(j,p) for j,a,b,p in contacts if a<=t<=b]
        out.extend((j,np.array([np.interp(t,times,column) for column in xyz])) for j,xyz in trajectories)
        return out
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
        for cid in selected:
            old=states.get(cid,ControlTransformIRV1(cid))
            span,axis,_=charts[cid]
            delta=x[span] if axis is None else axis*x[span][0]
            rot=qrot(old.rotation_quat_wxyz)*Rotation.from_rotvec(delta)
            q=rot.as_quat()
            out[cid]=replace(old,rotation_quat_wxyz=(float(q[3]),*map(float,q[:3])))
        if root_id is not None:
            old=states[root_id]
            out[root_id]=replace(old,translation=tuple(map(float,np.asarray(old.translation)+x[root_span])))
        return out
    # Component bounds are conservative: even the corner of the box is
    # within the requested geodesic correction cap.
    bound=cap/math.sqrt(3.)
    def hinge_angle(state,axis,limits):
        rv=qrot(state.rotation_quat_wxyz).as_rotvec()
        angle=float(rv@axis)
        if (np.linalg.norm(rv-axis*angle)>1e-8
            or angle<limits[0]-1e-9 or angle>limits[1]+1e-9):
            fail("HINGE_BASELINE_OR_REPLAY_LIMIT_DRIFT")
        return min(limits[1],max(limits[0],angle))

    def bounds(states):
        lo=np.full(dofs,-bound);hi=np.full(dofs,bound)
        for cid,(span,axis,limits) in charts.items():
            if axis is None:continue
            angle=hinge_angle(states.get(cid,ControlTransformIRV1(cid)),axis,limits)
            lo[span]=max(-cap,limits[0]-angle)
            hi[span]=min(cap,limits[1]-angle)
        if root_id is not None:
            lo[root_span]=-root_cap/math.sqrt(3.)
            hi[root_span]=root_cap/math.sqrt(3.)
        return lo,hi

    # Explicit target-rest/world evidence, never cross-actor vertex matching.
    orientation_goals=[]
    direction_report=[]
    sequence_report=None
    if sequence and "direction_targets" in sequence:
        direction_rows=sequence["direction_targets"]
        if not isinstance(direction_rows,(tuple,list)) or not 1<=len(direction_rows)<=8:
            fail("DIRECTION_TARGET_DOMAIN")
        seen=set()
        for row in direction_rows:
            if (not isinstance(row,Mapping) or set(row)!={"joint_id","rest_directions",
                "world_directions","weights","prior_weight","angular_tolerance_rad"}):
                fail("DIRECTION_TARGET_DOMAIN")
            jid=row["joint_id"]; angular_tol=row["angular_tolerance_rad"]
            if (type(jid) is not str or jid not in affected or jid in seen
                or type(angular_tol) not in (int,float) or not math.isfinite(angular_tol)
                or not 0.<angular_tol<=.25 or type(row["prior_weight"]) not in (int,float)
                or not isinstance(row["world_directions"],(list,tuple))
                or len(row["world_directions"])!=len(times)):
                fail("DIRECTION_TARGET_DOMAIN")
            seen.add(jid); matrices=[]; reports=[]
            for t,world in zip(times,row["world_directions"]):
                prior=solve(sample(original,t))[jid].rotation_basis
                rotation,report=readout_direction_rotation_v1(row["rest_directions"],world,
                    row["weights"],prior,row["prior_weight"])
                matrices.append(rotation); reports.append(report)
            orientation_goals.append((jid,Slerp(times,Rotation.from_matrix(matrices)),float(angular_tol)))
            direction_report.append({"joint_id":jid,"key_readout_reports":reports,
                "angular_tolerance_rad":float(angular_tol)})
    def orientation_residual(pose,t):
        return [(goal(t).inv()*Rotation.from_matrix(pose[jid].rotation_basis)).as_rotvec()
            for jid,goal,_ in orientation_goals]

    generated={c:[] for c in selected}
    if root_id is not None:generated[root_id]=[]
    max_before=0.;eval_count=0
    previous_correction=np.zeros(dofs)
    sequence_x=None
    if sequence is not None:
        states_by_key=[sample(original,t) for t in times]
        bounds_by_key=[bounds(s) for s in states_by_key]
        scales=np.full(dofs,cap)
        if root_id is not None:scales[root_span]=root_cap
        def frame_residual(i,x):
            nonlocal eval_count
            eval_count+=1
            if eval_count*len(joints)>MAX_WORK:fail("OPTIMIZER_RESOURCE_BOUND")
            t=times[i]
            pose=solve(modified(states_by_key[i],x))
            position=[(np.asarray(pose[j].solved_P)-p)/tol for j,p in active(t)]
            angular=[v/atol for v,(_,_,atol) in zip(orientation_residual(pose,t),orientation_goals)]
            return np.concatenate(position+angular) if position or angular else np.empty(0)
        sequence_x,sequence_report=solve_bounded_sequence_v1(times=times,
            lower=[x[0] for x in bounds_by_key],upper=[x[1] for x in bounds_by_key],
            scales=scales,frame_residual=frame_residual,
            baseline_weight=sequence["baseline_weight"],temporal_weight=sequence["temporal_weight"],
            max_nfev=MAX_NFEV)
    for i,t in enumerate(times):
        states=sample(original,t);before=solve(states);goals=active(t)
        x=np.zeros(dofs)
        lower,upper=bounds(states)
        # Moving targets are underdetermined. Continue the previous chart
        # solution instead of independently choosing a nullspace branch at
        # each key. Project into current absolute hinge/correction bounds.
        reference=np.clip(previous_correction,lower,upper) if trajectories else x
        if sequence_x is not None:
            x=sequence_x[i]
            if goals:
                max_before=max(max_before,max(float(np.linalg.norm(np.asarray(before[j].solved_P)-p))
                    for j,p in goals))
            after=solve(modified(states,x))
            if any(np.linalg.norm(np.asarray(after[j].solved_P)-p)>tol for j,p in goals):
                fail("CONTACT_TARGET_UNREACHABLE")
            if any(np.linalg.norm(v)>atol for v,(_,_,atol) in
                zip(orientation_residual(after,t),orientation_goals)):
                fail("DIRECTION_TARGET_UNREACHABLE")
        elif goals:
            max_before=max(max_before,max(float(np.linalg.norm(np.asarray(before[j].solved_P)-p))
                for j,p in goals))
            def residual(v):
                nonlocal eval_count
                eval_count+=1
                if eval_count*len(joints)>MAX_WORK:fail("OPTIMIZER_RESOURCE_BOUND")
                pose=solve(modified(states,v))
                return np.concatenate([*(np.asarray(pose[j].solved_P)-p for j,p in goals),
                    1e-6*(v-reference)])
            opt=least_squares(residual,reference,bounds=(lower,upper),method="trf",
                max_nfev=MAX_NFEV,xtol=1e-11,ftol=1e-11,gtol=1e-11)
            x=opt.x
            after=solve(modified(states,x))
            if any(np.linalg.norm(np.asarray(after[j].solved_P)-p)>tol for j,p in goals):
                fail("CONTACT_TARGET_UNREACHABLE")
        if trajectories:previous_correction=x.copy()
        new=modified(states,x)
        if root_id is not None:
            generated[root_id].append(replace(tracks[root_id].keys[len(generated[root_id])],
                translation=new[root_id].translation))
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
    max_after=0.;max_length=0.;max_protected=0.;max_protected_rotation=0.;max_angle=0.;count=0;max_root=0.;max_root_rotation=0.
    max_orientation_error=0.
    for t in probes:
        a_states=sample(original,t);b_states=sample(corrected,t)
        a=solve(a_states);b=solve(b_states)
        shift=np.zeros(3)
        if root_id is not None:
            shift=np.asarray(b_states[root_id].translation)-a_states[root_id].translation
            max_root=max(max_root,float(np.linalg.norm(shift)))
            max_root_rotation=max(max_root_rotation,float((qrot(a_states[root_id].rotation_quat_wxyz).inv()*
                qrot(b_states[root_id].rotation_quat_wxyz)).magnitude()))
            if max_root>root_cap+1e-8 or max_root_rotation>1e-8:
                fail("ROOT_TRANSLATION_REPLAY_DRIFT")
        for cid in selected:
            old=a_states.get(cid,ControlTransformIRV1(cid))
            new=b_states[cid]
            _,axis,limits=charts[cid]
            if axis is not None:
                hinge_angle(old,axis,limits)
                hinge_angle(new,axis,limits)
                jid=controls[cid].target_canonical_joint_ids[0]
                parent=joints[jid].parent_canonical_joint_id
                for solved,state in ((a,old),(b,new)):
                    actual=np.asarray(solved[parent].rotation_basis).T@np.asarray(solved[jid].rotation_basis)
                    if not np.allclose(actual,qrot(state.rotation_quat_wxyz).as_matrix(),rtol=0.,atol=1e-7):
                        fail("HINGE_EXECUTED_LOCAL_ROTATION_DRIFT")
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
            max_protected=max(max_protected,float(np.linalg.norm(np.asarray(a[jid].solved_P)+shift-b[jid].solved_P)))
            max_protected_rotation=max(max_protected_rotation,float(np.max(np.abs(
                np.asarray(a[jid].rotation_basis)-b[jid].rotation_basis))))
        for j,p in active(t):
            count+=1;max_after=max(max_after,float(np.linalg.norm(np.asarray(b[j].solved_P)-p)))
        for v,(_,_,atol) in zip(orientation_residual(b,t),orientation_goals):
            error=float(np.linalg.norm(v))
            max_orientation_error=max(max_orientation_error,error)
            if not math.isfinite(error) or error>atol:
                fail("SAMPLED_DIRECTION_TARGET_DRIFT")
        if (not np.isfinite([max_after,max_length,max_protected,max_protected_rotation,max_angle]).all()
            or max_after>tol or max(max_length,max_protected)>min(tol,1e-6)
            or max_protected_rotation>1e-6 or max_angle>cap+1e-8):
            fail(f"SAMPLED_CONTACT_OR_POSE_DRIFT:t={t:.17g}:goal={max_after:.9g}:"
                f"length={max_length:.9g}:protected={max_protected:.9g}:"
                f"protected_rotation={max_protected_rotation:.9g}:angle={max_angle:.9g}")
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "base_proposal_sha256":proposal.proposal_lineage_hash,"fk_control_ids":list(selected),
        "protected_joint_ids":protected,"contact_probe_count":count,"optimizer_forward_evaluations":eval_count,
        "maximum_key_contact_error_before":max_before,"maximum_sampled_contact_error_after":max_after,
        "maximum_baseline_segment_length_drift":max_length,"maximum_protected_position_drift":max_protected,
        "maximum_protected_rotation_drift":max_protected_rotation,"maximum_rotation_correction_rad":max_angle,
        "root_track_modified":root_id is not None,"continuous_contact_proven":False,
        **({"joint_root_fk_optimization":True,"root_control_id":root_id,
            "maximum_sampled_root_correction":max_root,
            "maximum_sampled_root_rotation_drift":max_root_rotation,
            "protected_position_reference":"BASELINE_PLUS_ROOT_TRANSLATION"} if root_id is not None else {}),
        "optimization_dof_count":dofs,
        **({"sequence_refinement_report":sequence_report,
            "direction_readout_report":direction_report,
            "maximum_sampled_orientation_error_rad":max_orientation_error,
            "direction_evidence_independently_verified":False,
            "direction_target_interpolation":"SLERP_OF_REGULARIZED_TARGET_ROTATIONS"}
            if sequence_report is not None else {}),
        "limited_hinge_controls":[{"canonical_control_id":cid,"axis_rest_object":axis.tolist(),
            "limits_rad":list(limits)} for cid,(_,axis,limits) in charts.items() if axis is not None],
        "hinge_limit_check_scope":"AUTHORED_KEYS_AND_INTERVAL_MIDPOINTS",
        "source_contact_inferred":False,"source_visual_parity_proven":False,
        **({"trajectory_target_count":len(trajectories),"trajectory_interpolation":"PIECEWISE_LINEAR_WORLD_TARGETS",
            "maximum_sampled_goal_error_after":max_after,"trajectory_is_source_contact_truth":False,
            "trajectory_temporal_policy":("JOINT_BOUNDED_CORRECTION_SEQUENCE_V1" if sequence_report is not None
                else "PREVIOUS_BOUNDED_CORRECTION_CONTINUATION_V1")}
            if trajectories else {})}
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(candidate,metadata={
        **candidate.metadata,"contact_fk_ik_report":report}))
