from __future__ import annotations

"""Explicit finite canonical control-space crossfade, with sampled pose court.

A new editable control proposal, not a modification of either source clip.
No automatic synchronization, foot-lock inheritance or rig retargeting.
"""
import math
from collections.abc import Mapping
from dataclasses import replace
import numpy as np
from scipy.spatial.transform import Rotation
from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,ControlMotionTrackProposalIRV1,
    ControlMotionKeyProposalIRV1,seal_control_motion_proposal_v1,qualify_control_motion_v1,
)
from .control_motion_runtime_v2 import (
    prepare_control_motion_v2,sample_control_transforms_v2,_slerp,
)
from .mechanics_control_solver_v1 import (
    ControlTransformIRV1,prepare_articulation_graph_v1,solve_control_pose_v1,
)
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_CONTROL_CROSSFADE_V1"
MAX_JOINT_PROBES=1_000_000


def compile_control_crossfade_v1(left,right,*,rig,mechanics,request):
    """Return a sealed proposal and a subsequently qualified canonical clip."""
    def fail(code):raise QualificationError("MOTION_CROSSFADE_"+code)
    required={"policy","clip_id","display_name","left_start_seconds","right_start_seconds",
        "duration_seconds","sample_times_seconds","position_tolerance","rotation_matrix_tolerance"}
    if (not isinstance(request,Mapping) or not required<=set(request)
        or set(request)-required-{"root_alignment","contact_correction","phase_map"} or request["policy"]!=POLICY):
        fail("REQUEST_DOMAIN")
    for k in ("clip_id","display_name"):
        if type(request[k]) is not str or not request[k].strip():fail("CLIP_ID_DOMAIN")
    for k in ("left_start_seconds","right_start_seconds","duration_seconds",
              "position_tolerance","rotation_matrix_tolerance"):
        if type(request[k]) not in (int,float) or not math.isfinite(request[k]):fail("SCALAR_DOMAIN")
    a=float(request["left_start_seconds"]);b=float(request["right_start_seconds"])
    duration=float(request["duration_seconds"]);ptol=float(request["position_tolerance"])
    rtol=float(request["rotation_matrix_tolerance"])
    if (not 0.<duration<=86400. or min(a,b)<0. or ("phase_map" not in request and
            (a+duration>left.duration_seconds or b+duration>right.duration_seconds)) or not 0.<ptol<=.1 or not 0.<rtol<=.1):
        fail("WINDOW_OR_TOLERANCE_DOMAIN")
    if rig.constraints or rig.chains:
        fail("CONSTRAINED_RIG_UNSUPPORTED")
    # Finite windows, no wrap. Retain existing canonical sampler at endpoints.
    lp=prepare_control_motion_v2(left,rig=rig,mechanics=mechanics)
    rp=prepare_control_motion_v2(right,rig=rig,mechanics=mechanics)
    controls={c.canonical_control_id:c for c in rig.controls}
    lc={t.canonical_control_id for t in left.control_tracks}
    rc={t.canonical_control_id for t in right.control_tracks}
    if not lc or lc!=rc or any(controls[c].control_kind not in ("ROOT","FK") for c in lc):
        fail("MATCHING_DIRECT_CONTROL_DOMAIN_REQUIRED")
    # The first crossfade policy does not claim interpolation of angular
    # limits, non-spherical charts, or animated scaling.
    if any(f.metadata.get("rotation_limits_rad",{}) or
            len(f.dof_labels)!=3 or set(f.dof_labels)!={"RX","RY","RZ"}
            for f in rig.local_frames):
        fail("JOINT_CHART_UNSUPPORTED")
    if any(not np.allclose(k.scale,(1.,1.,1.),rtol=0.,atol=1e-10)
        for clip in (left,right) for t in clip.control_tracks for k in t.keys):
        fail("ANIMATED_SCALE_UNSUPPORTED")
    raw=request["sample_times_seconds"]
    if (not isinstance(raw,(tuple,list)) or not 2<=len(raw)<=512
        or any(type(t) not in (int,float) or not math.isfinite(t) for t in raw)):
        fail("SAMPLE_GRID_DOMAIN")
    times=tuple(map(float,raw))
    if times[0]!=0. or times[-1]!=duration or any(y<=x for x,y in zip(times,times[1:])):
        fail("SAMPLE_GRID_DOMAIN")
    if (2*len(times)-1)*max(len(rig.joints),len(lc))>MAX_JOINT_PROBES:
        fail("SAMPLE_RESOURCE_BOUND")
    phase_report=None
    phase_times=None;left_phase_times=None;right_phase_times=None
    if "phase_map" in request:
        config=request["phase_map"]
        if (not isinstance(config,Mapping) or set(config)!={"policy","anchors","minimum_rate","maximum_rate"}
            or config["policy"]!="EXPLICIT_PAIRED_PHASE_EVENTS_V1"):
            fail("PHASE_MAP_DOMAIN")
        lo=config["minimum_rate"];hi=config["maximum_rate"]
        if (type(lo) not in (int,float) or type(hi) not in (int,float)
            or not math.isfinite(lo) or not math.isfinite(hi) or not .05<=lo<=hi<=20.):
            fail("PHASE_RATE_BOUND_DOMAIN")
        anchors=config["anchors"]
        if not isinstance(anchors,(list,tuple)) or not 2<=len(anchors)<=32:
            fail("PHASE_ANCHOR_DOMAIN")
        pts=[];lt=[];rt=[];labels=[]
        for row in anchors:
            if (not isinstance(row,Mapping) or set(row)!={"event_id","output_seconds","left_seconds","right_seconds"}
                or type(row["event_id"]) is not str or not row["event_id"].strip()
                or any(type(row[k]) not in (int,float) or not math.isfinite(row[k])
                    for k in ("output_seconds","left_seconds","right_seconds"))):
                fail("PHASE_ANCHOR_DOMAIN")
            labels.append(row["event_id"]);pts.append(float(row["output_seconds"]))
            lt.append(float(row["left_seconds"]));rt.append(float(row["right_seconds"]))
        if (len(set(labels))!=len(labels) or pts[0]!=0. or pts[-1]!=duration
            or lt[0]!=a or rt[0]!=b or lt[-1]>left.duration_seconds or rt[-1]>right.duration_seconds
            or any(t not in times for t in pts)
            or any(y<=x for seq in (pts,lt,rt) for x,y in zip(seq,seq[1:]))):
            fail("PHASE_ANCHOR_DOMAIN")
        lr=np.diff(lt)/np.diff(pts);rr=np.diff(rt)/np.diff(pts)
        if (not np.isfinite(lr).all() or not np.isfinite(rr).all()
            or np.any(lr<lo) or np.any(lr>hi) or np.any(rr<lo) or np.any(rr>hi)):
            fail("PHASE_RATE_BOUND")
        phase_times=tuple(pts);left_phase_times=tuple(lt);right_phase_times=tuple(rt)
        phase_report={"policy":config["policy"],"event_ids":labels,
            "output_event_times_seconds":pts,"left_event_times_seconds":lt,"right_event_times_seconds":rt,
            "left_interval_rates":lr.tolist(),"right_interval_rates":rr.tolist(),
            "phase_events_supplied_by_caller":True,"phase_semantics_inferred":False,
            "phase_velocity_continuity_proven":False,"source_contacts_automatically_inherited":False}
    def left_time(t):
        return a+t if phase_times is None else float(np.interp(t,phase_times,left_phase_times))
    def right_time(t):
        return b+t if phase_times is None else float(np.interp(t,phase_times,right_phase_times))
    ids=tuple(sorted(lc))
    graph=prepare_articulation_graph_v1(rig)
    root_id=None;root_offset=np.zeros(3);alignment_report=None
    root_rotation=np.eye(3);entry_left=np.zeros(3);entry_right=np.zeros(3)
    rigid_alignment=False
    def rot(q):return Rotation.from_quat((q[1],q[2],q[3],q[0]))
    def sample_left(t):
        return {s.canonical_control_id:s for s in sample_control_transforms_v2(
            left,rig=rig,mechanics=mechanics,time_seconds=left_time(t),prepared=lp)}
    def sample_right(t):
        return {s.canonical_control_id:s for s in sample_control_transforms_v2(
            right,rig=rig,mechanics=mechanics,time_seconds=right_time(t),prepared=rp)}
    if "root_alignment" in request:
        config=request["root_alignment"]
        if not isinstance(config,Mapping):fail("ROOT_ALIGNMENT_DOMAIN")
        rigid_alignment=config.get("policy")=="MATCH_ENTRY_ROOT_RIGID_V1"
        fields={"policy","root_control_id","maximum_offset"}
        if rigid_alignment:fields.add("maximum_rotation_rad")
        if (set(config)!=fields
            or config["policy"] not in ("MATCH_ENTRY_ROOT_TRANSLATION_V1","MATCH_ENTRY_ROOT_RIGID_V1")
            or type(config["root_control_id"]) is not str or config["root_control_id"] not in lc
            or type(config["maximum_offset"]) not in (int,float)
            or not math.isfinite(config["maximum_offset"]) or not 0.<config["maximum_offset"]<=1.e4):
            fail("ROOT_ALIGNMENT_DOMAIN")
        root_id=config["root_control_id"];root=controls[root_id]
        if (root.control_kind!="ROOT" or root.parent_canonical_control_id is not None
            or len(rig.deform_root_joint_ids)!=1
            or root.target_canonical_joint_ids!=rig.deform_root_joint_ids
            or {jid:cid for jid,cid,_ in graph.direct_rows}.get(rig.deform_root_joint_ids[0])!=root_id):
            fail("ROOT_ALIGNMENT_SINGLE_ROOT_REQUIRED")
        for cid in controls:
            cur=cid;seen=set()
            while cur!=root_id:
                if cur is None or cur in seen or cur not in controls:
                    fail("ROOT_ALIGNMENT_DETACHED_CONTROL")
                seen.add(cur);cur=controls[cur].parent_canonical_control_id
        l0=sample_left(0.)[root_id];r0=sample_right(0.)[root_id]
        entry_left=np.asarray(l0.translation);entry_right=np.asarray(r0.translation)
        root_offset=entry_left-entry_right
        if rigid_alignment:
            cap=config["maximum_rotation_rad"]
            if type(cap) not in (int,float) or not math.isfinite(cap) or not 0.<cap<=math.pi:
                fail("ROOT_ALIGNMENT_ROTATION_BOUND_DOMAIN")
            joint=next(j for j in rig.joints if j.canonical_joint_id==rig.deform_root_joint_ids[0])
            if not np.allclose(root.rest_P,joint.P,rtol=0.,atol=1e-9):
                fail("ROOT_ALIGNMENT_PIVOT_DRIFT")
            delta=rot(l0.rotation_quat_wxyz)*rot(r0.rotation_quat_wxyz).inv()
            if delta.magnitude()>cap:fail("ROOT_ALIGNMENT_ROTATION_BOUND")
            root_rotation=delta.as_matrix()
        if not np.isfinite(root_offset).all() or np.linalg.norm(root_offset)>config["maximum_offset"]:
            fail("ROOT_ALIGNMENT_OFFSET_BOUND")
        alignment_report={"policy":config["policy"],"root_control_id":root_id,
            "translation_offset":root_offset.tolist(),"root_orientation_alignment_performed":rigid_alignment}
        if rigid_alignment:
            alignment_report["rotation_matrix"]=root_rotation.tolist()
            alignment_report["rotation_angle_rad"]=float(Rotation.from_matrix(root_rotation).magnitude())
    def aligned_right(y):
        if root_id is None:return y
        out=dict(y)
        if rigid_alignment:
            s=y[root_id]
            q=(Rotation.from_matrix(root_rotation)*rot(s.rotation_quat_wxyz)).as_quat()
            t=entry_left+root_rotation@(np.asarray(s.translation)-entry_right)
            out[root_id]=replace(s,translation=tuple(map(float,t)),
                rotation_quat_wxyz=(float(q[3]),*map(float,q[:3])))
        else:
            out[root_id]=replace(y[root_id],translation=tuple(map(float,np.asarray(y[root_id].translation)+root_offset)))
        return out
    def blend(t):
        x=sample_left(t)
        y=aligned_right(sample_right(t))
        u=t/duration
        w=u*u*(3.-2.*u)
        if w==0.:return tuple(x[c] for c in ids)
        if w==1.:return tuple(y[c] for c in ids)
        return tuple(ControlTransformIRV1(c,
            tuple((1.-w)*p+w*q for p,q in zip(x[c].translation,y[c].translation)),
            _slerp(x[c].rotation_quat_wxyz,y[c].rotation_quat_wxyz,w),
            tuple((1.-w)*p+w*q for p,q in zip(x[c].scale,y[c].scale))) for c in ids)

    keys={cid:[] for cid in ids}
    for t in times:
        for s in blend(t):
            q=np.asarray(s.rotation_quat_wxyz)
            rows=keys[s.canonical_control_id]
            if rows and q@np.asarray(rows[-1].rotation_quat_wxyz)<0:q=-q
            rows.append(ControlMotionKeyProposalIRV1(t,translation=s.translation,
                rotation_quat_wxyz=tuple(map(float,q)),scale=s.scale))
    proposal=seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1(
        proposal_clip_id=request["clip_id"],display_name=request["display_name"],
        intent="DERIVED_CONTROL_CROSSFADE",duration_seconds=duration,loop=False,
        tracks=tuple(ControlMotionTrackProposalIRV1("BLEND:"+cid,cid,tuple(keys[cid])) for cid in ids),
        rig_lineage_hash=rig.rig_lineage_hash,control_program_hash=rig.control_program_hash,
        mechanics_lineage_hash=mechanics.mechanics_lineage_hash))
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics))
    prepared=prepare_control_motion_v2(motion,rig=rig,mechanics=mechanics)
    probes=sorted(set(times)|{(a+b)*.5 for a,b in zip(times,times[1:])})
    max_p=0.;max_r=0.;max_key_p=0.;max_key_r=0.
    key_times=set(times)
    alignment_error=0.
    if root_id is not None:
        left_entry=solve_control_pose_v1(rig,tuple(sample_left(0.).values()),prepared_articulation=graph)
        right_entry=solve_control_pose_v1(rig,tuple(aligned_right(sample_right(0.)).values()),prepared_articulation=graph)
        jid=rig.deform_root_joint_ids[0]
        le={j.canonical_joint_id:j for j in left_entry.joints}
        re={j.canonical_joint_id:j for j in right_entry.joints}
        alignment_error=float(np.linalg.norm(np.asarray(le[jid].solved_P)-re[jid].solved_P))
        if not math.isfinite(alignment_error) or alignment_error>1e-7:
            fail("ROOT_ALIGNMENT_ENTRY_REPLAY_DRIFT")
        alignment_report["entry_root_position_error"]=alignment_error
        if rigid_alignment:
            if not np.allclose(le[jid].rotation_basis,re[jid].rotation_basis,rtol=0.,atol=1e-7):
                fail("ROOT_ALIGNMENT_ENTRY_ROTATION_DRIFT")
            pivot_left=np.asarray(le[jid].solved_P)
            raw_entry=solve_control_pose_v1(rig,tuple(sample_right(0.).values()),prepared_articulation=graph)
            pivot_right=np.asarray(next(j.solved_P for j in raw_entry.joints if j.canonical_joint_id==jid))
    max_alignment_drift=0.
    for t in probes:
        if root_id is not None:
            raw=sample_right(t)
            original=solve_control_pose_v1(rig,tuple(raw.values()),prepared_articulation=graph)
            shifted=solve_control_pose_v1(rig,tuple(aligned_right(raw).values()),prepared_articulation=graph)
            for x,y in zip(original.joints,shifted.joints):
                expected_p=(pivot_left+root_rotation@(np.asarray(x.solved_P)-pivot_right)
                    if rigid_alignment else np.asarray(x.solved_P)+root_offset)
                expected_r=root_rotation@np.asarray(x.rotation_basis) if rigid_alignment else x.rotation_basis
                drift=float(np.linalg.norm(expected_p-y.solved_P))
                if (x.canonical_joint_id!=y.canonical_joint_id or not math.isfinite(drift)
                    or drift>1e-7 or not np.allclose(expected_r,y.rotation_basis,rtol=0.,atol=1e-7)
                    or not np.allclose(x.scale,y.scale,rtol=0.,atol=1e-8)):
                    fail("ROOT_ALIGNMENT_RIGID_REPLAY_DRIFT")
                max_alignment_drift=max(max_alignment_drift,drift)
        ideal=solve_control_pose_v1(rig,blend(t),prepared_articulation=graph)
        replay=solve_control_pose_v1(rig,sample_control_transforms_v2(motion,rig=rig,
            mechanics=mechanics,time_seconds=t,prepared=prepared),prepared_articulation=graph)
        if tuple(j.canonical_joint_id for j in ideal.joints)!=tuple(j.canonical_joint_id for j in replay.joints):
            fail("REPLAY_JOINT_DOMAIN_DRIFT")
        for x,y in zip(ideal.joints,replay.joints):
            p=float(np.linalg.norm(np.asarray(x.solved_P)-y.solved_P))
            r=float(np.max(np.abs(np.asarray(x.rotation_basis)-y.rotation_basis)))
            if not math.isfinite(p) or not math.isfinite(r):fail("NONFINITE_REPLAY")
            max_p=max(max_p,p);max_r=max(max_r,r)
            if t in key_times:max_key_p=max(max_key_p,p);max_key_r=max(max_key_r,r)
            if p>ptol or r>rtol or (t in key_times and (p>1e-7 or r>1e-7)):
                fail("SAMPLED_BLEND_REPLAY_TOLERANCE")
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "left_motion_lineage_hash":left.motion_lineage_hash,"right_motion_lineage_hash":right.motion_lineage_hash,
        "maximum_sampled_position_error":max_p,"maximum_sampled_rotation_matrix_error":max_r,
        "maximum_authored_key_position_error":max_key_p,"maximum_authored_key_rotation_matrix_error":max_key_r,
        "sample_count":len(times),"replay_probe_count":len(probes),
        "continuous_time_equivalence_proven":False,"contact_preservation_proven":False,
        "root_alignment_performed":root_id is not None,"source_visual_parity_proven":False}
    if alignment_report is not None:
        alignment_report["maximum_sampled_rigid_translation_drift" if not rigid_alignment else "maximum_sampled_rigid_transform_position_drift"]=max_alignment_drift
        report["root_alignment_report"]=alignment_report
    # First seal the ordinary crossfade. Its receipt describes the baseline,
    # not the contact-corrected clip. Do not reuse its replay error as a
    # claim that the corrected trajectory equals the uncorrected blend.
    if phase_report is not None:report["phase_map_report"]=phase_report
    report["report_sha256"]=content_sha256(report)
    proposal=seal_control_motion_proposal_v1(replace(proposal,metadata={"crossfade_report":report}))
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics))
    if "contact_correction" not in request:
        return proposal,motion
    from .motion_contact_root_correction_v1 import (
        POLICY as ROOT_POLICY,correct_planted_anchor_root_v1,
    )
    from .motion_contact_fk_ik_v1 import (
        POLICY as FK_POLICY,correct_planted_anchor_fk_ik_v1,
    )
    config=request["contact_correction"]
    if (not isinstance(config,Mapping) or config.get("policy") not in (ROOT_POLICY,FK_POLICY)):
        fail("CONTACT_CORRECTION_POLICY_DOMAIN")
    operator=correct_planted_anchor_root_v1 if config["policy"]==ROOT_POLICY else correct_planted_anchor_fk_ik_v1
    baseline=motion
    corrected=operator(proposal,rig=rig,mechanics=mechanics,request=config)
    final=mint_canonical_motion_v2(qualify_control_motion_v1(corrected,rig=rig,mechanics=mechanics))
    bp=prepare_control_motion_v2(baseline,rig=rig,mechanics=mechanics)
    fp=prepare_control_motion_v2(final,rig=rig,mechanics=mechanics)
    # Preserve exact transition boundary poses and controls. A correction
    # that demands a different entry or exit is not a valid drop-in blend.
    max_boundary_p=0.;max_boundary_r=0.;max_boundary_control_t=0.;max_boundary_control_r=0.
    max_corrected_p=0.;max_corrected_r=0.
    for t in probes:
        before=sample_control_transforms_v2(baseline,rig=rig,mechanics=mechanics,time_seconds=t,prepared=bp)
        after=sample_control_transforms_v2(final,rig=rig,mechanics=mechanics,time_seconds=t,prepared=fp)
        x=solve_control_pose_v1(rig,before,prepared_articulation=graph)
        y=solve_control_pose_v1(rig,after,prepared_articulation=graph)
        if tuple(j.canonical_joint_id for j in x.joints)!=tuple(j.canonical_joint_id for j in y.joints):
            fail("CONTACT_REPLAY_JOINT_DOMAIN_DRIFT")
        boundary=t==0. or t==duration
        for j,k in zip(x.joints,y.joints):
            p=float(np.linalg.norm(np.asarray(j.solved_P)-k.solved_P))
            r=float(np.max(np.abs(np.asarray(j.rotation_basis)-k.rotation_basis)))
            if not math.isfinite(p) or not math.isfinite(r) or not np.allclose(j.scale,k.scale,rtol=0.,atol=1e-8):
                fail("CONTACT_REPLAY_NONFINITE_OR_SCALE_DRIFT")
            max_corrected_p=max(max_corrected_p,p);max_corrected_r=max(max_corrected_r,r)
            if boundary:
                max_boundary_p=max(max_boundary_p,p);max_boundary_r=max(max_boundary_r,r)
        if boundary:
            xs={s.canonical_control_id:s for s in before};ys={s.canonical_control_id:s for s in after}
            for cid in sorted(set(xs)|set(ys)):
                u=xs.get(cid,ControlTransformIRV1(cid));v=ys.get(cid,ControlTransformIRV1(cid))
                max_boundary_control_t=max(max_boundary_control_t,float(np.linalg.norm(
                    np.asarray(u.translation)-v.translation)))
                max_boundary_control_r=max(max_boundary_control_r,float(
                    (rot(u.rotation_quat_wxyz).inv()*rot(v.rotation_quat_wxyz)).magnitude()))
                if not np.allclose(u.scale,v.scale,rtol=0.,atol=1e-8):
                    fail("CONTACT_TRANSITION_BOUNDARY_DRIFT")
    if max(max_boundary_p,max_boundary_r,max_boundary_control_t,max_boundary_control_r)>1e-7:
        fail("CONTACT_TRANSITION_BOUNDARY_DRIFT")
    key="contact_root_correction_report" if config["policy"]==ROOT_POLICY else "contact_fk_ik_report"
    contact_report=corrected.metadata[key]
    receipt={"policy":"EXPLICIT_CONTACT_CORRECTED_CROSSFADE_V1",
        "baseline_crossfade_report_sha256":report["report_sha256"],
        "baseline_motion_lineage_hash":baseline.motion_lineage_hash,
        "contact_correction_report_sha256":contact_report["report_sha256"],
        "maximum_sampled_contact_error_after":contact_report["maximum_sampled_contact_error_after"],
        "maximum_boundary_position_drift":max_boundary_p,
        "maximum_boundary_rotation_matrix_drift":max_boundary_r,
        "maximum_boundary_control_translation_drift":max_boundary_control_t,
        "maximum_boundary_control_rotation_drift_rad":max_boundary_control_r,
        "maximum_sampled_position_change_from_baseline":max_corrected_p,
        "maximum_sampled_rotation_matrix_change_from_baseline":max_corrected_r,
        "explicit_contact_sampled_pass":True,"source_contacts_automatically_inherited":False,
        "continuous_contact_proven":False,"boundary_derivative_proven":False}
    receipt["report_sha256"]=content_sha256(receipt)
    corrected=seal_control_motion_proposal_v1(replace(corrected,metadata={
        **corrected.metadata,"contact_crossfade_report":receipt}))
    final=mint_canonical_motion_v2(qualify_control_motion_v1(corrected,rig=rig,mechanics=mechanics))
    return corrected,final
