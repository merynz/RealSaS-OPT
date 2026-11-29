from __future__ import annotations

"""Explicit finite canonical control-space crossfade, with sampled pose court.

A new editable control proposal, not a modification of either source clip.
No automatic synchronization, foot-lock inheritance or rig retargeting.
"""
import math
from collections.abc import Mapping
from dataclasses import replace
import numpy as np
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
        or set(request)-required-{"root_alignment"} or request["policy"]!=POLICY):
        fail("REQUEST_DOMAIN")
    for k in ("clip_id","display_name"):
        if type(request[k]) is not str or not request[k].strip():fail("CLIP_ID_DOMAIN")
    for k in ("left_start_seconds","right_start_seconds","duration_seconds",
              "position_tolerance","rotation_matrix_tolerance"):
        if type(request[k]) not in (int,float) or not math.isfinite(request[k]):fail("SCALAR_DOMAIN")
    a=float(request["left_start_seconds"]);b=float(request["right_start_seconds"])
    duration=float(request["duration_seconds"]);ptol=float(request["position_tolerance"])
    rtol=float(request["rotation_matrix_tolerance"])
    if (not 0.<duration<=86400. or min(a,b)<0. or a+duration>left.duration_seconds
        or b+duration>right.duration_seconds or not 0.<ptol<=.1 or not 0.<rtol<=.1):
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
    ids=tuple(sorted(lc))
    graph=prepare_articulation_graph_v1(rig)
    root_id=None;root_offset=np.zeros(3);alignment_report=None
    def sample_left(t):
        return {s.canonical_control_id:s for s in sample_control_transforms_v2(
            left,rig=rig,mechanics=mechanics,time_seconds=a+t,prepared=lp)}
    def sample_right(t):
        return {s.canonical_control_id:s for s in sample_control_transforms_v2(
            right,rig=rig,mechanics=mechanics,time_seconds=b+t,prepared=rp)}
    if "root_alignment" in request:
        config=request["root_alignment"]
        if (not isinstance(config,Mapping) or set(config)!={"policy","root_control_id","maximum_offset"}
            or config["policy"]!="MATCH_ENTRY_ROOT_TRANSLATION_V1"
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
        root_offset=np.asarray(sample_left(0.)[root_id].translation)-sample_right(0.)[root_id].translation
        if not np.isfinite(root_offset).all() or np.linalg.norm(root_offset)>config["maximum_offset"]:
            fail("ROOT_ALIGNMENT_OFFSET_BOUND")
        alignment_report={"policy":config["policy"],"root_control_id":root_id,
            "translation_offset":root_offset.tolist(),"root_orientation_alignment_performed":False}
    def aligned_right(y):
        if root_id is None:return y
        out=dict(y)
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
    max_alignment_drift=0.
    for t in probes:
        if root_id is not None:
            raw=sample_right(t)
            original=solve_control_pose_v1(rig,tuple(raw.values()),prepared_articulation=graph)
            shifted=solve_control_pose_v1(rig,tuple(aligned_right(raw).values()),prepared_articulation=graph)
            for x,y in zip(original.joints,shifted.joints):
                drift=float(np.linalg.norm(np.asarray(x.solved_P)+root_offset-y.solved_P))
                if (x.canonical_joint_id!=y.canonical_joint_id or not math.isfinite(drift)
                    or drift>1e-7 or not np.allclose(x.rotation_basis,y.rotation_basis,rtol=0.,atol=1e-7)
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
        alignment_report["maximum_sampled_rigid_translation_drift"]=max_alignment_drift
        report["root_alignment_report"]=alignment_report
    report["report_sha256"]=content_sha256(report)
    proposal=seal_control_motion_proposal_v1(replace(proposal,metadata={"crossfade_report":report}))
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics))
    return proposal,motion
