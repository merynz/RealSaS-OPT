from __future__ import annotations

"""Candidate motion distribution over explicitly declared collinear FK helpers.

The input is an existing control-space retarget proposal. Factor its anchor
rotation in the *actual Mechanics control basis*, not a guessed joint frame.
Preserve every solved position and all non-helper joint rotations at keys and
midpoints, with independent active Mechanics replay. No rig or skin rewrite.
"""

from dataclasses import replace
from collections.abc import Mapping
import math
import numpy as np
from scipy.spatial.transform import Rotation

from .control_motion_ir_v1 import (
    ControlMotionKeyProposalIRV1, ControlMotionTrackProposalIRV1,
    qualify_control_motion_v1, seal_control_motion_proposal_v1,
)
from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_runtime_v2 import sample_control_transforms_v2
from .mechanics_control_solver_v1 import solve_control_pose_v1, control_world_transforms_v1
from .hashing import content_sha256
from .types import QualificationError

POLICY="COLLINEAR_FK_TWIST_DISTRIBUTION_V1"
MAX_JOINT_SAMPLES=1_000_000


def _fail(code):
    raise QualificationError("MOTION_CHAIN_TWIST_"+code)


def _quat_wxyz(rotation, previous=None):
    q=rotation.as_quat()
    q=np.r_[q[3],q[:3]]
    if previous is not None and float(q@np.asarray(previous))<0:q=-q
    return tuple(map(float,q))


def distribute_retarget_twist_v1(proposal, *, rig, mechanics, request):
    if (not isinstance(request,Mapping) or set(request)!={"policy","chains"}
        or request["policy"]!=POLICY or not isinstance(request["chains"],(list,tuple))
        or not 1<=len(request["chains"])<=64):
        _fail("REQUEST_DOMAIN")
    base=qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics)
    joints={j.canonical_joint_id:j for j in rig.joints}
    children={jid:[] for jid in joints}
    for j in rig.joints:
        if j.parent_canonical_joint_id is not None:
            if j.parent_canonical_joint_id not in joints:_fail("PARENT_UNKNOWN")
            children[j.parent_canonical_joint_id].append(j.canonical_joint_id)
    controls={}
    for c in rig.controls:
        if c.control_kind in ("ROOT","FK") and len(c.target_canonical_joint_ids)==1:
            controls.setdefault(c.target_canonical_joint_ids[0],[]).append(c)
    tracks={t.canonical_control_id:t for t in proposal.tracks}
    times=tuple(k.time_seconds for k in proposal.tracks[0].keys) if proposal.tracks else ()
    if (not times or any(tuple(k.time_seconds for k in t.keys)!=times for t in proposal.tracks)
        or (2*len(times)-1)*len(joints)>MAX_JOINT_SAMPLES):
        _fail("SAMPLE_GRID_OR_RESOURCE_BOUND")
    def ctl(jid):
        matches=controls.get(jid,[])
        if len(matches)!=1:_fail("EXACT_CONTROL_MISSING_OR_AMBIGUOUS")
        c=matches[0]
        if not np.allclose(c.rest_P,joints[jid].P,rtol=0.,atol=1.e-9):
            _fail("CONTROL_PIVOT_MISMATCH")
        return c
    specs=[]
    seen_helpers=set();seen_anchors=set()
    for row in request["chains"]:
        if not isinstance(row,Mapping) or set(row)!={"anchor_joint_id","helper_joint_ids","helper_weights"}:
            _fail("CHAIN_DOMAIN")
        anchor=row["anchor_joint_id"];helpers=row["helper_joint_ids"];weights=row["helper_weights"]
        if (type(anchor) is not str or anchor not in joints or anchor in seen_anchors
            or not isinstance(helpers,(tuple,list)) or not 1<=len(helpers)<=64
            or any(type(j) is not str or j not in joints or j==anchor for j in helpers)
            or len(set(helpers))!=len(helpers) or seen_helpers.intersection(helpers)
            or not isinstance(weights,(tuple,list)) or len(weights)!=len(helpers)
            or any(type(w) not in (float,int) or not math.isfinite(w) or w<=0 for w in weights)
            or sum(weights)>1.):
            _fail("CHAIN_DOMAIN")
        seen_anchors.add(anchor);seen_helpers.update(helpers)
        upstream=joints[helpers[0]].parent_canonical_joint_id
        if upstream is None:_fail("UPSTREAM_ANCHOR_REQUIRED")
        chain=(upstream,*helpers,anchor)
        for a,b in zip(chain,chain[1:]):
            if joints[b].parent_canonical_joint_id!=a:_fail("NONCONTIGUOUS_CHAIN")
        # Helpers may not move any off-chain branch as a side effect.
        for i,jid in enumerate(helpers):
            if children[jid]!=[chain[i+2]]:_fail("HELPER_BRANCH_UNSUPPORTED")
        cs=tuple(ctl(j) for j in chain)
        if any(b.parent_canonical_control_id!=a.canonical_control_id for a,b in zip(cs,cs[1:])):
            _fail("CONTROL_HIERARCHY_MISMATCH")
        if (cs[0].canonical_control_id not in tracks or cs[-1].canonical_control_id not in tracks
            or any(c.control_kind!="FK" or c.canonical_control_id in tracks for c in cs[1:-1])):
            _fail("HELPER_OR_ANCHOR_TRACK_DOMAIN")
        origin=np.asarray(joints[upstream].P,dtype=float)
        delta=np.asarray(joints[anchor].P,dtype=float)-origin
        length=float(np.linalg.norm(delta))
        if not math.isfinite(length) or length<=1.e-9:_fail("DEGENERATE_CHAIN")
        axis=delta/length;last=0.
        for j in helpers:
            p=np.asarray(joints[j].P,dtype=float)-origin
            along=float(p@axis)
            if not last<along<length or np.linalg.norm(p-axis*along)>1.e-8*length:
                _fail("NONCOLLINEAR_CHAIN")
            last=along
        specs.append((anchor,tuple(helpers),tuple(weights),cs,axis))
    if seen_helpers&seen_anchors:_fail("CHAIN_OWNERSHIP_COLLISION")

    updated=dict(tracks);helper_controls={}
    for anchor,helpers,weights,cs,axis in sorted(specs,key=lambda x:x[0]):
        track=tracks[cs[-1].canonical_control_id]
        angles=[]
        for key in track.keys:
            if not np.allclose(key.scale,(1.,1.,1.),rtol=0.,atol=1.e-10):
                _fail("ANIMATED_SCALE_UNSUPPORTED")
            q=np.asarray(key.rotation_quat_wxyz,dtype=float);q=q/np.linalg.norm(q)
            axial=float(q[1:]@axis)
            if math.hypot(float(q[0]),axial)<1.e-9:_fail("TWIST_SINGULARITY")
            angle=2.*math.atan2(axial,float(q[0]))
            angles.append(math.remainder(angle,2.*math.pi))
        angles=np.unwrap(angles)
        helper_keys=[[] for _ in helpers];end_keys=[]
        for key,angle in zip(track.keys,angles):
            for i,w in enumerate(weights):
                rot=Rotation.from_rotvec(axis*(angle*w))
                prev=helper_keys[i][-1].rotation_quat_wxyz if helper_keys[i] else None
                helper_keys[i].append(ControlMotionKeyProposalIRV1(
                    time_seconds=key.time_seconds,rotation_quat_wxyz=_quat_wxyz(rot,prev)))
            inverse=Rotation.from_rotvec(-axis*(angle*sum(weights)))
            q=key.rotation_quat_wxyz
            rot=inverse*Rotation.from_quat((q[1],q[2],q[3],q[0]))
            prev=end_keys[-1].rotation_quat_wxyz if end_keys else None
            end_keys.append(replace(key,rotation_quat_wxyz=_quat_wxyz(rot,prev),
                translation=tuple(map(float,inverse.apply(key.translation)))))
        updated[track.canonical_control_id]=replace(track,keys=tuple(end_keys))
        for j,c,keys in zip(helpers,cs[1:-1],helper_keys):
            helper_controls[j]=c.canonical_control_id
            updated[c.canonical_control_id]=ControlMotionTrackProposalIRV1(
                proposal_track_id="RETARGET_TWIST:"+j,canonical_control_id=c.canonical_control_id,
                keys=tuple(keys),metadata={"derived_twist_helper":True,"anchor_joint_id":anchor,
                    "source_auxiliary_track_present":False})
    candidate=seal_control_motion_proposal_v1(replace(proposal,
        tracks=tuple(updated[k] for k in sorted(updated))))
    # Disable wrapping solely for endpoint replay; the resulting clip retains
    # its original loop policy. This includes the actual final authored key.
    original=replace(mint_canonical_motion_v2(base),loop=False)
    distributed=replace(mint_canonical_motion_v2(
        qualify_control_motion_v1(candidate,rig=rig,mechanics=mechanics)),loop=False)
    probes=sorted(set(times)|{(a+b)*.5 for a,b in zip(times,times[1:])})
    points=np.asarray([j.P for j in rig.joints],dtype=float)
    pos_tol=1.e-7*max(1.,float(np.linalg.norm(np.ptp(points,axis=0))))
    pos_error=0.;rot_error=0.;helper_error=0.;helper_change=0.
    for t in probes:
        a=sample_control_transforms_v2(original,rig=rig,mechanics=mechanics,time_seconds=t)
        b=sample_control_transforms_v2(distributed,rig=rig,mechanics=mechanics,time_seconds=t)
        pa=solve_control_pose_v1(rig,a);pb=solve_control_pose_v1(rig,b)
        world=control_world_transforms_v1(rig,b)
        if len(pa.joints)!=len(pb.joints) or len(pa.constraint_residuals)!=len(pb.constraint_residuals):
            _fail("REPLAY_ADDRESS_DRIFT")
        for x,y in zip(pa.joints,pb.joints):
            if x.canonical_joint_id!=y.canonical_joint_id:_fail("REPLAY_ADDRESS_DRIFT")
            pos_error=max(pos_error,float(np.linalg.norm(np.asarray(x.solved_P)-y.solved_P)))
            if not np.allclose(x.scale,y.scale,rtol=0.,atol=1.e-8):_fail("REPLAY_SCALE_DRIFT")
            if x.canonical_joint_id not in helper_controls:
                rot_error=max(rot_error,float(np.max(np.abs(np.asarray(x.rotation_basis)-y.rotation_basis))))
            else:
                helper_error=max(helper_error,float(np.max(np.abs(np.asarray(y.rotation_basis)-
                    world[helper_controls[x.canonical_joint_id]][1]))))
                helper_change=max(helper_change,float(np.max(np.abs(np.asarray(x.rotation_basis)-y.rotation_basis))))
        for (ida,ra),(idb,rb) in zip(pa.constraint_residuals,pb.constraint_residuals):
            if ida!=idb or abs(ra-rb)>pos_tol:_fail("REPLAY_CONSTRAINT_DRIFT")
        if pos_error>pos_tol or rot_error>1.e-6 or helper_error>1.e-6:
            _fail("REPLAY_POSE_DRIFT")
    report={
        "policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "base_proposal_sha256":proposal.proposal_lineage_hash,
        "helper_joint_ids":sorted(helper_controls),"probe_count":len(probes),
        "maximum_joint_position_error":pos_error,
        "maximum_nonhelper_rotation_matrix_error":rot_error,
        "maximum_helper_control_rotation_error":helper_error,
        "maximum_helper_rotation_change":helper_change,
        "continuous_time_equivalence_proven":False,
        "source_motion_visual_parity_proven":False,
        "rig_or_skin_mutated":False,
    }
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(candidate,
        metadata={**candidate.metadata,"twist_distribution_report":report}))
