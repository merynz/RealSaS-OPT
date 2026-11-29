from __future__ import annotations

"""Explicit source contact hypothesis -> target contact correction binding.

Never transport the absolute source anchor into target world space. Sample
the actual baseline target pose at the selected interval's entry; use that
position as the planted target. Approval identifies exact hashed evidence
and specific interval indices. Existing correction operators retain their
full qualification and replay gates.
"""
from collections.abc import Mapping
from dataclasses import replace
import math

from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_ir_v1 import qualify_control_motion_v1,seal_control_motion_proposal_v1
from .control_motion_runtime_v2 import sample_control_transforms_v2
from .mechanics_control_solver_v1 import solve_control_pose_v1,prepare_articulation_graph_v1
from .motion_contact_root_correction_v1 import POLICY as ROOT_POLICY,correct_planted_anchor_root_v1
from .motion_contact_fk_ik_v1 import POLICY as FK_POLICY,correct_planted_anchor_fk_ik_v1
from .motion_source_contact_evidence_v1 import POLICY as EVIDENCE_POLICY
from .hashing import content_sha256
from .types import QualificationError

POLICY="APPROVED_SOURCE_INTERVAL_TARGET_ENTRY_ANCHOR_V1"


def bind_source_contact_candidates_v1(proposal,*,rig,mechanics,request,target_to_source):
    def fail(code):
        raise QualificationError("MOTION_SOURCE_CONTACT_BINDING_"+code)
    if (not isinstance(request,Mapping) or set(request)!={"policy","source_contact_report_sha256",
            "selected_interval_indices","correction"} or request["policy"]!=POLICY):
        fail("REQUEST_DOMAIN")
    base=qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics)
    evidence=proposal.metadata.get("source_contact_evidence_report")
    if (not isinstance(evidence,Mapping) or evidence.get("policy")!=EVIDENCE_POLICY
        or evidence.get("report_sha256")!=request["source_contact_report_sha256"]
        or evidence.get("report_sha256")!=content_sha256({k:v for k,v in evidence.items() if k!="report_sha256"})
        or evidence.get("source_clip_content_sha256")!=proposal.metadata.get("source_clip_content_sha256")
        or evidence.get("source_contact_truth_qualified") is not False
        or evidence.get("target_contact_activated") is not False):
        fail("EVIDENCE_HASH_OR_LINEAGE_DRIFT")
    if "contact_root_correction_report" in proposal.metadata or "contact_fk_ik_report" in proposal.metadata:
        fail("BASE_ALREADY_CORRECTED")
    rows=evidence.get("candidate_intervals")
    indices=request["selected_interval_indices"]
    if (not isinstance(rows,(tuple,list)) or not isinstance(indices,(tuple,list))
        or not 1<=len(indices)<=16 or any(type(i) is not int or not 0<=i<len(rows) for i in indices)
        or len(set(indices))!=len(indices)):
        fail("INTERVAL_SELECTION_DOMAIN")
    correction=request["correction"]
    if (not isinstance(correction,Mapping) or "contacts" in correction
        or correction.get("policy") not in (ROOT_POLICY,FK_POLICY)):
        fail("CORRECTION_POLICY_DOMAIN")
    times={k.time_seconds for k in proposal.tracks[0].keys} if proposal.tracks else set()
    motion=replace(mint_canonical_motion_v2(base),loop=False)
    graph=prepare_articulation_graph_v1(rig)
    joints={j.canonical_joint_id for j in rig.joints}
    snapshots={};contacts=[];bindings=[]
    for i in sorted(indices):
        row=rows[i]
        if not isinstance(row,Mapping):fail("INTERVAL_ROW_DOMAIN")
        jid=row.get("target_joint_id");sid=row.get("source_joint_id")
        a=row.get("start_seconds");b=row.get("end_seconds")
        if (type(jid) is not str or jid not in joints or target_to_source.get(jid)!=sid
            or type(a) not in (int,float) or type(b) not in (int,float)
            or not math.isfinite(a) or not math.isfinite(b) or a not in times or b not in times or b<=a):
            fail("INTERVAL_ROW_DOMAIN")
        if a not in snapshots:
            states=sample_control_transforms_v2(motion,rig=rig,mechanics=mechanics,time_seconds=a)
            pose=solve_control_pose_v1(rig,states,prepared_articulation=graph)
            snapshots[a]={j.canonical_joint_id:j.solved_P for j in pose.joints}
        p=list(map(float,snapshots[a][jid]))
        if len(p)!=3 or not all(math.isfinite(x) for x in p):fail("TARGET_ANCHOR_INVALID")
        contacts.append({"joint_id":jid,"start_seconds":a,"end_seconds":b,"world_position":p})
        bindings.append({"source_interval_index":i,"source_joint_id":sid,
            "target_joint_id":jid,"start_seconds":a,"end_seconds":b,"target_world_position":p})
    resolved={**correction,"contacts":contacts}
    operator=correct_planted_anchor_root_v1 if correction["policy"]==ROOT_POLICY else correct_planted_anchor_fk_ik_v1
    candidate=operator(proposal,rig=rig,mechanics=mechanics,request=resolved)
    report={"policy":POLICY,"request_sha256":content_sha256(dict(request)),
        "source_contact_report_sha256":evidence["report_sha256"],
        "base_proposal_sha256":proposal.proposal_lineage_hash,
        "resolved_correction_request_sha256":content_sha256(resolved),
        "bindings":bindings,"correction_policy":correction["policy"],
        "target_anchor_authority":"BASELINE_TARGET_MECHANICS_AT_INTERVAL_ENTRY",
        "source_absolute_anchor_transferred":False,"target_plane_qualified":False,
        "source_contact_truth_qualified":False,"continuous_contact_proven":False}
    report["report_sha256"]=content_sha256(report)
    return seal_control_motion_proposal_v1(replace(candidate,metadata={
        **candidate.metadata,"source_contact_binding_report":report}))
