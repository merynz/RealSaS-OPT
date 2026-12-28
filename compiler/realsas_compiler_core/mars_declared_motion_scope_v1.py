"""Opt-in measured scope gate over existing control motion and Mechanics owners.
No implicit use by product worker. A PASS is a numerical declaration court only.
No inferred controller, source/physical limits, attachment, or retarget quality.
"""
from __future__ import annotations
from collections.abc import Mapping
import math
import numpy as np

from .canonical_rig_ir_v2 import (
    CanonicalRigIRV2, canonical_rig_lineage_hash_v2,
    validate_canonical_rig_domain_v2, NATIVE_AFFINE_BIND_KEY_V2, canonical_rig_from_dict_v2,
)
from .canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1, canonical_mechanics_lineage_hash_v1
from .control_motion_ir_v1 import ControlMotionClipProposalIRV1, qualify_control_motion_v1
from .canonical_motion_ir_v2 import mint_canonical_motion_v2
from .control_motion_runtime_v2 import solve_motion_pose_v2
from .mechanics_declared_dof_court_v1 import measure_rigid_declared_dof_v1
from .humanoid_auxiliary_motion_coverage_v1 import qualify_humanoid_auxiliary_retarget_coverage_v1
from .rig_constraint_schema_v1 import validate_rig_constraint_operator_v1
from .hashing import content_sha256
from .types import QualificationError

SCHEMA = "BUSTED.MARS.DeclaredMotionScope.v1"
RECEIPT = "BUSTED.MARS.MeasuredDeclaredMotionScope.v1"
POLICY = "KEYS_INTERVAL_MIDPOINTS_LOOP_LEFT_LIMIT_RIGID_SCOPE_V1"
MAX_CONTROLS = 1024
MAX_SAMPLE_STATES = 257
MAX_JOINT_STATE_ROWS = 131072
# Fixed conservative tolerances for this candidate numeric court; no caller-selected loose gate.
POS_TOL = 2e-5
ROT_TOL = 2e-5
CONSTRAINT_TOL = 2e-5
_FIELDS = {
    "schema","policy","intent_id","rig_lineage_hash","control_program_hash",
    "mechanics_lineage_hash","proposal_lineage_hash","required_track_control_ids",
    "rest_local_control_ids","auxiliary_scope","scope_sha256",
}
_AUX_FIELDS = {"kind","required_actions","source_binding_sha256"}

def _need(ok,reason):
    if not ok:
        raise QualificationError("MARS_MOTION_SCOPE_"+reason)

def _ids(value,reason,allow_empty=True):
    _need(type(value) in (list,tuple) and len(value)<=MAX_CONTROLS
        and (allow_empty or bool(value))
        and all(type(v) is str and bool(v) for v in value)
        and len(set(value))==len(value),reason)
    return set(value)

def _aux_rows(value,rig,required):
    _need(type(value) in (list,tuple) and len(value)<=MAX_CONTROLS,"AUX_ACTION_ROWS")
    js={j.canonical_joint_id for j in rig.joints}
    cs={c.canonical_control_id:c for c in rig.controls}
    out={}
    for row in value:
        _need(type(row) is dict and set(row)=={"canonical_joint_id","canonical_control_id"},
              "AUX_ACTION_ROW")
        jid,cid=row["canonical_joint_id"],row["canonical_control_id"]
        _need(type(jid) is str and type(cid) is str and jid in js and cid in cs
              and jid not in out and cid not in out.values(),"AUX_ACTION_ADDRESS")
        c=cs[cid]
        _need(c.control_kind in ("ROOT","FK") and c.target_canonical_joint_ids==(jid,),
              "AUX_ACTION_NOT_EXACT_FK")
        _need(cid in required,"AUX_ACTION_TRACK_REQUIRED")
        out[jid]=cid
    return out

def declared_motion_scope_digest_v1(scope):
    _need(type(scope) is dict and set(scope)==_FIELDS,"REQUEST_FIELDS")
    try:return content_sha256({k:v for k,v in scope.items() if k!="scope_sha256"})
    except (TypeError,ValueError) as exc:raise QualificationError("MARS_MOTION_SCOPE_REQUEST_DIGEST_DOMAIN")from exc

def evaluate_mars_declared_motion_scope_v1(*, rig, mechanics, proposal, scope,
                                           source_payload=None, source_auxiliary_binding=None):
    """Validate explicit coverage and execute the existing numerical court.
    Scope is a caller declaration, not evidence physical/source policy is true.
    REST_LOCAL_CHANNEL means untracked identity in local control hierarchy,
    not an immobile world-space joint. No default changes or clip rewriting.
    Source-aux coverage is only accepted with exact existing retarget binding.
    """
    _need(type(rig) is CanonicalRigIRV2 and type(mechanics) is CanonicalMechanicsIRV1
          and type(proposal) is ControlMotionClipProposalIRV1,"PARENT_TYPES")
    _need(type(scope) is dict and set(scope)==_FIELDS and scope.get("schema")==SCHEMA
          and scope.get("policy")==POLICY and type(scope.get("intent_id")) is str
          and bool(scope["intent_id"]),"REQUEST_FIELDS")
    _need(scope["scope_sha256"]==declared_motion_scope_digest_v1(scope),"REQUEST_DIGEST")
    _need(rig.rig_lineage_hash==canonical_rig_lineage_hash_v2(rig)
          and mechanics.mechanics_lineage_hash==canonical_mechanics_lineage_hash_v1(mechanics)
          and mechanics.mesh_lineage_hash==rig.mesh_lineage_hash
          and mechanics.deform_structure_hash==rig.deform_structure_hash
          and tuple(mechanics.constraint_schedule)==tuple(c.canonical_constraint_id for c in rig.constraints),
          "PARENT_DIGEST")
    _need(scope["rig_lineage_hash"]==rig.rig_lineage_hash
          and scope["control_program_hash"]==rig.control_program_hash
          and scope["mechanics_lineage_hash"]==mechanics.mechanics_lineage_hash
          and scope["proposal_lineage_hash"]==proposal.proposal_lineage_hash,"PARENT_BINDING")
    _need(NATIVE_AFFINE_BIND_KEY_V2 not in rig.metadata,"NATIVE_AFFINE_UNSUPPORTED")
    _need(1<=len(rig.controls)<=MAX_CONTROLS and 1<=len(rig.joints)<=MAX_CONTROLS,"RESOURCE_CONTROL_DOMAIN")
    validate_canonical_rig_domain_v2(rig)
    canonical_rig_from_dict_v2(rig.to_dict())
    _need(len(proposal.tracks)<=MAX_CONTROLS and all(1<=len(t.keys)<=MAX_SAMPLE_STATES for t in proposal.tracks)
          and sum(len(t.keys) for t in proposal.tracks)<=MAX_JOINT_STATE_ROWS,"RESOURCE_TRACK_DOMAIN")
    qualified=qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics)
    required=_ids(scope["required_track_control_ids"],"REQUIRED_CONTROL_DOMAIN")
    rest=_ids(scope["rest_local_control_ids"],"REST_CONTROL_DOMAIN")
    actual={c.canonical_control_id for c in rig.controls}
    _need(not (required&rest) and required|rest==actual,"CONTROL_SCOPE_NOT_PARTITION")
    tracks={t.canonical_control_id:t for t in proposal.tracks}
    _need(set(tracks)==required,"TRACK_ACCOUNTING")
    # Require each requested track to enter the existing direct/constraint solver
    # graph, directly or via a consumed control descendant. No invented action.
    c_by={c.canonical_control_id:c for c in rig.controls}
    consumed={c.canonical_control_id for c in rig.controls if c.control_kind in ("GLOBAL","ROOT","FK","SOCKET_CONTROL")
              and c.target_canonical_joint_ids}
    chain_by={c.canonical_chain_id:c for c in rig.chains}
    for q in rig.constraints:
        validate_rig_constraint_operator_v1(operator_id=q.operator_id,
            input_control_count=len(q.input_canonical_control_ids),
            output_joint_count=len(q.output_canonical_joint_ids),
            has_chain=q.canonical_chain_id is not None,parameters=q.parameters)
        # Match existing solver's configured influence. Inactive operators do not
        # account for a requested action solely linked to them. No displacement
        # minimum: a legitimate constant track can still be explicitly tracked.
        weight=1. if q.operator_id=="COPY_TRANSFORM" else min(max(float(q.parameters.get("p0",1.)),0.),1.)
        if weight<=0.:continue
        if q.operator_id=="IK":
            chain=chain_by.get(q.canonical_chain_id)
            _need(chain is not None and len(chain.canonical_joint_ids)>=2,"IK_CHAIN_DOMAIN")
            consumed.add(q.input_canonical_control_ids[0])
            # Existing _apply_pole is a no-op on a two-point chain or nonpositive
            # configured pole weight. Pose-specific degeneracy is not inferred.
            if (len(q.input_canonical_control_ids)>1 and len(chain.canonical_joint_ids)>=3
                and float(q.parameters.get("p1",1.))>0.):
                consumed.add(q.input_canonical_control_ids[1])
        else:consumed.update(q.input_canonical_control_ids)
    for cid in tuple(consumed):
        while c_by[cid].parent_canonical_control_id is not None:
            cid=c_by[cid].parent_canonical_control_id;consumed.add(cid)
    _need(required.issubset(consumed),"UNCONSUMED_CONTROL_TRACK")
    for c,t in tracks.items():
        _need(t.keys[0].time_seconds==0. and t.keys[-1].time_seconds==proposal.duration_seconds,
              "TRACK_INTERVAL_INCOMPLETE")
        for key in t.keys:
            _need(np.allclose(key.scale,1.,rtol=0,atol=1e-8),"NONUNIT_SCALE_UNSUPPORTED")
    aux=scope["auxiliary_scope"]
    _need(type(aux) is dict and set(aux)==_AUX_FIELDS and aux["kind"] in (
        "NONE_REQUESTED_NO_EXISTENCE_CLAIM","DECLARED_EXACT_CONTROLLER_ACTIONS",
        "EXPLICIT_SOURCE_AUXILIARY_RETARGET"),"AUX_SCOPE")
    declared=_aux_rows(aux["required_actions"],rig,required)
    aux_receipt=None
    if aux["kind"]=="NONE_REQUESTED_NO_EXISTENCE_CLAIM":
        _need(not declared and aux["source_binding_sha256"] is None and source_payload is None and source_auxiliary_binding is None,"AUX_NONE_SCOPE")
    elif aux["kind"]=="DECLARED_EXACT_CONTROLLER_ACTIONS":
        _need(bool(declared) and aux["source_binding_sha256"] is None and source_payload is None and source_auxiliary_binding is None,"AUX_DECLARED_SCOPE")
    else:
        _need(bool(declared) and isinstance(source_payload,Mapping)
              and type(source_auxiliary_binding) is dict
              and set(source_auxiliary_binding)=={
                  "target_joint_to_source","target_joint_to_control","object_rotation",
                  "target_body_scale","part_bindings","required_categories"},"AUX_SOURCE_BINDING")
        b=source_auxiliary_binding;sm=b["target_joint_to_source"];cm=b["target_joint_to_control"]
        _need(type(sm)is dict and type(cm)is dict and aux["source_binding_sha256"]==content_sha256(b),"AUX_SOURCE_BINDING_DIGEST")
        _need(proposal.metadata.get("retarget_operator")=="SOURCE_REST_FRAME_TO_EXPLICIT_FK_CONTROL_V1"
              and proposal.metadata.get("source_clip_content_sha256")==content_sha256(dict(source_payload))
              and proposal.metadata.get("correspondence_content_sha256")==content_sha256({
                "target_joint_to_source":dict(sm),"target_joint_to_control":dict(cm),
                "object_rotation":np.asarray(b["object_rotation"]).tolist(),
                "target_body_scale":b["target_body_scale"]}),"AUX_SOURCE_CLIP_PROVENANCE")
        aux_receipt=qualify_humanoid_auxiliary_retarget_coverage_v1(rig=rig,source_payload=source_payload,
            target_joint_to_source=sm,target_joint_to_control=cm,
            part_bindings=b["part_bindings"],required_categories=b["required_categories"])
        owners={r["canonical_joint_id"]:r["canonical_control_id"]for r in aux_receipt["retarget_controls"]}
        _need(owners==declared,"AUX_SOURCE_SCOPE_DIFFERS")
        # All correspondence-mapped actions, not just auxiliaries, must be explicitly
        # present and tied to actual source track metadata. No duplicate or source swap.
        _need(set(cm.values()).issubset(required),"AUX_SOURCE_MAPPED_TRACK_MISSING")
        for jid,cid in cm.items():
            _need(tracks[cid].metadata.get("explicit_source_joint_id")==sm[jid],"AUX_SOURCE_TRACK_ADDRESS_DRIFT")
    # Deterministic bounded lattice: all supplied key times + each adjacent midpoint.
    # No truncation or optimization; no guarantee between samples.
    keys={0.,float(proposal.duration_seconds)}
    for t in proposal.tracks:
        keys.update(float(k.time_seconds)for k in t.keys)
        _need(2*len(keys)-1<=MAX_SAMPLE_STATES,"RESOURCE_SAMPLE_DOMAIN")
    times=sorted(keys);times=sorted(set(times)|{(a+b)/2 for a,b in zip(times,times[1:])}
                                   |({float(np.nextafter(proposal.duration_seconds,0.))} if proposal.loop else set()))
    _need(len(times)<=MAX_SAMPLE_STATES and len(times)*len(rig.joints)<=MAX_JOINT_STATE_ROWS,"RESOURCE_SAMPLE_DOMAIN")
    motion=mint_canonical_motion_v2(qualified)
    tested=[];worst_res=0.
    for t in times:
        pose=solve_motion_pose_v2(motion,rig=rig,mechanics=mechanics,time_seconds=t)
        court=measure_rigid_declared_dof_v1(rig,pose,position_tolerance=POS_TOL,rotation_tolerance=ROT_TOL)
        fail=[(row["joint_id"],row["status"])for row in court["rows"]if row["status"]!="PASS_DECLARED_CHART"]
        _need(court["status"]=="PASS_MEASURED_RIGID_DECLARED_DOF","MEASURED_DOF_HOLD:"+str(t)+":"+str(fail[:8]))
        constraint_ids=[k for k,_ in pose.constraint_residuals]
        _need(len(set(constraint_ids))==len(constraint_ids) and set(constraint_ids)=={
            c.canonical_constraint_id for c in rig.constraints},"CONSTRAINT_COVERAGE")
        r=[float(v)for _,v in pose.constraint_residuals]
        _need(all(math.isfinite(v) and 0<=v<=CONSTRAINT_TOL for v in r),"CONSTRAINT_RESIDUAL_HOLD")
        ev=pose.metadata.get("constraint_execution_evidence")
        _need(type(ev) in (list,tuple) and len(ev)==len(rig.constraints),"OPERATOR_EVIDENCE_COVERAGE")
        # Existing reference-program numerical operator postconditions, same bounds.
        for e in ev:
            _need(e["committed_position_error_world"]<=CONSTRAINT_TOL
                and e["committed_rotation_error_frobenius"]<=ROT_TOL
                and e["committed_scale_error"]<=ROT_TOL and e["aim_direction_defined"] is not False
                and (e["operator"]!="AIM"or e["weight"]<1. or(
                    e["aim_target_error_rad"]is not None and
                    2.*math.sqrt(2.)*math.sin(e["aim_target_error_rad"]/2.)<=ROT_TOL)),
                "OPERATOR_POSTCONDITION_HOLD")
        worst_res=max(worst_res,max(r,default=0.))
        tested.append({"time_seconds":t,"pose_sha256":content_sha256(pose.to_dict()),
            "measured_dof_sha256":content_sha256(court)})
    receipt={"schema":RECEIPT,"status":"PASS_MEASURED_DECLARED_SCOPE_NOT_MOTION_FIDELITY",
        "scope_sha256":scope["scope_sha256"],"rig_lineage_hash":rig.rig_lineage_hash,
        "control_program_hash":rig.control_program_hash,"mechanics_lineage_hash":mechanics.mechanics_lineage_hash,
        "proposal_lineage_hash":proposal.proposal_lineage_hash,"motion_lineage_hash":motion.motion_lineage_hash,
        "qualified_control_motion_sha256":qualified.qualification_hash,
        "required_track_control_count":len(required),"rest_local_control_count":len(rest),
        "requested_auxiliary_actions":declared,"source_auxiliary_binding_sha256":aux["source_binding_sha256"],"source_auxiliary_coverage":aux_receipt,
        "sample_policy":POLICY,"sampled_states":tested,"max_constraint_residual":worst_res,
        "all_control_channels_explicitly_accounted":True,
        "continuous_time_certified":False,"all_actor_auxiliaries_inferred_or_covered":False,
        "source_legal_dof_certified":False,"physical_limits_certified":False,
        "source_semantics_certified":False,"contact_or_release_certified":False,
        "retarget_fidelity_certified":False,"product_admission":False,
        "no_source_or_controls_synthesized":True}
    receipt["receipt_sha256"]=content_sha256(receipt)
    return receipt

__all__=["SCHEMA","POLICY","declared_motion_scope_digest_v1","evaluate_mars_declared_motion_scope_v1"]
