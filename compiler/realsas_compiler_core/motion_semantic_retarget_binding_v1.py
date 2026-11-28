from __future__ import annotations

"""Resolve an explicit source anatomical-role annotation against AXIS roles.

This is correspondence automation, not a source semantic classifier. The
target role map is a learned candidate, not verified anatomy. Unmapped
helpers remain in the exact target graph; no control or joint is invented.
"""

from collections.abc import Mapping
from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .hashing import content_sha256
from .types import QualificationError

POLICY="EXPLICIT_SOURCE_TO_AXIS_ANATOMICAL_ROLE_V1"


def _fail(code):
    raise QualificationError("MOTION_SEMANTIC_RETARGET_"+code)


def _roles(value):
    if not isinstance(value,Mapping) or not value or len(value)>256:
        _fail("ROLE_DOMAIN")
    result={}
    for role,jid in value.items():
        if (type(role) is not str or not role.isascii() or not role.isdecimal()
            or len(role)>3 or str(int(role))!=role or not 0<=int(role)<256
            or type(jid) is not str or not jid):
            _fail("ROLE_DOMAIN")
        result[role]=jid
    if len(set(result.values()))!=len(result):
        _fail("AMBIGUOUS_ROLE_ADDRESS")
    return result


def resolve_semantic_retarget_binding_v1(*,rig:CanonicalRigIRV2,
                                        source_payload:Mapping,request:Mapping):
    if (not isinstance(rig,CanonicalRigIRV2) or not isinstance(source_payload,Mapping)
        or not isinstance(request,Mapping) or set(request)!={
            "policy","source_role_joint_ids","required_roles"}
        or request["policy"]!=POLICY):
        _fail("REQUEST_DOMAIN")
    source_roles=_roles(request["source_role_joint_ids"])
    target_roles=_roles(rig.metadata.get("predicted_anatomical_role_joint_ids_unqualified"))
    required=request["required_roles"]
    if (not isinstance(required,(list,tuple)) or not required
        or any(type(x) is not str for x in required)
        or len(set(required))!=len(required)):
        _fail("REQUIRED_ROLE_DOMAIN")
    if not set(required)<=source_roles.keys() or not set(required)<=target_roles.keys():
        _fail("REQUIRED_ROLE_MISSING")
    source_rows=source_payload.get("source_skeleton")
    if not isinstance(source_rows,(tuple,list)) or not source_rows:
        _fail("SOURCE_TREE_DOMAIN")
    source_parents={}
    for row in source_rows:
        if not isinstance(row,Mapping):
            _fail("SOURCE_TREE_DOMAIN")
        sid=row.get("source_joint_id")
        parent=row.get("parent_source_joint_id")
        if (type(sid) is not str or not sid or sid in source_parents
            or (parent is not None and (type(parent) is not str or not parent))):
            _fail("SOURCE_TREE_DOMAIN")
        source_parents[sid]=parent
    target_parents={j.canonical_joint_id:j.parent_canonical_joint_id for j in rig.joints}
    if len(target_parents)!=len(rig.joints):
        _fail("TARGET_TREE_DOMAIN")
    def ancestry(parents):
        if any(p is not None and p not in parents for p in parents.values()):
            _fail("TREE_PARENT_UNKNOWN")
        result={}
        for jid in parents:
            seen=set()
            cur=parents[jid]
            while cur is not None:
                if cur==jid or cur in seen:
                    _fail("TREE_CYCLE")
                seen.add(cur);cur=parents[cur]
            result[jid]=seen
        return result
    sa=ancestry(source_parents);ta=ancestry(target_parents)
    if not set(source_roles.values())<=source_parents.keys() or not set(target_roles.values())<=target_parents.keys():
        _fail("ROLE_ADDRESS_UNKNOWN")
    controls={}
    for c in rig.controls:
        if c.control_kind in ("ROOT","FK") and len(c.target_canonical_joint_ids)==1:
            controls.setdefault(c.target_canonical_joint_ids[0],[]).append(c.canonical_control_id)
    # Only requested roles are mapped. Do not silently animate an optional
    # role just because both candidate maps contain it.
    selected=sorted(required,key=int)
    target_to_source={target_roles[r]:source_roles[r] for r in selected}
    target_to_control={}
    for tid,sid in target_to_source.items():
        matches=controls.get(tid,[])
        if len(matches)!=1:
            _fail("EXACT_CONTROL_MISSING_OR_AMBIGUOUS")
        if (target_parents[tid] is None)!=(source_parents[sid] is None):
            _fail("ROOT_ROLE_MISMATCH")
        target_to_control[tid]=matches[0]
    if len(set(target_to_control.values()))!=len(target_to_control):
        _fail("CONTROL_ADDRESS_REUSED")
    # Preserve both ancestry and branch independence among mapped anchors.
    # Additional target/source helpers may exist between any two anchors.
    for a,sa_id in target_to_source.items():
        for b,sb_id in target_to_source.items():
            if (a in ta[b])!=(sa_id in sa[sb_id]):
                _fail("ROLE_ANCESTRY_MISMATCH")
    report={
        "schema":"RealSaS.SemanticRetargetBindingReport.v1",
        "policy":POLICY,
        "rig_lineage_hash":rig.rig_lineage_hash,
        "source_clip_content_sha256":content_sha256(dict(source_payload)),
        "request_content_sha256":content_sha256(dict(request)),
        "mapped_roles":selected,
        "target_joint_to_source":target_to_source,
        "target_joint_to_control":target_to_control,
        "unmapped_target_joint_ids":sorted(set(target_parents)-target_to_source.keys()),
        "unmapped_source_joint_ids":sorted(set(source_parents)-set(target_to_source.values())),
        "source_role_annotation_independently_verified":False,
        "target_anatomy_independently_verified":False,
        "auxiliary_motion_synthesized":False,
        "controls_synthesized":False,
    }
    report["report_sha256"]=content_sha256(report)
    return report
