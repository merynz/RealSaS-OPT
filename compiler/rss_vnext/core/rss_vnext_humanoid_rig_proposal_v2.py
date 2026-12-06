from __future__ import annotations

"""Independent Compiler court for dynamically role-addressed humanoid rigs.

JOINT.pointer_a is the physical tree parent; JOINT.pointer_b is either -1
(an ordinary/helper/auxiliary deform joint) or a unique anatomical role index.
A semantic role parent is an *ancestor* relation, not a physical direct edge.
This admits shoulder -> arbitrary twist/helper joints -> elbow without any
Compiler reparenting. Every index is checked against persisted CAS events.

This proposal is not automatically a source-authoritative rig, binding,
attachment, rigid control, or release-qualified puppet.
"""

from collections.abc import Mapping, Sequence
import math
from typing import Any

from compiler.realsas_compiler_core.types import QualificationError

SCHEMA = "BUSTED.HumanoidRigCandidateEvidence.v2"
AUTHORITY = "LEARNED_HUMANOID_ROLE_GRAPH_CANDIDATE_NOT_SOURCE_PROOF"
FIELDS = frozenset((
    "schema", "authority", "body_template_sha256",
    "body_role_joint_indices", "body_role_template_parents",
    "body_joint_indices", "body_joint_count", "joint_count",
    "taxonomy_sha256", "joint_category_logits",
    "artist_requested_categories", "source_semantic_authority",
    "attachment_physics_authority",
))


def _deny(code: str):
    raise QualificationError("BUSTED_HUMANOID_ROLE_GRAPH_" + code)


def _sha(v: object) -> bool:
    return (
        type(v) is str and len(v) == 64
        and all(c in "0123456789abcdef" for c in v)
    )


def derive_body_role_coverage_v2(
    control_events: Sequence[Mapping[str, Any]],
    role_parents: Sequence[int], *, allow_forest: bool=False,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Derive role-to-joint address and all intermediate BODY joint paths.

    Repeated role assignments, disconnected body paths and reversed role
    ancestry are violations, not repaired graph edges.
    """
    if (
        not isinstance(control_events, (tuple,list))
        or not isinstance(role_parents, (tuple,list))
        or not role_parents or len(role_parents)>256
        or any(type(p) is not int or p< -1 or p>=i
               or (i==0 and p!=-1) or (i>0 and p<0)
               for i,p in enumerate(role_parents))
    ):
        _deny("ROLE_TEMPLATE_DOMAIN")
    joints=[event for event in control_events
            if isinstance(event,Mapping) and event.get("kind")==2]
    if not joints:
        _deny("NO_JOINTS")
    parents=tuple(e.get("pointer_a") for e in joints)
    if type(allow_forest) is not bool or any(type(p) is not int or p < -1 or p>=i
           or (i==0 and p!=-1) or (i>0 and p<0 and not allow_forest)
           for i,p in enumerate(parents)):
        _deny("PHYSICAL_JOINT_TREE_INVALID")
    role_to_joint=[-1]*len(role_parents)
    for joint_index,event in enumerate(joints):
        role=event.get("pointer_b",-1)
        if type(role) is not int or role< -1 or role>=len(role_parents):
            _deny("JOINT_ROLE_INDEX_DOMAIN")
        if role>=0:
            if role_to_joint[role]>=0:
                _deny("DUPLICATE_ANATOMICAL_ROLE")
            role_to_joint[role]=joint_index
    if role_to_joint[0]<0:
        _deny("ROOT_PELVIS_ROLE_NOT_GROUNDED")

    def ancestors(j:int)->set[int]:
        out=set()
        while j>=0:
            if j in out:
                _deny("JOINT_PARENT_CYCLE")
            out.add(j)
            j=parents[j]
        return out

    body=set()
    for role,joint in enumerate(role_to_joint):
        if joint<0:
            continue
        path=ancestors(joint)
        body.update(path)
        # Role ancestry is a condition on physical descendants even if
        # the body contains additional twist joints along that span.
        parent=role_parents[role]
        while parent>=0:
            other=role_to_joint[parent]
            if other>=0 and other not in path:
                _deny("ANATOMICAL_ROLE_ANCESTRY_VIOLATION")
            parent=role_parents[parent]
    return tuple(role_to_joint),tuple(sorted(body))


def validate_humanoid_rig_proposal_v2(
    proposal: Mapping[str, Any], *,
    control_events: Sequence[Mapping[str, Any]],
    expected_template_sha256: str | None = None,
    expected_taxonomy_sha256: str | None = None,
    allowed_auxiliary_labels: Sequence[str] | None = None,
    expected_role_parents: Sequence[int] | None = None,
    allow_forest: bool=False,
) -> dict[str, Any]:
    if (
        not isinstance(proposal, Mapping)
        or set(proposal)!=FIELDS
        or proposal.get("schema")!=SCHEMA
        or proposal.get("authority")!=AUTHORITY
        or not _sha(proposal.get("body_template_sha256"))
        or proposal.get("source_semantic_authority") is not False
        or proposal.get("attachment_physics_authority") is not False
    ):
        _deny("SCHEMA_AUTHORITY")
    if expected_template_sha256 is not None and (
        proposal["body_template_sha256"]!=expected_template_sha256
    ):
        _deny("CHECKPOINT_BODY_TEMPLATE_DRIFT")
    taxonomy=proposal["taxonomy_sha256"]
    if taxonomy!="" and not _sha(taxonomy):
        _deny("TAXONOMY_SHA_DOMAIN")
    if expected_taxonomy_sha256 is not None and (
        taxonomy!=expected_taxonomy_sha256
    ):
        _deny("CHECKPOINT_TAXONOMY_DRIFT")
    roles=proposal["body_role_template_parents"]
    if expected_role_parents is not None and (
        not isinstance(roles,(list,tuple)) or tuple(roles)!=tuple(expected_role_parents)
    ):
        _deny("CHECKPOINT_ROLE_PARENT_GRAPH_DRIFT")
    expected_roles,expected_body=derive_body_role_coverage_v2(
        control_events,roles,allow_forest=allow_forest,
    )
    joint_count=sum(isinstance(x,Mapping) and x.get("kind")==2
                    for x in control_events)
    provided_roles=proposal["body_role_joint_indices"]
    provided_body=proposal["body_joint_indices"]
    if (
        type(provided_roles) not in (tuple,list)
        or tuple(provided_roles)!=expected_roles
        or type(provided_body) not in (tuple,list)
        or tuple(provided_body)!=expected_body
        or type(proposal["body_joint_count"]) is not int
        or proposal["body_joint_count"]!=len(expected_body)
        or type(proposal["joint_count"]) is not int
        or proposal["joint_count"]!=joint_count
    ):
        _deny("BODY_ROLE_ADDRESS_REPLAY_DRIFT")
    logits=proposal["joint_category_logits"]
    asked=proposal["artist_requested_categories"]
    if logits is None:
        if taxonomy or asked not in (None,[]):
            _deny("ABSENT_CATEGORY_EVIDENCE")
        cat_count=0
    else:
        if (
            not _sha(taxonomy)
            or type(logits) not in (tuple,list)
            or len(logits)!=joint_count
            or not all(type(row) in (tuple,list) and
                       2<=len(row)<=65 for row in logits)
        ):
            _deny("JOINT_CATEGORY_LOGITS_ABI")
        cat_count=len(logits[0])-1
        if any(len(row)!=cat_count+1 or any(
                type(x) not in (int,float) or not math.isfinite(x)
                for x in row) for row in logits):
            _deny("JOINT_CATEGORY_LOGITS_NONFINITE")
    if asked is not None and (
        type(asked) not in (tuple,list)
        or any(type(x) is not str or not x for x in asked)
        or len(asked)!=len(set(asked))
        or logits is None
    ):
        _deny("ARTIST_CATEGORY_REQUEST_ABI")
    if allowed_auxiliary_labels is not None and asked is not None and (
        not set(asked).issubset(allowed_auxiliary_labels)
    ):
        _deny("UNTRAINED_REQUESTED_CATEGORY")
    return {
        "schema":SCHEMA,
        "body_role_count":len(expected_roles),
        "body_role_joint_indices":expected_roles,
        "body_joint_indices":expected_body,
        "body_joint_count":len(expected_body),
        "joint_count":joint_count,
        "category_count":cat_count,
        "source_qualified":False,
        "product_admitted":False,
    }


def validate_native_v8_deform_graph_v1(control_events,*,model_config):
    """Independent checkpoint-owned forest/primary-role court.

    Callers supply the trusted reconstruction config, not a candidate
    boolean. The native V8 route does not consume two-view proposal metadata.
    Return exact causal parent/root addresses, not a repaired skeleton.
    """
    if model_config.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8":
        _deny("NATIVE_V8_POLICY_REQUIRED")
    axis=model_config.axis_config()
    if getattr(axis,"allow_deform_forest",False) is not True:
        _deny("NATIVE_V8_FOREST_CONFIG_REQUIRED")
    joints=[e for e in control_events if isinstance(e,Mapping) and e.get("kind")==2]
    parents=tuple(e.get("pointer_a") for e in joints)
    if not parents or any(type(p) is not int or not -1<=p<i for i,p in enumerate(parents)):
        _deny("PHYSICAL_JOINT_TREE_INVALID")
    roles=model_config.humanoid_body_template_parents
    if roles:
        if model_config.axis_body_role_policy!="ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
            _deny("NATIVE_V8_DYNAMIC_ROLE_POLICY_REQUIRED")
        role_map,body=derive_body_role_coverage_v2(control_events,roles,allow_forest=True)
    else:
        if any(type(e.get("pointer_b",-1)) is not int or e.get("pointer_b",-1)!=-1 for e in joints):
            _deny("NATIVE_V8_UNCONFIGURED_ROLE")
        role_map=body=()
    return dict(parents=parents,root_indices=tuple(i for i,p in enumerate(parents) if p==-1),
        body_role_joint_indices=role_map,body_joint_indices=body)


__all__ = (
    "SCHEMA", "AUTHORITY", "FIELDS", "derive_body_role_coverage_v2",
    "validate_humanoid_rig_proposal_v2","validate_native_v8_deform_graph_v1",
)
