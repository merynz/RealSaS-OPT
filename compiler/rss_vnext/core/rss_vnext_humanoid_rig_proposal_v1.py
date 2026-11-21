from __future__ import annotations

"""Immutable humanoid rigging proposal crossing neural -> Compiler CAS.

A proposal is a learned hypothesis, never source semantic truth, body-
compatibility proof, attachment parent, XPBD material or ProductRevision.
The exact AXIS JOINT event order, classifier taxonomy, artist request and
template digest MUST survive serialization without copying from teachers.

Model-consumer binding checks the exact checkpoint's taxonomy/template.
Legacy evidence without these fields remains read-only and non-admitting.
"""

import math
from typing import Any, Mapping, Sequence

from compiler.realsas_compiler_core.types import QualificationError


SCHEMA="BUSTED.HumanoidRigCandidateEvidence.v1"
AUTHORITY="LEARNED_HUMANOID_RIG_CATEGORY_PROPOSAL_ONLY"
FIELDS={
    "schema","authority","body_template_sha256",
    "body_joint_count","body_template_parents",
    "joint_count","taxonomy_sha256",
    "joint_category_logits","artist_requested_categories",
    "source_semantic_authority","attachment_physics_authority",
}


def _deny(code:str):
    raise QualificationError("BUSTED_HUMANOID_RIG_"+code)


def _sha(v):
    return type(v) is str and len(v)==64 and all(
        x in "0123456789abcdef" for x in v
    )


def validate_humanoid_rig_proposal_v1(
    proposal: Mapping[str,Any], *, control_events: Sequence[Mapping],
    expected_template_sha256: str | None = None,
    expected_taxonomy_sha256: str | None = None,
    allowed_auxiliary_labels: Sequence[str] | None = None,
) -> dict:
    if (
        not isinstance(proposal,Mapping)
        or set(proposal)!=FIELDS
        or proposal["schema"]!=SCHEMA
        or proposal["authority"]!=AUTHORITY
        or proposal["source_semantic_authority"] is not False
        or proposal["attachment_physics_authority"] is not False
        or not _sha(proposal["body_template_sha256"])
    ):
        _deny("SCHEMA_AUTHORITY_OR_TEMPLATE")
    joint_events=[
        x for x in control_events
        if isinstance(x,Mapping) and x.get("kind")==2
    ]
    count=proposal["joint_count"]
    body_count=proposal["body_joint_count"]
    parents=proposal["body_template_parents"]
    if (
        type(count) is not int or count<1 or count!=len(joint_events)
        or type(body_count) is not int or not 1<=body_count<=count
        or type(parents) not in (list,tuple) or len(parents)!=body_count
        or any(type(p) is not int or p< -1 or p>=i
               or (i==0 and p!=-1) or (i>0 and p<0)
               for i,p in enumerate(parents))
        or tuple(x.get("pointer_a") for x in joint_events[:body_count])
           !=tuple(parents)
    ):
        _deny("BODY_AND_JOINT_ORDER_DRIFT")
    taxonomy=proposal["taxonomy_sha256"]
    if taxonomy!="" and not _sha(taxonomy):
        _deny("TAXONOMY_SHA_INVALID")
    logits=proposal["joint_category_logits"]
    if logits is None:
        if taxonomy or proposal["artist_requested_categories"] not in (None,[]):
            _deny("ABSENT_CATEGORY_CONTRADICTION")
        categories=0
    else:
        if (
            not _sha(taxonomy)
            or type(logits) not in (list,tuple)
            or len(logits)!=count
            or any(type(row) not in (list,tuple)
                   or not 2<=len(row)<=65
                   for row in logits)
        ):
            _deny("JOINT_CATEGORY_LOGITS_SHAPE")
        categories=len(logits[0])-1
        if any(len(row)!=categories+1 or any(
            type(x) not in (int,float) or not math.isfinite(x)
            for x in row
        ) for row in logits):
            _deny("JOINT_CATEGORY_VALUES")
    asked=proposal["artist_requested_categories"]
    if asked is not None and (
        type(asked) not in (list,tuple)
        or len(asked)!=len(set(asked))
        or any(type(label) is not str or not label for label in asked)
        or logits is None
    ):
        _deny("ARTIST_REQUEST_FIELD_INVALID")
    if expected_template_sha256 is not None and (
        proposal["body_template_sha256"]!=expected_template_sha256
    ):
        _deny("CHECKPOINT_BODY_TEMPLATE_DRIFT")
    if expected_taxonomy_sha256 is not None and (
        taxonomy!=expected_taxonomy_sha256
    ):
        _deny("CHECKPOINT_CLASS_VOCABULARY_DRIFT")
    if allowed_auxiliary_labels is not None and (
        asked is not None and not set(asked).issubset(
            set(allowed_auxiliary_labels)
        )
    ):
        _deny("ARTIST_REQUEST_UNTRAINED_CATEGORY")
    return {
        "schema":SCHEMA,
        "body_joint_count":body_count,
        "joint_count":count,
        "category_count":categories,
        "requested_auxiliary_count":0 if asked is None else len(asked),
        "authority":AUTHORITY,
        "source_qualified":False,
        "product_admitted":False,
    }


__all__=[
    "SCHEMA","AUTHORITY",
    "validate_humanoid_rig_proposal_v1",
]
