from __future__ import annotations

"""Compiler-side typed auxiliary class -> causal mechanical PART evidence.

The neural model proposes joint-category logits; AXIS independently emits
JOINT ancestry plus explicit CHAIN(start,end,part). This court refuses to
treat category logits by themselves as a real wing/cape rig. A requested
category is fulfilled only when an actual non-UNKNOWN part includes at
least one non-body joint and the model predicts the corresponding family.
This is a structural *candidate*, never attachment/physics/source authority.
"""

from collections.abc import Mapping,Sequence
from typing import Any
import math

from compiler.realsas_compiler_core.types import QualificationError

SCHEMA="BUSTED.HumanoidAuxiliaryCausalPartBinding.v1"
_AUTHORITY="PREDICTED_CATEGORY_ON_CAUSAL_PART_NOT_SOURCE_OR_PHYSICS"
_MIN_CATEGORY_CONFIDENCE=0.55


def _reject(code: str):
    raise QualificationError("BUSTED_HUMANOID_CHAIN_BINDING_"+code)


def _softmax(row):
    if not row or any(
        type(x) not in (float,int) or not math.isfinite(x) for x in row
    ):
        _reject("NONFINITE_LOGITS")
    shift=max(row)
    values=[math.exp(x-shift) for x in row]
    total=sum(values)
    return [x/total for x in values]


def qualify_humanoid_auxiliary_part_bindings_v1(
    *, proposal:Mapping[str,Any],control_events:Sequence[Mapping[str,Any]],
    taxonomy_labels:Sequence[str],taxonomy_kinds:Sequence[str],
    required_confidence:float=_MIN_CATEGORY_CONFIDENCE,
)->dict[str,Any]:
    if (
        not isinstance(proposal,Mapping)
        or not isinstance(control_events,(list,tuple))
        or not isinstance(taxonomy_labels,(list,tuple))
        or not isinstance(taxonomy_kinds,(list,tuple))
        or not taxonomy_labels
        or len(taxonomy_labels)!=len(taxonomy_kinds)
        or len(set(taxonomy_labels))!=len(taxonomy_labels)
        or not all(type(x) is str and x for x in taxonomy_labels)
        or not all(x in ("BODY","AUXILIARY") for x in taxonomy_kinds)
        or type(required_confidence) not in (float,int)
        or not 0.5<required_confidence<=1.
    ):
        _reject("INPUT_DOMAIN")
    joint_events=[x for x in control_events if x.get("kind")==2]
    chain_events=[x for x in control_events if x.get("kind")==9]
    body_count=proposal.get("body_joint_count")
    logits=proposal.get("joint_category_logits")
    asked=proposal.get("artist_requested_categories")
    if (
        type(body_count) is not int
        or not 1<=body_count<=len(joint_events)
        or not isinstance(logits,(list,tuple))
        or len(logits)!=len(joint_events)
        or any(not isinstance(row,(tuple,list)) or len(row)!=len(taxonomy_labels)+1
               for row in logits)
        or (asked is not None and
            (not isinstance(asked,(tuple,list)) or
             any(x not in taxonomy_labels or
                 taxonomy_kinds[taxonomy_labels.index(x)]!="AUXILIARY"
                 for x in asked)))
    ):
        _reject("PROPOSAL_JOINT_CATEGORY_ABI")
    if proposal.get("schema")=="BUSTED.HumanoidRigCandidateEvidence.v2":
        body_ids=proposal.get("body_joint_indices")
        if (
            type(body_ids) not in (tuple,list)
            or len(body_ids)!=body_count
            or any(type(i) is not int or i<0 or i>=len(joint_events)
                   for i in body_ids)
            or len(set(body_ids))!=len(body_ids)
        ):
            _reject("DYNAMIC_BODY_JOINT_ADDRESS_INVALID")
        body_joint_set=set(body_ids)
    else:
        body_joint_set=set(range(body_count))
    parents=[x.get("pointer_a") for x in joint_events]
    if any(type(p) is not int or p>=i or (i and p<0)
           or (not i and p!=-1) for i,p in enumerate(parents)):
        _reject("JOINT_ANCESTRY")
    by_part:dict[int,set[int]]={}
    membership=[set() for _ in parents]
    for ordinal,e in enumerate(chain_events):
        part=e.get("pointer_c",-1)
        start=e.get("pointer_a")
        end=e.get("pointer_b")
        if (type(part) is not int or part< -1 or type(start) is not int
            or type(end) is not int or not 0<=start<len(parents)
            or not 0<=end<len(parents)):
            _reject("CHAIN_POINTER_ABI")
        current=end
        path=set()
        while current>=0:
            path.add(current)
            if current==start:
                break
            current=parents[current]
        else:
            _reject("CHAIN_NONANCESTRAL")
        if part>=0:
            if part>len(by_part):
                _reject("NONCAUSAL_PART_ADDRESS")
            if part in by_part and not by_part[part].intersection(path):
                _reject("DISCONNECTED_PART_CHAIN")
            by_part.setdefault(part,set()).update(path)
        tag=("PART",part) if part>=0 else ("UNKNOWN_CHAIN",ordinal)
        for j in path:
            membership[j].add(tag)
    # An auxiliary joint emitted without ANY non-UNKNOWN PART cannot be
    # called a working humanoid attachment/appendage. A body-only humanoid
    # is valid with zero CHAIN events; a body+extra-joint rig is not.
    aux_joint_ids=set(range(len(joint_events)))-body_joint_set
    supported=set()
    for i in aux_joint_ids:
        tags=membership[i]
        if len(tags)>1:
            _reject("AMBIGUOUS_AUXILIARY_PART_OWNER_ABSTAIN")
        if len(tags)==1 and next(iter(tags))[0]=="PART":
            supported.add(i)
    if aux_joint_ids and not aux_joint_ids.issubset(supported):
        _reject("UNASSIGNED_AUXILIARY_JOINT_ABSTAIN")
    # Shared BODY roots are legitimate mechanical attachment ancestry;
    # a shared AUX joint is not a unique owner. Match neural PART decoder
    # and canonical skin residual semantics before category aggregation.
    aux_indices=tuple(i for i,k in enumerate(taxonomy_kinds) if k=="AUXILIARY")
    accepted=[]
    for part,members in sorted(by_part.items()):
        aux_members=sorted(i for i in members if i not in body_joint_set)
        if not aux_members:
            continue
        probs=[_softmax(logits[i]) for i in aux_members]
        averages=[
            sum(row[c] for row in probs)/len(probs)
            for c in range(len(taxonomy_labels)+1)
        ]
        chosen=max(aux_indices,key=lambda c:averages[c])
        confident=(
            averages[chosen]>=required_confidence
            and averages[chosen]>=averages[-1]
        )
        accepted.append({
            "part_id":part,
            "auxiliary_joint_indices":aux_members,
            "predicted_category":taxonomy_labels[chosen] if confident else None,
            "category_confidence":averages[chosen],
            "state":(
                "LEARNED_TYPED_AUXILIARY_PART_PROPOSAL"
                if confident else "ABSTAIN_UNCERTAIN_PART_CATEGORY"
            ),
        })
    found={p["predicted_category"] for p in accepted
           if p["predicted_category"] is not None}
    if asked is not None and not set(asked).issubset(found):
        _reject("REQUESTED_CATEGORY_CHAIN_NOT_GENERATED_ABSTAIN")
    return {
        "schema":SCHEMA,
        "authority":_AUTHORITY,
        "body_joint_count":body_count,
        "body_joint_indices":sorted(body_joint_set),
        "part_proposals":accepted,
        "requested_categories":[] if asked is None else list(asked),
        "requested_categories_supported":(
            True if asked is not None else None
        ),
        "source_semantic_authority":False,
        "attachment_qualified":False,
        "physics_qualified":False,
    }


__all__=[
    "SCHEMA","qualify_humanoid_auxiliary_part_bindings_v1",
]
