from __future__ import annotations

"""Typed model attention evidence, never anatomical ownership or attachment.

A PART can influence several components, or no source-qualified component.
Keep full absolute attention mass and an explicit uncalibrated candidate
address. Never interpret a high attention score as calibrated probability.
"""
from collections.abc import Mapping,Sequence
import math

from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.types import QualificationError

SCHEMA="BUSTED.AxisComponentPartGroundingProposal.v1"
AUTHORITY="NEURAL_CAUSAL_ATTENTION_NOT_OWNERSHIP"


def _reject(code):
    raise QualificationError("RSS_VNEXT_AXIS_COMPONENT_PART_"+code)


def _candidate(ids,values,total):
    if total<=1.e-8:
        return None
    best=max(values)
    matches=[i for i,w in zip(ids,values) if abs(w-best)<=1.e-8]
    # A unique majority among component keys is merely a candidate.
    return matches[0] if len(matches)==1 and best/total>.5 else None


def build_axis_component_part_proposal_v1(
    *,component_ids,part_ids,rows,component_keys_present,
):
    by_part={p:(mass,total) for p,mass,total in rows}
    records=[]
    for p in part_ids:
        mass,total=by_part.get(p,([0.]*len(component_ids),0.))
        records.append({
            "part_id":p,"component_attention_mass":mass,
            "component_total_attention":total,
            "candidate_component_id":_candidate(component_ids,mass,total),
        })
    return {
        "schema":SCHEMA,"authority":AUTHORITY,
        "component_ids":list(component_ids),
        "component_keys_present":component_keys_present,
        "part_proposals":records,
        "source_semantic_authority":False,
        "component_ownership_qualified":False,
        "attachment_qualified":False,
        "physics_qualified":False,
    }


def validate_axis_component_part_proposal_v1(
    proposal,*,component_ids,control_events,
):
    if (
        not isinstance(proposal,Mapping)
        or set(proposal)!={"schema","authority","component_ids",
            "component_keys_present","part_proposals","source_semantic_authority",
            "component_ownership_qualified","attachment_qualified","physics_qualified"}
        or proposal["schema"]!=SCHEMA or proposal["authority"]!=AUTHORITY
        or any(proposal[k] is not False for k in (
            "source_semantic_authority","component_ownership_qualified",
            "attachment_qualified","physics_qualified"))
        or type(proposal["component_keys_present"]) is not bool
        or not isinstance(component_ids,(tuple,list))
        or not component_ids
        or any(type(x) is not int or x<0 for x in component_ids)
        or not isinstance(control_events,(tuple,list))
        or any(not isinstance(x,Mapping) for x in control_events)
    ):
        _reject("DOMAIN")
    ids=sorted(set(component_ids))
    if proposal["component_ids"]!=ids or any(
        type(x) is not int for x in proposal["component_ids"]
    ):
        _reject("COMPONENT_ADDRESS")
    part_ids=set()
    for event in control_events:
        if event.get("kind")==9:
            p=event.get("pointer_c",-1)
            if type(p) is not int or p< -1 or p>len(part_ids):
                _reject("CAUSAL_PART_ADDRESS")
            if p>=0:
                part_ids.add(p)
    rows=proposal["part_proposals"]
    if not isinstance(rows,list) or len(rows)!=len(part_ids):
        _reject("PART_COVERAGE")
    for expected,row in zip(sorted(part_ids),rows):
        if (
            not isinstance(row,Mapping)
            or set(row)!={"part_id","component_attention_mass",
                        "component_total_attention","candidate_component_id"}
            or type(row["part_id"]) is not int or row["part_id"]!=expected
        ):
            _reject("PART_ADDRESS")
        masses=row["component_attention_mass"]
        total=row["component_total_attention"]
        if (
            not isinstance(masses,list) or len(masses)!=len(ids)
            or any(type(w) not in (int,float) or not math.isfinite(w)
                   or w<0 or w>1.00001 for w in masses)
            or type(total) not in (int,float) or not math.isfinite(total)
            or not 0<=total<=1.00001
            or abs(math.fsum(masses)-total)>1.e-5
            or (not proposal["component_keys_present"] and total!=0)
        ):
            _reject("ATTENTION_MASS")
        candidate=row["candidate_component_id"]
        if (
            (candidate is not None and type(candidate) is not int)
            or candidate!=_candidate(ids,masses,total)
        ):
            _reject("CANDIDATE_ADDRESS")
    return proposal


def bind_axis_component_part_proposal_v1(
    proposal,*,component_ids,control_events,canonical_mesh,source_vertex_ids,
):
    validate_axis_component_part_proposal_v1(
        proposal,component_ids=component_ids,control_events=control_events,
    )
    if (
        len(source_vertex_ids)!=len(component_ids)
        or len(set(source_vertex_ids))!=len(source_vertex_ids)
        or len(canonical_mesh.vertices)!=len(source_vertex_ids)
    ):
        _reject("CANONICAL_VERTEX_DOMAIN")
    by_source={v.source_candidate_vertex_id:v.component_id
               for v in canonical_mesh.vertices}
    if set(by_source)!=set(source_vertex_ids):
        _reject("CANONICAL_VERTEX_ADDRESS")
    mapping={}
    for sid,cid in zip(source_vertex_ids,component_ids):
        actual=by_source[sid]
        if not actual or mapping.setdefault(cid,actual)!=actual:
            _reject("CANONICAL_COMPONENT_SPLIT")
    if len(set(mapping.values()))!=len(mapping):
        _reject("CANONICAL_COMPONENT_MERGE")
    result={
        "schema":"BUSTED.CanonicalAxisComponentPartGrounding.v1",
        "authority":AUTHORITY,
        "mesh_lineage_hash":canonical_mesh.mesh_lineage_hash,
        "proposal_sha256":content_sha256(proposal),
        "component_address_map":[{"candidate_component_id":i,
            "canonical_component_id":mapping[i]} for i in sorted(mapping)],
        "part_proposals":[{
            **row,"candidate_canonical_component_id":(
                None if row["candidate_component_id"] is None
                else mapping[row["candidate_component_id"]]
            ),
        } for row in proposal["part_proposals"]],
        "component_ownership_qualified":False,
        "attachment_qualified":False,"physics_qualified":False,
    }
    result["evidence_sha256"]=content_sha256(result)
    return result
