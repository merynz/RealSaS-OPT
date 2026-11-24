from __future__ import annotations

"""Independent exact canonical skin -> component x causal PART influence.

No source annotation, attachment host, physical material or one-to-one
component ownership is inferred. The receipt measures the deployed
weights after hard FSQ replay, including shared/unclaimed joint residual.
"""
from collections.abc import Mapping,Sequence
import math
from typing import Any

from .canonical_mesh_ir_v1 import CanonicalMeshIR
from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .canonical_skin_ir_v2 import CanonicalSkinIRV2,validate_canonical_skin_domain_v2
from .hashing import content_sha256
from .types import QualificationError


def _deny(code:str):
    raise QualificationError("BUSTED_COMPONENT_PART_SKIN_"+code)


def canonical_component_part_skin_evidence_v1(
    *,mesh:CanonicalMeshIR,rig:CanonicalRigIRV2,skin:CanonicalSkinIRV2,
    control_events:Sequence[Mapping[str,Any]],
)->dict[str,Any]:
    if (
        not isinstance(mesh,CanonicalMeshIR)
        or not isinstance(rig,CanonicalRigIRV2)
        or not isinstance(skin,CanonicalSkinIRV2)
        or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.deform_structure_hash!=rig.deform_structure_hash
        or not isinstance(control_events,(list,tuple))
        or any(not isinstance(e,Mapping) for e in control_events)
    ):
        _deny("PARENT_DOMAIN")
    validate_canonical_skin_domain_v2(skin)
    joint_ids=[j.canonical_joint_id for j in rig.joints]
    index={jid:i for i,jid in enumerate(joint_ids)}
    if not index or len(index)!=len(joint_ids):
        _deny("JOINT_IDENTITY")
    parents=[]
    for i,j in enumerate(rig.joints):
        p=-1 if j.parent_canonical_joint_id is None else index.get(j.parent_canonical_joint_id,-2)
        if p>=i or (i==0 and p!=-1) or (i>0 and p<0):
            _deny("JOINT_TREE")
        parents.append(p)
    raw_joints=[e for e in control_events if e.get("kind")==2]
    if len(raw_joints)!=len(parents) or any(
        type(e.get("pointer_a")) is not int or e["pointer_a"]!=p
        for e,p in zip(raw_joints,parents)
    ):
        _deny("CAUSAL_JOINT_REPLAY_DRIFT")
    # Independently replay the same causal PART grammar, preserving
    # unknown-chain identities and shared-root ambiguity.
    members=[set() for _ in joint_ids]
    parts={}
    for ordinal,e in enumerate(x for x in control_events if x.get("kind")==9):
        a,b,p=e.get("pointer_a"),e.get("pointer_b"),e.get("pointer_c",-1)
        if (
            any(type(x) is not int for x in (a,b,p))
            or not 0<=a<len(parents) or not 0<=b<len(parents)
            or p< -1 or p>len(parts)
        ):
            _deny("CHAIN_ADDRESS")
        path=set()
        current=b
        while current>=0:
            path.add(current)
            if current==a:
                break
            current=parents[current]
        else:
            _deny("CHAIN_NONANCESTRAL")
        if p>=0:
            if p in parts and not parts[p].intersection(path):
                _deny("PART_DISCONNECTED")
            parts.setdefault(p,set()).update(path)
        tag=("PART",p) if p>=0 else ("UNKNOWN",ordinal)
        for j in path:
            members[j].add(tag)
    owner={}
    for jid,ms in zip(joint_ids,members):
        tag=next(iter(ms)) if len(ms)==1 else None
        owner[jid]=tag[1] if tag is not None and tag[0]=="PART" else None
    vertices={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    rows={row.canonical_mesh_vertex_id:row for row in skin.rows}
    if len(vertices)!=len(mesh.vertices) or set(vertices)!=set(rows):
        _deny("VERTEX_IDENTITY")
    area=dict.fromkeys(vertices,0.)
    for face in mesh.faces:
        if len(face)!=3 or len(set(face))!=3 or any(v not in vertices for v in face):
            _deny("FACE_ADDRESS")
        a,b,c=(vertices[v] for v in face)
        if len({v.component_id for v in (a,b,c)})!=1:
            _deny("CROSS_COMPONENT_FACE")
        x=tuple(q-p for p,q in zip(a.P,b.P))
        y=tuple(q-p for p,q in zip(a.P,c.P))
        cross=(x[1]*y[2]-x[2]*y[1],x[2]*y[0]-x[0]*y[2],x[0]*y[1]-x[1]*y[0])
        measure=.5*math.hypot(*cross)
        if not math.isfinite(measure) or measure<=0:
            _deny("DEGENERATE_FACE")
        for vid in face:
            area[vid]+=measure/3.
    by_component={}
    for vid,v in vertices.items():
        cid=v.component_id
        if not cid or area[vid]<=0:
            _deny("COMPONENT_AREA_SUPPORT")
        aggregate=by_component.setdefault(cid,{"area":0.,"parts":{},"residual":0.})
        aggregate["area"]+=area[vid]
        for jid,weight in rows[vid].influences:
            if jid not in owner:
                _deny("SKIN_JOINT_ADDRESS")
            part=owner[jid]
            mass=area[vid]*weight
            if part is None:
                aggregate["residual"]+=mass
            else:
                aggregate["parts"][part]=aggregate["parts"].get(part,0.)+mass
    output=[]
    for cid,row in sorted(by_component.items()):
        mass=[{"part_id":p,"mass":value/row["area"]}
              for p,value in sorted(row["parts"].items()) if value>0.]
        residual=row["residual"]/row["area"]
        if abs(math.fsum(m["mass"] for m in mass)+residual-1.)>1.e-6:
            _deny("COMPONENT_SIMPLEX")
        output.append({
            "canonical_component_id":cid,"surface_area":row["area"],
            "part_mass":mass,"residual_mass":residual,
        })
    result={
        "schema":"BUSTED.CanonicalComponentPartSkinEvidence.v1",
        "authority":"REPLAYED_CANONICAL_SKIN_INFLUENCE_NOT_OWNERSHIP",
        "mesh_lineage_hash":mesh.mesh_lineage_hash,
        "rig_lineage_hash":rig.rig_lineage_hash,
        "skin_lineage_hash":skin.skin_lineage_hash,
        "causal_events_sha256":content_sha256(control_events),
        "declared_part_count":len(parts),
        "components":output,
        "source_semantic_authority":False,
        "component_ownership_qualified":False,
        "attachment_qualified":False,
        "physics_qualified":False,
    }
    result["evidence_sha256"]=content_sha256(result)
    return result
