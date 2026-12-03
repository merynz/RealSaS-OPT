from __future__ import annotations

"""Canonical raw-address incidence and deployed sparse skin evidence.

No model checkpoint, proximity clustering, skin averaging, or component
welding. The relation originates in independently replayed neural evidence,
not observed source physics.
"""
import math
from .hashing import content_sha256
from .types import QualificationError

REPRESENTATIVE_KEY="material_incidence_representative_source_id"


def canonical_material_representatives_v1(mesh):
    """Canonical vertex -> canonical representative, or None if absent."""
    flags=[REPRESENTATIVE_KEY in v.metadata for v in mesh.vertices]
    if not any(flags):
        return None
    if not all(flags):
        raise QualificationError("CANONICAL_MATERIAL_INCIDENCE_PARTIAL_DOMAIN")
    by_source={v.source_candidate_vertex_id:v for v in mesh.vertices}
    if len(by_source)!=len(mesh.vertices):
        raise QualificationError("CANONICAL_MATERIAL_INCIDENCE_SOURCE_ID_DRIFT")
    out={}
    for v in mesh.vertices:
        key=v.metadata[REPRESENTATIVE_KEY]
        if not isinstance(key,str) or key not in by_source:
            raise QualificationError("CANONICAL_MATERIAL_INCIDENCE_REPRESENTATIVE_UNKNOWN")
        rep=by_source[key]
        if rep.metadata[REPRESENTATIVE_KEY]!=key:
            raise QualificationError("CANONICAL_MATERIAL_INCIDENCE_NOT_IDEMPOTENT")
        if tuple(v.P)!=tuple(rep.P):
            raise QualificationError("CANONICAL_MATERIAL_INCIDENCE_COMMON_REST_DRIFT")
        out[v.canonical_mesh_vertex_id]=rep.canonical_mesh_vertex_id
    # Full quotient fan was checked at archive replay. Recheck cheap
    # canonical address invariants without a learned-model dependency.
    seen=set()
    for f in mesh.faces:
        if any(v not in out for v in f):
            raise QualificationError("CANONICAL_MATERIAL_INCIDENCE_FACE_ADDRESS")
        ids=tuple(out[v] for v in f)
        key=tuple(sorted(ids))
        if len(ids)!=3 or len(set(ids))!=3 or key in seen:
            raise QualificationError("CANONICAL_MATERIAL_INCIDENCE_QUOTIENT_FACE_DRIFT")
        seen.add(key)
    return out


def canonical_material_seam_skin_evidence_v1(*,mesh,rig,skin):
    """Replay deployed sparse coefficients, not proposal or physical truth."""
    from .canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1,validate_canonical_mesh_domain_v1
    from .canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2,validate_canonical_skin_domain_v2
    if (mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh)
        or skin.skin_lineage_hash!=canonical_skin_lineage_hash_v2(skin)
        or rig.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or skin.deform_structure_hash!=rig.deform_structure_hash
        or skin.mesh_carrier_evidence_hash!=mesh.carrier_evidence_hash
        or skin.mesh_carrier_topology_hash!=mesh.carrier_topology_hash
        or skin.mesh_carrier_geometry_hash!=mesh.carrier_geometry_hash):
        raise QualificationError("CANONICAL_MATERIAL_SEAM_PARENT_DRIFT")
    validate_canonical_mesh_domain_v1(mesh)
    validate_canonical_skin_domain_v2(skin)
    relation=canonical_material_representatives_v1(mesh)
    if relation is None:
        return None
    vertices={v.canonical_mesh_vertex_id:v for v in mesh.vertices}
    rows={v.canonical_mesh_vertex_id:v for v in skin.rows}
    joints={j.canonical_joint_id for j in rig.joints}
    if not joints or len(joints)!=len(rig.joints) or set(rows)!=set(vertices):
        raise QualificationError("CANONICAL_MATERIAL_SEAM_ADDRESS_DRIFT")
    weights={}
    for vid,v in vertices.items():
        row=rows[vid]
        if row.source_carrier_vertex_id!=v.source_candidate_vertex_id:
            raise QualificationError("CANONICAL_MATERIAL_SEAM_CARRIER_ADDRESS_DRIFT")
        if any(j not in joints for j,_ in row.influences):
            raise QualificationError("CANONICAL_MATERIAL_SEAM_JOINT_ADDRESS_DRIFT")
        # Ignore explicit zero coefficients and row ordering, not actual
        # coefficient differences.
        weights[vid]={j:float(w) for j,w in row.influences if w!=0.}
    shared=set()
    unequal=set()
    max_l1=0.
    for vid,rep in relation.items():
        if vid==rep:
            continue
        shared.add(rep)
        a,b=weights[vid],weights[rep]
        if a!=b:
            unequal.add(rep)
        max_l1=max(max_l1,math.fsum(abs(a.get(j,0.)-b.get(j,0.))
                                   for j in sorted(a.keys()|b.keys())))
    result=dict(schema="BUSTED.CanonicalMaterialSeamSkinEvidence.v1",
        authority="REPLAYED_CANONICAL_SPARSE_SKIN_NOT_PHYSICS",
        mesh_lineage_hash=mesh.mesh_lineage_hash,
        deform_structure_hash=rig.deform_structure_hash,
        skin_lineage_hash=skin.skin_lineage_hash,
        incidence_relation_sha256=content_sha256(relation),
        raw_vertex_count=len(relation),quotient_vertex_count=len(set(relation.values())),
        shared_class_count=len(shared),unequal_skin_class_count=len(unequal),
        max_representative_skin_l1=max_l1,exact_common_rest=True,
        exact_shared_skin=not unequal,
        algebraic_lbs_identity_sufficient=bool(shared and not unequal),
        source_incidence_qualified=False,physics_qualified=False)
    result["evidence_sha256"]=content_sha256(result)
    return result


def canonical_material_pose_gap_v1(mesh,deformation,*,relation=None):
    """Measure final pose after optional secondary dynamics; never repair."""
    if relation is None:
        relation=canonical_material_representatives_v1(mesh)
    if relation is None:
        return None
    ids=deformation.canonical_mesh_vertex_ids
    if (deformation.mesh_lineage_hash!=mesh.mesh_lineage_hash
        or len(ids)!=len(relation) or len(set(ids))!=len(ids)
        or set(ids)!=set(relation) or len(deformation.positions)!=len(ids)):
        raise QualificationError("CANONICAL_MATERIAL_POSE_ADDRESS_DRIFT")
    xyz=dict(zip(ids,deformation.positions))
    if any(len(p)!=3 or any(not math.isfinite(float(x)) for x in p) for p in xyz.values()):
        raise QualificationError("CANONICAL_MATERIAL_POSE_NUMERIC_DRIFT")
    gaps={}
    for vid,rep in relation.items():
        if vid!=rep:
            gap=math.dist(xyz[vid],xyz[rep])
            gaps[rep]=max(gaps.get(rep,0.),gap)
    return dict(authority="MEASURED_FINAL_POSE_GAP_NOT_PHYSICS",
        shared_class_count=len(gaps),
        separated_class_count=sum(v>0. for v in gaps.values()),
        max_representative_pose_gap=max(gaps.values(),default=0.),
        exact_pose_agreement=bool(gaps and not any(gaps.values())),
        repair_performed=False,physics_qualified=False)
