from __future__ import annotations

"""One canonical M* -> persistent component OPEN/CLOSED topology court.

Only indexed face/edge connectivity establishes OPEN or CLOSED. It does not
invent semantic BODY/WING/CAPE, cloth thickness, material, source-native
object instance IDs, attachment sockets or mechanical control. Multiple
disconnected face islands sharing one component ID ABSTAIN: a component
cannot silently alias several separately editable instances.
"""

from collections import Counter, defaultdict
from hashlib import sha256
import json

from .canonical_mesh_ir_v1 import (
    CanonicalMeshIR, canonical_mesh_lineage_hash_v1,
    validate_canonical_mesh_domain_v1,
)
from .types import QualificationError

SCHEMA = "BUSTED.CanonicalComponentSurfaceTopology.v1"


def qualify_canonical_component_surface_topology_v1(
    mesh: CanonicalMeshIR,
) -> dict:
    if not isinstance(mesh, CanonicalMeshIR):
        raise QualificationError("CANONICAL_COMPONENT_MESH_REQUIRED")
    validate_canonical_mesh_domain_v1(mesh)
    if mesh.mesh_lineage_hash != canonical_mesh_lineage_hash_v1(mesh):
        raise QualificationError("CANONICAL_COMPONENT_MESH_LINEAGE_DRIFT")
    owner = {
        v.canonical_mesh_vertex_id: v.component_id
        for v in mesh.vertices
    }
    grouped: dict[str, list[tuple[str,str,str]]] = defaultdict(list)
    for face in mesh.faces:
        owners = {owner[k] for k in face}
        if len(owners) != 1:
            raise QualificationError("CANONICAL_COMPONENT_CROSS_COMPONENT_FACE")
        grouped[next(iter(owners))].append(face)
    if set(grouped) != set(owner.values()):
        raise QualificationError("CANONICAL_COMPONENT_ORPHAN_IDENTITY")
    items = []
    for cid, faces in sorted(grouped.items()):
        edges: Counter[tuple[str,str]] = Counter()
        adjacency = defaultdict(set)
        for f, face in enumerate(faces):
            for i,j in ((0,1),(1,2),(2,0)):
                a,b=face[i],face[j]
                edge=(a,b) if a<b else (b,a)
                if edges[edge]:
                    # The previous face sharing this edge must be connected,
                    # not a second island with an identical semantic label.
                    pass
                edges[edge]+=1
                adjacency[edge].add(f)
        if not edges or any(n>2 for n in edges.values()):
            raise QualificationError("CANONICAL_COMPONENT_NONMANIFOLD_EDGE")
        face_neighbors=[set() for _ in faces]
        for shared in adjacency.values():
            if len(shared)==2:
                a,b=tuple(shared)
                face_neighbors[a].add(b)
                face_neighbors[b].add(a)
        visited={0}
        frontier=[0]
        while frontier:
            i=frontier.pop()
            for j in face_neighbors[i]:
                if j not in visited:
                    visited.add(j)
                    frontier.append(j)
        if len(visited)!=len(faces):
            raise QualificationError("CANONICAL_COMPONENT_DISCONNECTED_INSTANCE_ALIAS")
        boundary=[edge for edge,n in edges.items() if n==1]
        degree=Counter()
        for a,b in boundary:
            degree[a]+=1
            degree[b]+=1
        if boundary and (
            len(boundary)<3
            or any(value!=2 for value in degree.values())
        ):
            raise QualificationError("CANONICAL_COMPONENT_OPEN_NONMANIFOLD_HEM")
        surface_kind="OPEN" if boundary else "CLOSED"
        if len(faces)==1 and surface_kind=="CLOSED":
            raise QualificationError("CANONICAL_COMPONENT_DEGENERATE_CLOSED")
        topology = {
            "component_id":cid,
            "surface_kind":surface_kind,
            "canonical_face_count":len(faces),
            "canonical_vertex_count":len(set(v for f in faces for v in f)),
            "boundary_edge_count":len(boundary),
            "boundary_vertex_count":len(degree),
            "source_semantic_category_qualified":False,
            "source_instance_identity_qualified":False,
            "material_thickness_or_cloth_qualified":False,
            "attachment_host_qualified":False,
            "component_split_or_merge_performed":False,
        }
        items.append(topology)
    report = {
        "schema":SCHEMA,
        "canonical_mesh_lineage_hash":mesh.mesh_lineage_hash,
        "component_count":len(items),
        "closed_component_count":sum(x["surface_kind"]=="CLOSED" for x in items),
        "open_component_count":sum(x["surface_kind"]=="OPEN" for x in items),
        "components":items,
        "identity_scope":"INDEXED_CANONICAL_M_COMPONENT_NOT_LEARNED_INSTANCE",
        "open_closed_authority":"CANONICAL_INDEXED_BOUNDARY_ONLY_NOT_SOURCE_SEMANTIC",
        "source_component_instance_truth_qualified":False,
        "editable_drawable_entity_generated":False,
        "product_revision_minted":False,
    }
    body=json.dumps(report,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    report["court_hash"]=sha256(body).hexdigest()
    return report



def measure_indexed_carrier_corner_topology_v1(faces, vertex_count):
    """Independent raw-index corner incidence court for static indexed LBS.

    Fan addresses are minimum flattened corner indices. Multiple fans can
    share one deformation vertex without sharing a sheet boundary. This is
    not an OPEN/CLOSED physical-component or source instance certificate.
    """
    if type(vertex_count) is not int or not 1 <= vertex_count <= 1_000_000:
        raise QualificationError("CANONICAL_INDEXED_CORNER_VERTEX_DOMAIN")
    if not 1 <= len(faces) <= 2_000_000:
        raise QualificationError("CANONICAL_INDEXED_CORNER_FACE_DOMAIN")
    parent=list(range(3*len(faces)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b:
            parent[max(a,b)]=min(a,b)
    edge_rows=defaultdict(list)
    seen=set()
    duplicate=0
    for i,face in enumerate(faces):
        if len(face)!=3 or len(set(face))!=3 or any(
                type(v) is not int or not 0<=v<vertex_count for v in face):
            raise QualificationError("CANONICAL_INDEXED_CORNER_FACE_ADDRESS")
        k=tuple(sorted(face))
        duplicate+=k in seen
        seen.add(k)
        for j in range(3):
            a,b=face[j],face[(j+1)%3]
            edge_rows[min(a,b),max(a,b)].append((a,b,3*i+j,3*i+(j+1)%3))
    ambiguous=0
    boundary=[]
    for rows in edge_rows.values():
        if len(rows)==1:
            boundary.append(rows[0])
        elif len(rows)==2 and rows[0][0]==rows[1][1]:
            a,b=rows
            union(a[2],b[3])
            union(a[3],b[2])
        else:
            ambiguous+=1
    fan_ids=tuple(root(i) for i in range(len(parent)))
    counts=[0]*vertex_count
    for i,f in enumerate(fan_ids):
        if i==f:
            counts[faces[i//3][i%3]]+=1
    # Boundary degree is meaningful at fan addresses, not XYZ or the
    # shared deformation vertex. Do not make a physical hem claim.
    degree=Counter()
    for _,_,a,b in boundary:
        degree[fan_ids[a]]+=1
        degree[fan_ids[b]]+=1
    summary=dict(vertex_count=vertex_count,face_count=len(faces),
        corner_fan_count=sum(counts),multi_fan_vertex_count=sum(c>1 for c in counts),
        extra_corner_fan_count=sum(max(c-1,0) for c in counts),
        isolated_vertex_count=counts.count(0),boundary_edge_count=len(boundary),
        ambiguous_edge_count=ambiguous,duplicate_unordered_face_count=duplicate)
    return dict(schema="BUSTED.CanonicalIndexedCarrierCornerTopology.v1",
        summary=summary,corner_fan_address_sha256=sha256(json.dumps(
            fan_ids,separators=(",",":")).encode()).hexdigest(),
        noncycle_boundary_fan_count=sum(n!=2 for n in degree.values()),
        raw_vertex_address_preserved=True,physical_hem_qualified=False,
        source_instance_identity_qualified=False)


def qualify_canonical_indexed_carrier_topology_v1(mesh):
    """Reopen canonical face order and check raw indexed carrier incidence."""
    validate_canonical_mesh_domain_v1(mesh)
    if mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh):
        raise QualificationError("CANONICAL_COMPONENT_MESH_LINEAGE_DRIFT")
    index={v.canonical_mesh_vertex_id:i for i,v in enumerate(mesh.vertices)}
    f=tuple(tuple(index[v] for v in face) for face in mesh.faces)
    report=measure_indexed_carrier_corner_topology_v1(f,len(index))
    summary=report["summary"]
    if any(summary[k] for k in ("isolated_vertex_count","ambiguous_edge_count",
                                "duplicate_unordered_face_count")):
        raise QualificationError("CANONICAL_INDEXED_CARRIER_TOPOLOGY_HOLD")
    if report["noncycle_boundary_fan_count"]:
        raise QualificationError("CANONICAL_INDEXED_CARRIER_BOUNDARY_FAN_HOLD")
    return report


__all__=["SCHEMA","qualify_canonical_component_surface_topology_v1",
         "measure_indexed_carrier_corner_topology_v1","qualify_canonical_indexed_carrier_topology_v1"]
