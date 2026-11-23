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


__all__=["SCHEMA","qualify_canonical_component_surface_topology_v1"]
