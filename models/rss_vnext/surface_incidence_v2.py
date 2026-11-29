"""Material-interface extraction address bridge (candidate only).

Keep every oriented face and raw vertex parent. Distinct interface pairs
and disconnected vertex fans do not share a mechanical vertex by default.
Region pairs describe the mesher's spatial partition, NOT anatomy, ownership,
attachment, or material truth. Unresolved junctions remain explicit HOLD.
No coordinate welding, face deletion, geometry repair, or source inputs.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
import torch
from torch import Tensor


@dataclass(frozen=True)
class SurfaceIncidenceV2:
    xyz: Tensor                       # [1,V,3], indexed chart candidate
    faces: Tensor                     # [F,3], original face order/winding
    parent_vertex: Tensor             # [V], raw extractor vertex address
    raw_face_region_pairs: Tensor      # [F,2], unchanged ordered labels
    vertex_component_ids: Tensor      # connected chart, NOT mechanical owner
    face_component_ids: Tensor
    unresolved_raw_edges: Tensor       # [K,2], multi-interface junction
    unresolved_raw_vertices: Tensor    # [L], split raw vertex addresses
    canonical_mesh_authority: bool = False
    mechanical_ownership_authority: bool = False


def split_interface_incidence_v2(*,xyz:Tensor,faces:Tensor,face_region_pairs:Tensor,
                                 max_faces:int=2_000_000)->SurfaceIncidenceV2:
    """Partition face corners into manifold fans by interface adjacency.

    Conservative: an edge with >2 incidences within one unordered pair, or
    inconsistent winding within that pair, is not automatically resolved.
    Different pairs at an edge are kept separate; all junction evidence is
    retained. Merely separating indices is NOT authorization for independent
    motion or an assertion that the physical surface is disconnected.
    """
    if (xyz.ndim!=3 or xyz.shape[0]!=1 or xyz.shape[-1]!=3
        or not xyz.is_floating_point() or not torch.isfinite(xyz).all()
        or faces.ndim!=2 or faces.shape[1]!=3 or faces.dtype!=torch.long
        or not len(faces) or type(max_faces) is not int or not 1<=len(faces)<=max_faces
        or faces.device!=xyz.device or faces.min()<0 or faces.max()>=xyz.shape[1]
        or face_region_pairs.shape!=(len(faces),2) or face_region_pairs.dtype!=torch.long
        or face_region_pairs.device!=faces.device or (face_region_pairs<0).any()
        or (face_region_pairs[:,0]==face_region_pairs[:,1]).any()):
        raise ValueError("INTERFACE_INCIDENCE_INPUT_OR_RESOURCE_HOLD")
    tri=xyz[0,faces].detach()
    area=torch.linalg.vector_norm(torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1),dim=-1)
    if not torch.isfinite(area).all() or (area<=0).any():
        raise ValueError("INTERFACE_INCIDENCE_DEGENERATE_FACE_HOLD")
    raw=faces.detach().cpu().tolist()
    pairs=[tuple(sorted(p)) for p in face_region_pairs.detach().cpu().tolist()]
    corners=list(range(3*len(raw)))
    face_parent=list(range(len(raw)))
    def root(parent,i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    def union(parent,a,b):
        a,b=root(parent,a),root(parent,b)
        if a!=b: parent[max(a,b)]=min(a,b)
    edge_map=defaultdict(list)
    seen=set()
    for i,(a,b,c) in enumerate(raw):
        key=(pairs[i],tuple(sorted((a,b,c))))
        if key in seen: raise ValueError("INTERFACE_INCIDENCE_DUPLICATE_FACE_HOLD")
        seen.add(key)
        for j,k in ((0,1),(1,2),(2,0)):
            u,v=raw[i][j],raw[i][k]
            edge_map[tuple(sorted((u,v)))].append((i,j,k,u,v))
    junction=[]
    for edge,rows in edge_map.items():
        by_pair=defaultdict(list)
        for row in rows: by_pair[pairs[row[0]]].append(row)
        if len(by_pair)>1: junction.append(edge)
        for group in by_pair.values():
            if len(group)>2:
                raise ValueError("INTERFACE_INCIDENCE_SAME_PAIR_BRANCH_HOLD")
            if len(group)==2:
                i,j,k,u,v=group[0]; a,b,c,x,y=group[1]
                if u!=y or v!=x:
                    raise ValueError("INTERFACE_INCIDENCE_WINDING_HOLD")
                union(corners,3*i+j,3*a+c)
                union(corners,3*i+k,3*a+b)
                union(face_parent,i,a)
    # Corner fan connectivity (through same-interface, consistently
    # oriented shared edges) gives independent vertex incidence addresses.
    mapping={}; parent_vertex=[]; new_faces=[]; vertex_chart=[]
    face_chart={}; face_components=[]
    for i,face in enumerate(raw):
        chart=face_chart.setdefault(root(face_parent,i),len(face_chart))
        face_components.append(chart); new=[]
        for j,v in enumerate(face):
            fan=root(corners,3*i+j)
            if fan not in mapping:
                mapping[fan]=len(parent_vertex)
                parent_vertex.append(v);vertex_chart.append(chart)
            idx=mapping[fan]
            if parent_vertex[idx]!=v or vertex_chart[idx]!=chart:
                raise RuntimeError("INTERFACE_INCIDENCE_PARENT_DRIFT")
            new.append(idx)
        new_faces.append(new)
    device=faces.device
    def long(value): return torch.tensor(value,dtype=torch.long,device=device)
    parent=long(parent_vertex)
    counts=torch.bincount(parent,minlength=xyz.shape[1])
    new_f=long(new_faces)
    # Exact oriented face replay, not a geometric nearest match.
    if not torch.equal(parent[new_f],faces):
        raise RuntimeError("INTERFACE_INCIDENCE_FACE_REPLAY_DRIFT")
    # Verify no non-manifold edge in the chart index space. Fan construction
    # also separates disconnected vertex links; no authority on intersections.
    edges=torch.cat((new_f[:,[0,1]],new_f[:,[1,2]],new_f[:,[2,0]])).sort(-1).values
    _,incidence=torch.unique(edges,dim=0,return_counts=True)
    if (incidence>2).any():
        raise RuntimeError("INTERFACE_INCIDENCE_CHART_BRANCH_DRIFT")
    return SurfaceIncidenceV2(
        xyz=xyz.index_select(1,parent),faces=new_f,parent_vertex=parent,
        raw_face_region_pairs=face_region_pairs.clone(),
        vertex_component_ids=long(vertex_chart),face_component_ids=long(face_components),
        unresolved_raw_edges=long(sorted(junction)).reshape(-1,2),
        unresolved_raw_vertices=torch.nonzero(counts>1,as_tuple=False).flatten(),
    )


def require_resolved_mechanical_incidence_v2(candidate:SurfaceIncidenceV2):
    """Do not silently promote a geometric chart partition into mechanics."""
    if (candidate.canonical_mesh_authority or candidate.mechanical_ownership_authority
        or candidate.unresolved_raw_edges.numel() or candidate.unresolved_raw_vertices.numel()):
        raise ValueError("INTERFACE_MECHANICAL_JUNCTION_AUTHORITY_HOLD")
    return candidate
