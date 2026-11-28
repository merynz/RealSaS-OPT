"""Nonlearned component inventory candidate from the existing global IRIS UDF.
No component slots, source identities, AR, STOP, or new learned parameters.
The zero set cannot recover coincident/hidden instance multiplicity, and a
sampled extraction cannot prove completeness. Closed topology is NOT sign.
This is a research-only alternative; old product and trainer ABI unchanged.
"""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import math
import torch
from torch import Tensor
from torch.nn import functional as F
from .open_udf_surface_v1 import (_check_topology,_components,
    extract_open_udf_surface_v1,tensor_bytes_sha256_v1)
from .tessa_seeded_surface_v1 import build_tessa_seeded_surface_v1

OPEN="OPEN_TOPOLOGY_CANDIDATE"
CLOSED="CLOSED_TOPOLOGY_CANDIDATE"

def classify_indexed_surfaces_v2(faces,components):
    if components.ndim!=1 or components.dtype!=torch.long or components.device!=faces.device:
        raise ValueError("GLOBAL_UDF_COMPONENT_DOMAIN")
    boundary=_check_topology(faces,len(components),allow_closed=True)
    actual=_components(len(components),faces)
    if not torch.equal(actual,components):
        raise ValueError("GLOBAL_UDF_COMPONENT_LINEAGE")
    # Edge-manifold does not imply vertex-manifold. Each vertex link must
    # be one connected cycle (interior) or one connected path (boundary).
    links=defaultdict(list)
    for a,b,c in faces.detach().cpu().tolist():
        for x,y,z in ((a,b,c),(b,c,a),(c,a,b)):
            links[x].append((y,z))
    boundary_vertices=set(boundary.flatten().detach().cpu().tolist())
    for vertex,pairs in links.items():
        adj=defaultdict(list)
        for a,b in pairs:
            adj[a].append(b);adj[b].append(a)
        seen=set();stack=[next(iter(adj))]
        while stack:
            i=stack.pop()
            if i not in seen:
                seen.add(i);stack.extend(adj[i])
        deg=[len(v) for v in adj.values()]
        path=(deg.count(1)==2 and all(d in (1,2) for d in deg))
        cycle=all(d==2 for d in deg)
        if len(seen)!=len(adj) or not (path if vertex in boundary_vertices else cycle):
            raise ValueError("GLOBAL_UDF_VERTEX_LINK_ABSTAIN")
    hem=set(components[boundary[:,0]].detach().cpu().tolist())
    return tuple(OPEN if i in hem else CLOSED for i in components.unique(sorted=True).tolist())

@dataclass(frozen=True)
class GlobalUDFSurfaceCandidateV2:
    xyz:Tensor
    faces:Tensor
    component_ids:Tensor
    boundary_edges:Tensor
    component_topology:tuple[str,...]
    scene_sha256:str
    sampled_udf_sha256:str
    extraction_resolution:tuple[int,int,int]
    field_max_residual:float
    source_authority:str="UNQUALIFIED_GLOBAL_IRIS_UDF_ZEROSET_V2"
    canonical_mesh_authority:bool=False
    inventory_complete:bool=False
    signed_field_admission:bool=False

    def validate(self):
        if (self.xyz.ndim!=3 or self.xyz.shape[0]!=1 or self.xyz.shape[-1]!=3
            or not torch.isfinite(self.xyz).all() or len(self.component_ids)!=self.xyz.shape[1]
            or self.faces.device!=self.xyz.device or self.component_ids.device!=self.xyz.device
            or self.boundary_edges.device!=self.xyz.device
            or self.source_authority!="UNQUALIFIED_GLOBAL_IRIS_UDF_ZEROSET_V2"
            or self.canonical_mesh_authority or self.inventory_complete or self.signed_field_admission
            or not math.isfinite(self.field_max_residual) or self.field_max_residual<0
            or any(type(x) is not str or len(x)!=64 or any(c not in "0123456789abcdef" for c in x) for x in (self.scene_sha256,self.sampled_udf_sha256))):
            raise ValueError("GLOBAL_UDF_CANDIDATE_DOMAIN")
        if not torch.equal(_check_topology(self.faces,len(self.component_ids),allow_closed=True),self.boundary_edges):
            raise ValueError("GLOBAL_UDF_BOUNDARY_LINEAGE")
        if classify_indexed_surfaces_v2(self.faces,self.component_ids)!=self.component_topology:
            raise ValueError("GLOBAL_UDF_COMPONENT_TOPOLOGY_DRIFT")

    def tessa_seed(self):
        self.validate()
        digest=sha256((tensor_bytes_sha256_v1(self.xyz)+tensor_bytes_sha256_v1(self.faces)+tensor_bytes_sha256_v1(self.component_ids)).encode()).hexdigest()
        return build_tessa_seeded_surface_v1(iris_surface_xyz=self.xyz,iris_surface_faces=self.faces,
            component_ids_by_vertex=self.component_ids,scene_sha256=self.scene_sha256,
            original_surface_sha256=digest)

def extract_global_udf_surface_v2(*,scene_triplanes,query_unsigned_distance,**policy):
    if "_global_mixed_candidate" in policy:raise ValueError("GLOBAL_UDF_INTERNAL_POLICY")
    return extract_open_udf_surface_v1(scene_triplanes=scene_triplanes,
        query_unsigned_distance=query_unsigned_distance,_global_mixed_candidate=True,**policy)

def propose_global_udf_seed_v2(*,model,state,**policy):
    """Read the existing global IRIS UDF from the same H, bypassing slot heads."""
    if state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE" or state.camera_features is not None:
        raise ValueError("GLOBAL_UDF_SHARED_SCENE_REQUIRED")
    scene=state.scene_triplanes
    def query(x):
        h=model.iris.query(scene,x[None])["H"]
        return F.softplus(model.udf(h)).squeeze(-1)[0]
    if "depth" in policy:
        from .sparse_global_udf_surface_v2 import extract_sparse_global_udf_v2
        candidate,_=extract_sparse_global_udf_v2(scene_triplanes=scene,query_unsigned_distance=query,**policy)
    else:
        candidate=extract_global_udf_surface_v2(scene_triplanes=scene,query_unsigned_distance=query,**policy)
    return candidate,candidate.tessa_seed()
