"""Sparse same-H global UDF extraction; topology proposal, not coverage proof.
Dyadic pruning avoids dense empty space, all final active cells share one
finest grid, and vertices use exact indexed grid-edge keys. No learned slots.
"""
from __future__ import annotations
from hashlib import sha256
import json
import numpy as np
import torch
from torch.nn import functional as F
from .adaptive_udf_band_v2 import adaptive_udf_band_v2, OFFSETS
from .open_udf_surface_v1 import TETS,_orient_consistently,_check_topology,_components,tensor_bytes_sha256_v1
from .global_udf_surface_candidate_v2 import GlobalUDFSurfaceCandidateV2,classify_indexed_surfaces_v2


def extract_sparse_global_udf_v2(*,scene_triplanes,query_unsigned_distance,depth=5,
        assumed_abs_error=0.,gradient_alignment=.55,distance_gate_cells=1.6,
        max_queries=2_000_000,max_cells=1_000_000,max_corner_refs=4_000_000,
        max_output_vertices=200_000,max_output_faces=400_000,query_chunk=8192):
    scene=scene_triplanes
    if (not isinstance(scene,torch.Tensor) or scene.ndim!=5 or scene.shape[0]!=1
        or not scene.is_floating_point() or not torch.isfinite(scene).all()
        or not .1<=gradient_alignment<=.95 or not .75<=distance_gate_cells<=2.
        or any(type(n) is not int or n<1 for n in (max_corner_refs,max_output_vertices,max_output_faces))):
        raise ValueError("SPARSE_UDF_POLICY")
    def query_t(x):
        y=query_unsigned_distance(x)
        if (not isinstance(y,torch.Tensor) or y.shape!=(len(x),) or y.device!=x.device
            or not torch.isfinite(y).all() or (y<0).any()):
            raise ValueError("SPARSE_UDF_QUERY")
        return y
    def query_np(q):
        with torch.no_grad():
            return query_t(torch.as_tensor(q,device=scene.device,dtype=scene.dtype)).detach().double().cpu().numpy()
    cells,report=adaptive_udf_band_v2(query_np,depth=depth,halo_cells=distance_gate_cells,
        assumed_abs_error=assumed_abs_error,max_queries=max_queries,max_cells=max_cells,query_chunk=query_chunk)
    n=2**depth;step=2./n;limit=distance_gate_cells*step
    # V1 cube order is x-major, z-minor, as in OFFSETS.
    if len(cells)*8>max_corner_refs:
        raise ValueError("SPARSE_UDF_CORNER_RESOURCE_ABSTAIN")
    keys,inv=np.unique((cells[:,None]+OFFSETS).reshape(-1,3),axis=0,return_inverse=True)
    cube_ids=inv.reshape(-1,8)
    # Sparse central/one-sided finite difference on the exact same grid.
    shifts=np.concatenate((np.zeros((1,3),dtype=np.int64),np.eye(3,dtype=np.int64),-np.eye(3,dtype=np.int64)))
    if len(keys)*7>max_corner_refs:
        raise ValueError("SPARSE_UDF_GRADIENT_RESOURCE_ABSTAIN")
    stencil=np.clip(keys[:,None]+shifts,0,n)
    sample_keys,st=np.unique(stencil.reshape(-1,3),axis=0,return_inverse=True)
    st=st.reshape(-1,7)
    used_queries=report["center_queries"]
    def reserve(k):
        nonlocal used_queries
        if used_queries+k>max_queries:
            raise ValueError("SPARSE_UDF_QUERY_RESOURCE_ABSTAIN")
        used_queries+=k
    reserve(len(sample_keys))
    sampled=np.concatenate([query_np(-1.+sample_keys[i:i+query_chunk]*step) for i in range(0,len(sample_keys),query_chunk)])
    values=sampled[st[:,0]]
    delta=(stencil[:,1:4]-stencil[:,4:7])
    denom=np.diagonal(delta,axis1=1,axis2=2)*step
    grad=(sampled[st[:,1:4]]-sampled[st[:,4:7]])/denom
    grad/=np.maximum(np.linalg.norm(grad,axis=1,keepdims=True),1e-8)
    edges=[];edge_index={};face_ids=[]
    for cube in cube_ids:
        if values[cube].min()>limit:
            continue
        for tet in TETS:
            ids=cube[list(tet)];gt=grad[ids];dist=values[ids]
            rel=gt@gt[0]
            if not (abs(rel)>=gradient_alignment).all():
                continue
            pos=np.flatnonzero(rel>0).tolist();neg=np.flatnonzero(rel<0).tolist()
            if not pos or not neg:
                continue
            if any(gt[a]@gt[b]>-gradient_alignment or dist[a]+dist[b]>limit for a in pos for b in neg):
                continue
            if len(pos)==1 or len(neg)==1:
                one,many=(pos,neg) if len(pos)==1 else (neg,pos)
                tris=[[(ids[one[0]],ids[k]) for k in many]]
            else:
                a,b=pos;c,d=neg
                ac=(ids[a],ids[c]);ad=(ids[a],ids[d]);bc=(ids[b],ids[c]);bd=(ids[b],ids[d])
                tris=[[ac,ad,bd],[ac,bd,bc]]
            for tri in tris:
                f=[]
                for a,b in tri:
                    key=tuple(sorted((int(a),int(b))))
                    if key not in edge_index:
                        edge_index[key]=len(edges);edges.append(key)
                        if len(edges)>max_output_vertices:
                            raise ValueError("SPARSE_UDF_VERTEX_RESOURCE_ABSTAIN")
                    f.append(edge_index[key])
                if len(set(f))!=3:
                    raise ValueError("SPARSE_UDF_DEGENERATE_EDGE_ABSTAIN")
                face_ids.append(f)
                if len(face_ids)>max_output_faces:
                    raise ValueError("SPARSE_UDF_FACE_RESOURCE_ABSTAIN")
    if not face_ids:
        raise ValueError("SPARSE_UDF_EMPTY_SURFACE_ABSTAIN")
    reserve(2*len(edges))
    endpoints=torch.as_tensor(-1.+keys[np.asarray(edges)]*step,device=scene.device,dtype=scene.dtype)
    a,b=endpoints[:,0],endpoints[:,1]
    u,v=(torch.cat([query_t(p[i:i+query_chunk]) for i in range(0,len(p),query_chunk)]) for p in (a,b))
    mix=u/(u+v).clamp_min(1e-9)
    xyz=a*(1-mix[:,None])+b*mix[:,None]
    faces=torch.tensor(_orient_consistently(face_ids),device=scene.device,dtype=torch.long)
    tri=xyz[faces]
    area=torch.linalg.vector_norm(torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1),dim=-1)
    if (area<=1e-10).any():
        raise ValueError("SPARSE_UDF_DEGENERATE_SURFACE_ABSTAIN")
    boundary=_check_topology(faces,len(xyz),allow_closed=True)
    components=_components(len(xyz),faces)
    kinds=classify_indexed_surfaces_v2(faces,components)
    reserve(len(xyz))
    with torch.no_grad():
        residual=max(float(query_t(xyz[i:i+query_chunk]).max()) for i in range(0,len(xyz),query_chunk))
    if residual>np.sqrt(3)*step*.5:
        raise ValueError("SPARSE_UDF_RESIDUAL_ABSTAIN")
    report.update(total_queries=used_queries,sampled_grid_vertices=len(sample_keys),
        extracted_vertices=len(xyz),extracted_faces=len(faces),component_count=len(kinds),
        field_max_residual=residual)
    digest=sha256(sample_keys.tobytes()+sampled.tobytes()+json.dumps(report,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    candidate=GlobalUDFSurfaceCandidateV2(xyz=xyz[None],faces=faces,component_ids=components,
        boundary_edges=boundary,component_topology=kinds,
        scene_sha256=tensor_bytes_sha256_v1(scene),sampled_udf_sha256=digest,
        extraction_resolution=(n+1,)*3,field_max_residual=residual)
    candidate.validate()
    return candidate,report
