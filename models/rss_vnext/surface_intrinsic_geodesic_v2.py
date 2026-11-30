from __future__ import annotations

"""Detached triangle-projected, edge-subdivision-enriched surface distance proposal.

No source authority. Fixed bone samples project onto each indexed shell.
Exact nearest-triangle ties are retained; distance is a lower envelope of
anchor hypotheses, not evidence of a unique mechanical attachment.
Virtual bone edges are directed outward only. No welded layers or shortcuts
through bone nodes. Subdivided graph is an approximation, not exact geodesics.
"""
import numpy as np
import torch
from torch import Tensor

LEGACY = "VERTEX_EDGE_V1"
STEINER = "TRIANGLE_STEINER_V2"
MAX_AUGMENTED_NODES = 1_000_000
MAX_FACES = 250_000
MAX_FACE_PAIR_CANDIDATES = 8_000_000
MAX_SHELLS = 4096
MAX_VIRTUAL_LINKS = 2_000_000
MAX_PROJECTION_TESTS = 100_000_000
WORKSPACE_BYTES = 16 * 1024 * 1024
SAMPLES_PER_SEGMENT = 9
EDGE_SUBDIVISIONS = 4


@torch.no_grad()
def surface_intrinsic_geodesic_v2(*, vertex_xyz: Tensor, faces: Tensor,
                                 joint_xyz: Tensor, joint_parents,
                                 return_component_ids: bool = False, allow_forest: bool = False,
                                 host_resident: bool = False):
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components, dijkstra
    from scipy.spatial import cKDTree
    from trimesh.triangles import closest_point
    if (not all(isinstance(x,Tensor) for x in (vertex_xyz,faces,joint_xyz))
            or not vertex_xyz.is_floating_point() or not joint_xyz.is_floating_point()
            or vertex_xyz.device!=faces.device or vertex_xyz.device!=joint_xyz.device
            or type(return_component_ids) is not bool or type(host_resident) is not bool
            or vertex_xyz.ndim!=2 or faces.ndim!=2 or joint_xyz.ndim!=2
            or faces.dtype!=torch.long
            or vertex_xyz.shape[0]>MAX_AUGMENTED_NODES
            or joint_xyz.shape[0]>4096
            or faces.shape[0]>MAX_FACES):
        raise ValueError("RSS_VNEXT_INTRINSIC_TENSOR_DOMAIN")
    v = vertex_xyz.detach().double().cpu().numpy()
    f = faces.detach().cpu().numpy()
    j = joint_xyz.detach().double().cpu().numpy()
    nv, nj = len(v), len(j)
    if (v.ndim != 2 or v.shape[1] != 3 or j.ndim != 2 or j.shape[1] != 3
            or f.ndim != 2 or f.shape[1] != 3 or f.dtype != np.int64
            or not 3 <= nv or not 1 <= nj or nv * nj > 32_000_000
            or not 1 <= len(f) <= MAX_FACES or f.min() < 0 or f.max() >= nv
            or not np.isfinite(v).all() or not np.isfinite(j).all()
            or type(allow_forest) is not bool or len(joint_parents) != nj or any(type(p) is not int or
                (p != -1 if i == 0 else not (-1 if allow_forest else 0) <= p < i)
                for i, p in enumerate(joint_parents))):
        raise ValueError("RSS_VNEXT_INTRINSIC_GEODESIC_DOMAIN")
    edges, inverse = np.unique(np.sort(np.concatenate((f[:, [0,1]], f[:, [1,2]],
        f[:, [2,0]]), axis=0), axis=1), axis=0, return_inverse=True)
    if (edges[:,0] == edges[:,1]).any():
        raise ValueError("RSS_VNEXT_INTRINSIC_DEGENERATE_EDGE")
    lengths = np.linalg.norm(v[edges[:,0]]-v[edges[:,1]], axis=-1)
    tri = v[f]
    area2 = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=-1)
    if (lengths < 1.e-10).any() or (area2 < 1.e-14).any():
        raise ValueError("RSS_VNEXT_INTRINSIC_DEGENERATE_SURFACE")
    subdivisions = EDGE_SUBDIVISIONS-1
    n = nv + len(edges)*subdivisions
    if n + nj > MAX_AUGMENTED_NODES or (n+nj)*8 > WORKSPACE_BYTES:
        raise ValueError("RSS_VNEXT_INTRINSIC_GRAPH_CAPACITY")
    t = np.arange(1,EDGE_SUBDIVISIONS,dtype=np.float64)/EDGE_SUBDIVISIONS
    inner = v[edges[:,0],None,:]*(1-t[None,:,None])+v[edges[:,1],None,:]*t[None,:,None]
    xyz = np.concatenate((v,inner.reshape(-1,3)),axis=0)
    edge_nodes = nv+inverse.reshape(3,len(f)).T[:,:,None]*subdivisions+np.arange(subdivisions)
    face_nodes = np.concatenate((f,edge_nodes.reshape(len(f),-1)),axis=1)
    a,b = np.triu_indices(face_nodes.shape[1],1)
    if len(f)*len(a)>MAX_FACE_PAIR_CANDIDATES:
        raise ValueError("RSS_VNEXT_INTRINSIC_GRAPH_EDGE_CAPACITY")
    pairs = np.unique(np.sort(np.stack((face_nodes[:,a],face_nodes[:,b]),axis=-1)
                  .reshape(-1,2),axis=1),axis=0)
    w = np.linalg.norm(xyz[pairs[:,0]]-xyz[pairs[:,1]],axis=-1)
    w = np.maximum(w,1.e-12)
    row = np.concatenate((pairs[:,0],pairs[:,1]))
    col = np.concatenate((pairs[:,1],pairs[:,0]))
    weight = np.concatenate((w,w))
    graph = csr_matrix((weight,(row,col)),shape=(n,n))
    nc, labels = connected_components(graph,directed=False)
    if nc>MAX_SHELLS:
        raise ValueError("RSS_VNEXT_INTRINSIC_SHELL_CAPACITY")
    face_label = labels[f[:,0]]
    # Group once rather than scan the complete surface for every bone/shell.
    vertex_order = np.argsort(labels[:nv],kind="stable")
    face_order = np.argsort(face_label,kind="stable")
    vertex_sets = np.split(vertex_order,np.cumsum(np.bincount(labels[:nv],minlength=nc))[:-1])
    face_sets = np.split(face_order,np.cumsum(np.bincount(face_label,minlength=nc))[:-1])
    centers = tri.mean(axis=1)
    radius = np.linalg.norm(tri-centers[:,None],axis=-1).max(axis=1)
    shells = []
    for vs,fs in zip(vertex_sets,face_sets):
        if not len(vs):
            raise RuntimeError("RSS_VNEXT_INTRINSIC_EMPTY_COMPONENT")
        shells.append((vs,fs,cKDTree(v[vs]),cKDTree(centers[fs]) if len(fs) else None,
                       float(radius[fs].max()) if len(fs) else 0.))
    tol = 1.e-8 * max(1.,float(np.ptp(v,axis=0).max()),float(np.ptp(j,axis=0).max()))
    rr,cc,ww = [],[],[]
    work = 0
    for bone,parent in enumerate(joint_parents):
        start = j[parent if parent >= 0 else bone]
        end = j[bone]
        samples = (start[None] if np.linalg.norm(end-start)<1.e-12 else
                   start[None] + np.linspace(0,1,SAMPLES_PER_SEGMENT)[:,None]*(end-start))
        seeds = {}
        for vs,fs,vtree,ftree,rmax in shells:
            for point in samples:
                upper,nearest = vtree.query(point)
                if ftree is None:
                    node = int(vs[nearest])
                    seeds[node] = min(seeds.get(node,np.inf),float(upper))
                    continue
                # The nearest vertex is a valid upper bound. Every triangle
                # intersecting that ball has center within upper+its radius.
                ix = fs[np.asarray(ftree.query_ball_point(point,upper+rmax+tol),dtype=np.int64)]
                ix = ix[np.linalg.norm(centers[ix]-point,axis=-1) <= upper+radius[ix]+tol]
                if not len(ix):
                    raise RuntimeError("RSS_VNEXT_INTRINSIC_PROJECTION_EMPTY")
                work += len(ix)
                if work > MAX_PROJECTION_TESTS:
                    raise ValueError("RSS_VNEXT_INTRINSIC_PROJECTION_CAPACITY")
                projections = np.concatenate([closest_point(tri[ids],np.broadcast_to(point,(len(ids),3)))
                    for ids in np.array_split(ix,max(1,(len(ix)+4095)//4096))],axis=0)
                distance = np.linalg.norm(projections-point,axis=-1)
                keep = distance <= distance.min()+tol
                for fi,p,d in zip(ix[keep],projections[keep],distance[keep]):
                    nodes = face_nodes[fi]
                    costs = d+np.linalg.norm(xyz[nodes]-p,axis=-1)
                    for node,cost in zip(nodes,costs):
                        node = int(node)
                        seeds[node] = min(seeds.get(node,np.inf),float(cost))
        if len(rr)+len(seeds)>MAX_VIRTUAL_LINKS:
            raise ValueError("RSS_VNEXT_INTRINSIC_VIRTUAL_LINK_CAPACITY")
        for node,cost in seeds.items():
            rr.append(n+bone); cc.append(node); ww.append(max(cost,1.e-9))
    graph = csr_matrix((np.concatenate((weight,np.asarray(ww,dtype=np.float64))),
        (np.concatenate((row,np.asarray(rr,dtype=np.int64))),
         np.concatenate((col,np.asarray(cc,dtype=np.int64))))),shape=(n+nj,n+nj))
    chunk = min(nj,WORKSPACE_BYTES//((n+nj)*8))
    dtype = np.float64 if vertex_xyz.dtype==torch.float64 else np.float32
    out = np.empty((nv,nj),dtype=dtype)
    for start in range(0,nj,chunk):
        stop = min(start+chunk,nj)
        block = dijkstra(graph,directed=True,indices=np.arange(n+start,n+stop),
                         return_predecessors=False)[:,:nv]
        if not np.isfinite(block).all():
            raise ValueError("RSS_VNEXT_INTRINSIC_UNREACHABLE_COMPONENT")
        out[:,start:stop] = block.T
    result = torch.from_numpy(out).to("cpu" if host_resident else vertex_xyz.device)
    if return_component_ids:
        return result,torch.as_tensor(labels[:nv],dtype=torch.long,device=vertex_xyz.device)
    return result
