from __future__ import annotations

"""Differentiable IRIS FlexiCubes face incidence context for TESSA.

The input is a predicted surface, not a source mesh and not canonical topology.
No teacher joints/skin or privileged source geometry enter this path.  Vertex
incidence and individual face geometry make the existing TESSA surface stream
sensitive to connectivity, not merely the positions of isolated samples.
"""

import math

import torch
from torch import Tensor
import torch.nn.functional as F


def iris_surface_incidence_v1(
    xyz: Tensor, faces: Tensor,
) -> tuple[Tensor, Tensor]:
    """Return (vertex [1,V,8], face [1,F,10]) typed geometry descriptors.

    Vertex: area-weighted normal xyz, log1p incident-face count, log1p area,
    incident-edge mean and standard deviation, mean face quality.
    Face: centroid xyz, unit normal xyz, three edge lengths, face area.
    The descriptors preserve gradients to predicted vertices, never faces
    (face connectivity is discrete by construction).
    """
    if (
        xyz.ndim != 3 or xyz.shape[0] != 1 or xyz.shape[-1] != 3
        or faces.ndim != 2 or faces.shape[-1] != 3
        or faces.dtype != torch.long or not faces.numel()
        or faces.device != xyz.device or not torch.is_floating_point(xyz)
        or not bool(torch.isfinite(xyz).all())
    ):
        raise ValueError("RSS_VNEXT_IRIS_SURFACE_INCIDENCE_INPUT")
    n = xyz.shape[1]
    if n < 3 or int(faces.min()) < 0 or int(faces.max()) >= n:
        raise ValueError("RSS_VNEXT_IRIS_SURFACE_INCIDENCE_FACE_ADDRESS")
    a, b, c = faces.unbind(-1)
    tri = xyz[0, faces]  # [F,3,3]
    e01, e12, e20 = (
        torch.linalg.vector_norm(tri[:, 1] - tri[:, 0], dim=-1),
        torch.linalg.vector_norm(tri[:, 2] - tri[:, 1], dim=-1),
        torch.linalg.vector_norm(tri[:, 0] - tri[:, 2], dim=-1),
    )
    cross = torch.cross(
        tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1,
    )
    double_area = torch.linalg.vector_norm(cross, dim=-1)
    area = double_area * 0.5
    normal = cross / double_area.clamp_min(1.e-10).unsqueeze(-1)
    quality = (
        4.0 * math.sqrt(3.0) * area
        / (e01.square() + e12.square() + e20.square()).clamp_min(1.e-10)
    ).clamp(0.0, 1.0)
    count = xyz.new_zeros(n)
    area_sum = xyz.new_zeros(n)
    normal_sum = xyz.new_zeros(n, 3)
    edges_sum = xyz.new_zeros(n)
    edges_sq_sum = xyz.new_zeros(n)
    quality_sum = xyz.new_zeros(n)
    for vertices, first, second in (
        (a, e01, e20),
        (b, e01, e12),
        (c, e12, e20),
    ):
        count = count.index_add(0, vertices, torch.ones_like(area))
        area_sum = area_sum.index_add(0, vertices, area / 3.0)
        normal_sum = normal_sum.index_add(0, vertices, cross)
        edges_sum = edges_sum.index_add(0, vertices, first + second)
        edges_sq_sum = edges_sq_sum.index_add(
            0, vertices, first.square() + second.square(),
        )
        quality_sum = quality_sum.index_add(0, vertices, quality)
    mean_edge = edges_sum / (2.0 * count).clamp_min(1.0)
    mean_sq_edge = edges_sq_sum / (2.0 * count).clamp_min(1.0)
    edge_std = (mean_sq_edge - mean_edge.square()).clamp_min(0.0).sqrt()
    vertex = torch.cat((
        F.normalize(normal_sum, dim=-1, eps=1.e-10),
        count.log1p().unsqueeze(-1),
        area_sum.log1p().unsqueeze(-1),
        mean_edge.unsqueeze(-1),
        edge_std.unsqueeze(-1),
        (quality_sum / count.clamp_min(1.0)).unsqueeze(-1),
    ), dim=-1)
    # A cyclic face-index rotation is the SAME triangle, so lengths must not
    # reveal arbitrary source index-order conventions. Oriented normal still
    # preserves the meaningful winding of the face.
    invariant_edges = torch.sort(
        torch.stack((e01, e12, e20), dim=-1), dim=-1,
    ).values
    face = torch.cat((
        tri.mean(dim=1), normal,
        invariant_edges,
        area.unsqueeze(-1),
    ), dim=-1)
    if vertex.shape != (n, 8) or face.shape != (len(faces), 10):
        raise RuntimeError("RSS_VNEXT_IRIS_SURFACE_INCIDENCE_OUTPUT")
    if not bool(torch.isfinite(vertex).all() and torch.isfinite(face).all()):
        raise ValueError("RSS_VNEXT_IRIS_SURFACE_INCIDENCE_NONFINITE")
    return vertex[None], face[None]



def _positive_edge_ranks_v1(vertex_count:int,edges:Tensor):
    """Exact lexicographic rank of strict-upper-triangle indexed edges."""
    if (type(vertex_count) is not int or not 2<=vertex_count<=1_000_000
        or edges.ndim!=2 or edges.shape[-1]!=2 or edges.dtype!=torch.long
        or not len(edges) or bool((edges<0).any())
        or bool((edges>=vertex_count).any()) or bool((edges[:,0]>=edges[:,1]).any())):
        raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_TARGET_DOMAIN")
    i=torch.arange(vertex_count,device=edges.device,dtype=torch.long)
    starts=i*(2*vertex_count-i-1)//2
    ranks=(starts[edges[:,0]]+edges[:,1]-edges[:,0]-1).sort().values
    if bool((ranks[1:]==ranks[:-1]).any()):
        raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_TARGET_DUPLICATE")
    return starts,ranks


def sample_explicit_non_edges_v1(*,vertex_count:int,positive_edges:Tensor,
                                 negative_budget:int,seed:int)->Tensor:
    """Uniform complement rank sampling, no O(V^2) matrix or rejection loop.

    With replacement if the complement exceeds the budget; otherwise
    enumerate all negatives exactly. Source vertex IDs address the AE
    native bank only; no source ID is a model feature or generated address.
    CPU seeded RNG for checkpoint/replay. Duplicates in sampled negatives
    are legitimate draws, not extra source edges.
    """
    if (type(negative_budget) is not int or not 1<=negative_budget<=4_000_000
        or type(seed) is not int or not 0<=seed<2**63):
        raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_SAMPLING_POLICY")
    starts,ranks=_positive_edge_ranks_v1(vertex_count,positive_edges)
    n=vertex_count*(vertex_count-1)//2-len(ranks)
    if n<=negative_budget:
        k=torch.arange(n,device=starts.device,dtype=torch.long)
    else:
        k=torch.randint(n,(negative_budget,),generator=torch.Generator(
            device="cpu").manual_seed(seed),dtype=torch.long).to(starts.device)
    # r_i-i counts complement ranks before positive edge i. Right
    # insertion skips consecutive positive edges in a single search.
    rank=k+torch.searchsorted(ranks-torch.arange(len(ranks),device=ranks.device),
                              k,right=True)
    x=torch.searchsorted(starts,rank,right=True)-1
    y=rank-starts[x]+x+1
    return torch.stack((x,y),dim=-1)


def sample_local_explicit_non_edges_v1(*,xyz:Tensor,positive_edges:Tensor,
        negative_budget:int,seed:int,neighbors:int=16)->Tensor:
    """Bounded geometry-local proposals; only native adjacency sets labels.

    Coordinate proximity is NOT correspondence or connectivity authority.
    Coincident but distinct source addresses remain independently eligible.
    Uniform complement sampling is retained by the caller.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    if (xyz.ndim!=2 or xyz.shape[-1]!=3 or not 3<=len(xyz)<=1_000_000
        or not xyz.is_floating_point() or not bool(torch.isfinite(xyz).all())
        or positive_edges.device!=xyz.device or type(negative_budget) is not int
        or not 1<=negative_budget<=4_000_000 or type(seed) is not int or not 0<=seed<2**63
        or type(neighbors) is not int or not 1<=neighbors<=64):
        raise ValueError("MATERIAL_LOCAL_NONEDGE_POLICY")
    n=len(xyz); k=min(n,neighbors+1)
    _positive_edge_ranks_v1(n,positive_edges)
    v=xyz.detach().double().cpu().numpy()
    rng=np.random.default_rng(seed)
    count=min(n,max(1,1_000_000//k))
    anchors=np.arange(n) if count==n else np.sort(rng.choice(n,count,replace=False))
    _,j=cKDTree(v).query(v[anchors],k=k,workers=1)
    a=np.repeat(anchors,k); b=j.reshape(-1)
    lo=np.minimum(a,b); hi=np.maximum(a,b)
    keys=np.unique((lo*n+hi)[lo<hi])
    p=positive_edges.detach().cpu().numpy()
    positives=np.unique(p[:,0]*n+p[:,1])
    idx=np.searchsorted(positives,keys)
    known=(idx<len(positives))&(positives[np.minimum(idx,len(positives)-1)]==keys)
    keys=keys[~known]
    if len(keys)>negative_budget:
        keys=np.sort(rng.choice(keys,negative_budget,replace=False))
    return torch.from_numpy(np.stack((keys//n,keys%n),-1)).to(xyz.device)


def explicit_edge_pair_logits_v1(embedding:Tensor,pairs:Tensor)->Tensor:
    """Meshy-T2-style spacetime pair score, no quadratic intermediate."""
    if (embedding.ndim!=2 or embedding.shape[-1]<2 or embedding.shape[-1]%2
        or not embedding.is_floating_point() or not bool(torch.isfinite(embedding).all())
        or pairs.ndim!=2 or pairs.shape[-1]!=2 or pairs.dtype!=torch.long
        or pairs.device!=embedding.device or bool((pairs<0).any())
        or bool((pairs>=len(embedding)).any()) or bool((pairs[:,0]>=pairs[:,1]).any())):
        raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_SCORE_DOMAIN")
    with torch.autocast(device_type=embedding.device.type,enabled=False):
        e=embedding if embedding.dtype==torch.float64 else embedding.float()
        a,b=e[pairs[:,0]].chunk(2,-1)
        c,d=e[pairs[:,1]].chunk(2,-1)
        return (b-d).square().sum(-1)-(a-c).square().sum(-1)


def balanced_sampled_explicit_edge_loss_v1(embedding:Tensor,positive_edges:Tensor,
                                           *,negative_budget:int,seed:int,
                                           chunk:int=65536,
                                           native_xyz:Tensor|None=None)->dict:
    """All native positives + unbiased uniform estimate of negative mean.

    Legacy call: same expected class-balanced BCE as exhaustive #758.
    Native material call: retain uniform negatives and add a geometry-local
    negative mean with equal weight inside the negative class. This is a
    deliberately different objective, not an unbiased exhaustive estimate.
    If no nonedges, positive mean alone.
    Chunked checkpointing bounds pair feature activations in backward.
    Local sampling proposes addresses only; exact native adjacency assigns labels.
    """
    from torch.utils.checkpoint import checkpoint
    if (type(chunk) is not int or not 1<=chunk<=262144
        or positive_edges.device!=embedding.device):
        raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_LOSS_POLICY")
    negative=sample_explicit_non_edges_v1(vertex_count=len(embedding),
        positive_edges=positive_edges,negative_budget=negative_budget,seed=seed)
    def mean(pairs,sign):
        total=embedding.new_zeros((),dtype=torch.float64 if embedding.dtype==torch.float64 else torch.float32)
        for p in pairs.split(chunk):
            def block(e,p=p,sign=sign):
                return F.softplus(sign*explicit_edge_pair_logits_v1(e,p)).sum()
            total=total+checkpoint(block,embedding,use_reentrant=False)
        return total/len(pairs)
    pos=mean(positive_edges,-1.)
    neg=mean(negative,1.) if len(negative) else pos*0.
    local=negative[:0]
    local_loss=pos*0.
    if native_xyz is not None:
        if native_xyz.shape!=(len(embedding),3):
            raise ValueError("MATERIAL_LOCAL_NONEDGE_ADDRESS_DRIFT")
        local=sample_local_explicit_non_edges_v1(xyz=native_xyz,positive_edges=positive_edges,
            negative_budget=negative_budget,seed=seed)
        if len(local):
            local_loss=mean(local,1.)
            neg=(neg+local_loss)*.5
    return {"loss":(pos+neg)*.5 if len(negative) else pos,
            "positive":pos,"negative":neg,"local_negative":local_loss,
            "local_negative_count":len(local),"positive_count":len(positive_edges),
            "negative_draws":len(negative),
            "negative_population":len(embedding)*(len(embedding)-1)//2-len(positive_edges)}


def _regional_explicit_edge_pairs_v1(x,y,max_candidates,leaf_size=16):
    """Exact regional pruning in learned spacetime, not source/world XYZ.

    For each node pair, spatial box distance lower-bounds every spatial
    pair distance and temporal box diameter upper-bounds every temporal
    pair distance. Prune only if a positive score is impossible.
    Bounded node and leaf work; no top-k or omitted positive edges.
    """
    import numpy as np
    n,d=x.shape
    order=np.arange(n,dtype=np.int64)
    starts=np.array([0],dtype=np.int64); ends=np.array([n],dtype=np.int64)
    levels=[]
    depth=0
    while True:
        sx0=np.minimum.reduceat(x[order],starts,axis=0)
        sx1=np.maximum.reduceat(x[order],starts,axis=0)
        ty0=np.minimum.reduceat(y[order],starts,axis=0)
        ty1=np.maximum.reduceat(y[order],starts,axis=0)
        levels.append((sx0,sx1,ty0,ty1))
        if int((ends-starts).max())<=leaf_size:
            break
        mids=(starts+ends)//2
        for a,b,m,dim in zip(starts,ends,mids,(sx1-sx0).argmax(1)):
            ids=order[a:b]
            order[a:b]=ids[np.argpartition(x[ids,dim],m-a)]
        starts=np.stack((starts,mids),axis=1).reshape(-1)
        ends=np.stack((mids,ends),axis=1).reshape(-1)
        depth+=1
    a=np.zeros(1,dtype=np.int64); b=a.copy()
    guard=128*np.finfo(np.float64).eps*(1+np.max(np.abs(x))**2+np.max(np.abs(y))**2)*d
    work=0; cap=min(16_000_000,max(100_000,8*max_candidates))
    for level,(sx0,sx1,ty0,ty1) in enumerate(levels):
        work+=len(a)
        if work>cap:
            raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_RETRIEVAL_BUDGET_HOLD: regional nodes")
        keep=[]
        for lo in range(0,len(a),32768):
            i,j=a[lo:lo+32768],b[lo:lo+32768]
            ds=np.maximum(np.maximum(sx0[i]-sx1[j],sx0[j]-sx1[i]),0.)
            dt=np.maximum(np.abs(ty0[i]-ty1[j]),np.abs(ty1[i]-ty0[j]))
            keep.append((dt*dt).sum(1)+guard>=(ds*ds).sum(1))
        mask=np.concatenate(keep) if keep else np.empty(0,bool)
        a,b=a[mask],b[mask]
        if not len(a):
            return np.empty((0,2),np.int64)
        if level==depth:
            break
        same=a==b; diff=~same
        count=3*int(same.sum())+4*int(diff.sum())
        if work+count>cap:
            raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_RETRIEVAL_BUDGET_HOLD: regional frontier")
        ad,bd=a[diff]*2,b[diff]*2; aa=a[same]*2
        a=np.concatenate((ad,ad,ad+1,ad+1,aa,aa,aa+1))
        b=np.concatenate((bd,bd+1,bd,bd+1,aa,aa+1,aa+1))
    sizes=ends-starts
    leaf_pair_count=int(np.where(a==b,sizes[a]*(sizes[a]-1)//2,sizes[a]*sizes[b]).sum())
    if leaf_pair_count>cap:
        raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_RETRIEVAL_BUDGET_HOLD: regional leaf pairs")
    ids=starts[:,None]+np.arange(leaf_size)[None,:]
    bank=np.where(ids<ends[:,None],order[ids.clip(max=n-1)],-1)
    result=[]; total=0
    for lo in range(0,len(a),1024):
        i,j=a[lo:lo+1024],b[lo:lo+1024]
        u=np.broadcast_to(bank[i,:,None],(len(i),leaf_size,leaf_size))
        v=np.broadcast_to(bank[j,None,:],u.shape)
        valid=(u>=0)&(v>=0)&((i!=j)[:,None,None]|(u<v))
        u,v=u[valid],v[valid]
        ds=torch.from_numpy(x[u]-x[v]); dt=torch.from_numpy(y[u]-y[v])
        ok=(dt.square().sum(1)>ds.square().sum(1)).numpy()
        u,v=u[ok],v[ok]
        total+=len(u)
        if total>max_candidates:
            raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_RETRIEVAL_BUDGET_HOLD: regional output")
        result.append(np.stack((np.minimum(u,v),np.maximum(u,v)),axis=1))
    out=np.concatenate(result) if result else np.empty((0,2),np.int64)
    return out[np.argsort(out[:,0]*n+out[:,1])]


@torch.no_grad()
def bounded_explicit_edge_inference_v1(embedding:Tensor,*,max_candidates:int=2_000_000,
                                       regional_fallback:bool=False)->Tensor:
    """Exact positive-score retrieval in mathematical FP64, with HOLD budget.

    For score ||t_i-t_j||^2-||s_i-s_j||^2 > 0, spatial distance must
    be smaller than the farthest corner of the t bounding box from t_i.
    Query spatial KD-tree with that conservative radius, then evaluate the
    original score on ALL returned canonical pairs. No top-k truncation.
    Worst case quadratic (including coincident spatial embeddings); reject
    before neighbor-list allocation if directed candidates exceed budget.
    Material callers may select regional pruning immediately to avoid an
    expensive global-radius count. Legacy callers retain their original
    candidate budget. Regional work has a separate bounded traversal cap.
    This CPU candidate is not guaranteed faster than dense GPU scoring,
    and not a bitwise copy of the cancellation-prone dense GEMM score.
    """
    import numpy as np
    from scipy.spatial import cKDTree
    if (embedding.ndim!=2 or embedding.shape[-1]<2 or embedding.shape[-1]%2
        or not 2<=len(embedding)<=1_000_000 or not embedding.is_floating_point()
        or not bool(torch.isfinite(embedding).all())
        or type(max_candidates) is not int or not 1<=max_candidates<=20_000_000
        or type(regional_fallback) is not bool
        or bool((embedding.abs()>1.e6).any())):
        raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_RETRIEVAL_DOMAIN")
    e=embedding.detach().double().cpu()
    s,t=e.chunk(2,-1)
    x,y=s.numpy(),t.numpy()
    if regional_fallback:
        return torch.from_numpy(_regional_explicit_edge_pairs_v1(x,y,max_candidates)).to(embedding.device)
    # Conservative float64 guard, including zero-radius coincident points.
    radius=np.linalg.norm(np.maximum(np.abs(y-y.min(0)),np.abs(y-y.max(0))),axis=1)
    radius=radius+64*np.finfo(np.float64).eps*(1+np.abs(x).max()+radius)*np.sqrt(x.shape[1])
    tree=cKDTree(x)
    count=tree.query_ball_point(x,radius,return_length=True)
    if int(count.sum())-len(x)>max_candidates:
        raise ValueError("RSS_VNEXT_EXPLICIT_EDGE_RETRIEVAL_BUDGET_HOLD")
    result=[]
    for lo in range(0,len(x),1024):
        found=tree.query_ball_point(x[lo:lo+1024],radius[lo:lo+1024])
        p=torch.tensor([(lo+i,j) for i,ns in enumerate(found) for j in ns if j>lo+i],
                       dtype=torch.long).reshape(-1,2)
        if len(p):
            result.append(p[explicit_edge_pair_logits_v1(e,p)>0])
    out=torch.cat(result) if result else torch.empty((0,2),dtype=torch.long)
    if len(out):
        out=out[(out[:,0]*len(x)+out[:,1]).argsort()]
    return out.to(embedding.device)


def partition_material_surface_fans_v1(faces:Tensor,vertex_count:int)->dict:
    """Exact raw-corner -> oriented fan projection. No welding or new faces.

    Edge winding/nonmanifold conflicts remain explicit HOLD. A raw vertex
    may have multiple connected fans. Fan IDs are deterministic raw vertex
    then first source corner order, never a semantic or physical weld.
    """
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if (not isinstance(faces,Tensor) or faces.ndim!=2 or faces.shape[-1]!=3
        or faces.dtype!=torch.long or not len(faces)
        or type(vertex_count) is not int or not 3<=vertex_count<=1_000_000
        or len(faces)>2_000_000):
        raise ValueError("MATERIAL_SURFACE_FAN_DOMAIN")
    f=faces.detach().cpu().numpy()
    if (f.min()<0 or f.max()>=vertex_count or np.any(f==np.roll(f,1,axis=1))):
        raise ValueError("MATERIAL_SURFACE_FAN_ADDRESS")
    if len(np.unique(f))!=vertex_count:
        raise ValueError("MATERIAL_SURFACE_FAN_UNREFERENCED")
    if len(np.unique(np.sort(f,axis=1),axis=0))!=len(f):
        raise ValueError("MATERIAL_SURFACE_FAN_DUPLICATE_FACE")
    a=f.reshape(-1); b=np.roll(f,-1,axis=1).reshape(-1)
    c=np.arange(f.size,dtype=np.int64)
    d=(c//3)*3+(c+1)%3
    lo=np.minimum(a,b); hi=np.maximum(a,b)
    key=lo*vertex_count+hi
    order=np.argsort(key,kind="stable")
    _,start,count=np.unique(key[order],return_index=True,return_counts=True)
    if np.any(count>2):
        raise ValueError("MATERIAL_SURFACE_NONMANIFOLD_EDGE_HOLD")
    p=order[start[count==2]]; q=order[start[count==2]+1]
    if np.any(a[p]==a[q]):
        raise ValueError("MATERIAL_SURFACE_WINDING_CONFLICT_HOLD")
    # Corner adjacency across the two ends of every shared edge. All
    # adjacency edges preserve the raw vertex ID by construction.
    src=np.concatenate((c[p],d[p])); dst=np.concatenate((d[q],c[q]))
    graph=coo_matrix((np.ones(len(src),dtype=np.uint8),(src,dst)),
                     shape=(f.size,f.size)).tocsr()
    fans,labels=connected_components(graph,directed=False,return_labels=True)
    first=np.full(fans,f.size,dtype=np.int64)
    np.minimum.at(first,labels,c)
    raw=f.reshape(-1)[first]
    sort=np.lexsort((first,raw))
    remap=np.empty(fans,dtype=np.int64); remap[sort]=np.arange(fans,dtype=np.int64)
    fan_faces=remap[labels].reshape(f.shape)
    fan_to_raw=raw[sort]
    if not np.array_equal(fan_to_raw[fan_faces],f):
        raise RuntimeError("MATERIAL_FAN_RAW_CORNER_REPLAY_DRIFT")
    return {"vertex_count":vertex_count,"face_count":len(f),
            "edge_count":len(count),"boundary_edge_count":int((count==1).sum()),
            "vertex_fan_count":int(fans),
            "fan_faces":torch.from_numpy(fan_faces).to(faces.device),
            "fan_to_raw_vertex":torch.from_numpy(fan_to_raw).to(faces.device)}


def validate_material_surface_fans_v1(faces:Tensor,vertex_count:int)->dict:
    partition=partition_material_surface_fans_v1(faces,vertex_count)
    if partition["vertex_fan_count"]!=vertex_count:
        raise ValueError("MATERIAL_SURFACE_DISCONNECTED_VERTEX_FAN_HOLD")
    return {k:v for k,v in partition.items() if not isinstance(v,Tensor)}


__all__ = ["iris_surface_incidence_v1","sample_explicit_non_edges_v1",
           "explicit_edge_pair_logits_v1","balanced_sampled_explicit_edge_loss_v1",
           "bounded_explicit_edge_inference_v1","sample_local_explicit_non_edges_v1",
           "validate_material_surface_fans_v1","partition_material_surface_fans_v1"]
