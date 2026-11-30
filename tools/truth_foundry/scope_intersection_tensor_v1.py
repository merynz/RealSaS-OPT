"""Bounded CPU sweep + batched FP64 tensor SAT. Candidate evidence only."""
import numpy as np
from .scope_geometry_tensor_v1 import paired_sat_tensor_v1


def unexpected_intersection_pairs_tensor_v1(*, vertices, faces, tolerance=1e-9,
        shared_contact_exclusion_fraction=1e-6, max_candidate_pairs=None,
        batch_size=8192, device='cuda'):
    """Preserve sweep ordering, broad/candidate budgets and shared contact rule.

    Return complete sorted pairs or raise; never publish a partial census.
    """
    xyz, tri = np.asarray(vertices,np.float64),np.asarray(faces)
    fraction=float(shared_contact_exclusion_fraction)
    if (xyz.ndim!=2 or xyz.shape[1:]!=(3,) or not np.isfinite(xyz).all()
            or tri.ndim!=2 or tri.shape[1:]!=(3,) or tri.dtype.kind not in 'iu'
            or (tri<0).any() or (tri>=len(xyz)).any()
            or not np.isfinite(tolerance) or tolerance<0
            or not np.isfinite(fraction) or not 0<fraction<.01
            or type(batch_size) is not int or batch_size<1
            or (max_candidate_pairs is not None and
                (type(max_candidate_pairs) is not int or max_candidate_pairs<1))):
        raise ValueError('SCOPE_INTERSECTION_DOMAIN')
    triangles=xyz[tri]; lo=triangles.min(1); hi=triangles.max(1)
    order=np.argsort(lo[:,0],kind='mergesort')
    # A min-heap expires x intervals; active IDs are used only as a set.
    import heapq
    heap=[];active=set();pending=[];pairs=[];broad=0;candidates=0
    def flush():
        if not pending:return
        p=np.asarray(pending,np.int64);pending.clear()
        a,b=triangles[p[:,0]],triangles[p[:,1]]
        hit=paired_sat_tensor_v1(a,b,tolerance=tolerance,batch_size=batch_size,device=device)
        p,a,b=p[hit],a[hit],b[hit]
        if not len(p):return
        shared=(tri[p[:,0],:,None]==tri[p[:,1],None,:]).any((1,2))
        if shared.any():
            aa,bb=a[shared],b[shared]
            ac,bc=aa.mean(1,keepdims=True),bb.mean(1,keepdims=True)
            hit=np.ones(len(p),bool)
            hit[shared]=paired_sat_tensor_v1(ac+(1-fraction)*(aa-ac),bc+(1-fraction)*(bb-bc),
                tolerance=tolerance,batch_size=batch_size,device=device)
            p=p[hit]
        pairs.extend(map(tuple,np.sort(p,axis=1).tolist()))
    for raw in order:
        i=int(raw);cut=lo[i,0]-tolerance
        while heap and heap[0][0]<cut:
            _,j=heapq.heappop(heap);active.remove(j)
        broad+=len(active)
        if max_candidate_pairs is not None and broad>16*max_candidate_pairs:
            raise ValueError('DYNAMIC_GEOMETRY_INTERSECTION_WORK_BUDGET_HOLD')
        if active:
            js=np.fromiter(active,dtype=np.int64,count=len(active))
            js=js[~((hi[i,1:]<lo[js,1:]-tolerance)|(hi[js,1:]<lo[i,1:]-tolerance)).any(1)]
            candidates+=len(js)
            if max_candidate_pairs is not None and candidates>max_candidate_pairs:
                raise ValueError('DYNAMIC_GEOMETRY_INTERSECTION_WORK_BUDGET_HOLD')
            for j in js:
                pending.append((i,int(j)))
                if len(pending)==batch_size:flush()
        active.add(i);heapq.heappush(heap,(hi[i,0],i))
    flush()
    return tuple(sorted(set(pairs)))
