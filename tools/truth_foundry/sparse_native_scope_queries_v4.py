"""Exact on-demand distances for native scope candidates, not model inputs."""
import numpy as np
from .component_distance_measure_v2 import triangle_union_udf


def query_scope_distances_v4(vertices,scope,queries,*,band,pair_budget=32768,
                             candidate_budget=32768):
    """Every possible in-band scope is evaluated. No top-K or dense target.
    Returns CSR query/field pairs with exact unsigned distances <= band.
    Native candidate IDs are teacher addresses only. Out-of-band pairs are
    absent by this numeric query policy, not negative semantic labels.
    """
    v,q=np.asarray(vertices),np.asarray(queries)
    f,ptr,order,lo,hi=(scope[k] for k in ('triangles','scope_indptr','scope_face_rows','scope_aabb_min','scope_aabb_max'))
    count=len(lo)
    if (v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all()
        or q.ndim!=2 or q.shape[1]!=3 or not len(q) or not np.isfinite(q).all()
        or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu'
        or f.min()<0 or f.max()>=len(v) or not count
        or lo.shape!=(count,3) or hi.shape!=lo.shape or not np.isfinite(lo).all()
        or not np.isfinite(hi).all() or (lo>hi).any()
        or ptr.shape!=(count+1,) or ptr.dtype.kind not in 'iu' or ptr[0]!=0
        or ptr[-1]!=len(f) or (np.diff(ptr)<=0).any()
        or order.shape!=(len(f),) or order.dtype.kind not in 'iu'
        or not np.array_equal(np.sort(order),np.arange(len(f)))
        or not np.isfinite(band) or band<0
        or type(candidate_budget) is not int or candidate_budget<1
        or type(pair_budget) is not int or pair_budget<1):
        raise ValueError('SPARSE_SCOPE_QUERY_DOMAIN')
    # Recompute exact bounds from every referenced face; do not allow a
    # narrowed untrusted AABB to silently discard a valid surface.
    triangles=v[f]
    for i in range(count):
        t=triangles[order[ptr[i]:ptr[i+1]]]
        if (not np.array_equal(t.min((0,1)),lo[i])
            or not np.array_equal(t.max((0,1)),hi[i])):
            raise ValueError('SPARSE_SCOPE_BOUNDS_DRIFT')
    scale=max(1.,float(np.abs(v).max()),float(np.abs(q).max()),float(band))
    tol=32*np.finfo(np.float64).eps*scale
    q=q.astype(np.float64);lo=lo.astype(np.float64);hi=hi.astype(np.float64)
    qrows=[];frows=[];values=[];evaluated=0
    # Bound intermediate distance matrix by candidate_budget; emit all
    # matches even when multiple coincident domains share the same address.
    field_chunk=min(count,max(1,int(candidate_budget**.5)))
    query_chunk=max(1,candidate_budget//field_chunk)
    for a in range(0,len(q),query_chunk):
        pts=q[a:a+query_chunk]
        for b in range(0,count,field_chunk):
            end=min(count,b+field_chunk)
            delta=np.maximum(np.maximum(lo[None,b:end]-pts[:,None],pts[:,None]-hi[None,b:end]),0)
            x,y=np.where(np.linalg.norm(delta,axis=-1)<=band+tol)
            for j in np.unique(y):
                rows=x[y==j];i=int(b+j)
                d=triangle_union_udf(pts[rows],triangles[order[ptr[i]:ptr[i+1]]],pair_budget=pair_budget)
                evaluated+=len(rows)
                keep=d<=band+tol
                qrows.extend((rows[keep]+a).tolist());frows.extend([i]*int(keep.sum()));values.extend(d[keep].tolist())
    qrows=np.array(qrows,np.int64);frows=np.array(frows,np.int64);values=np.array(values,np.float64)
    ix=np.lexsort((frows,qrows))
    return dict(query_indptr=np.r_[0,np.cumsum(np.bincount(qrows,minlength=len(q)))],
                scope_ids=frows[ix],udf_reference_units=values[ix],
                evaluated_pairs=evaluated,dense_pairs=len(q)*count,
                teacher_admission=False,signed_field_admission=False)
