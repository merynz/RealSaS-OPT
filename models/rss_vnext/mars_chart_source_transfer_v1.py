"""Research-only exact chart-restricted source material transfer.

Generated geometry is fixed; source references are evaluation/teacher only.
No source truth enters generated decoder replay. Unmapped, ambiguous, morph and
K>4 rows retain explicit masks, not invented targets. Input pins verified by caller.
"""
from __future__ import annotations
import numpy as np
from scipy.sparse import csr_matrix

SKIN,RIGID,MORPH,UNKNOWN=1,2,3,0

def closest_points(p,t):
    """Exhaustive point-triangle projection incl all edges. p:[P,3],t:[F,3,3]."""
    p=np.asarray(p,np.float64)[:,None,:]; t=np.asarray(t,np.float64)
    a,b,c=t[:,0],t[:,1],t[:,2];u=b-a;v=c-a;w=p-a
    uu=(u*u).sum(-1);uv=(u*v).sum(-1);vv=(v*v).sum(-1)
    det=uu*vv-uv*uv
    if (det<=1e-28).any():raise ValueError('SOURCE_CHART_DEGENERATE_FACE')
    wu=(w*u).sum(-1);wv=(w*v).sum(-1)
    s=(wu*vv-wv*uv)/det; q=(wv*uu-wu*uv)/det
    bary=np.stack((1-s-q,s,q),-1)
    point=a+s[...,None]*u+q[...,None]*v
    d=((p-point)**2).sum(-1)
    d[(bary<0).any(-1)]=np.inf
    for i,j in ((0,1),(1,2),(2,0)):
        a,b=t[:,i],t[:,j];e=b-a
        f=((p-a)*e).sum(-1)/(e*e).sum(-1);f=np.clip(f,0,1)
        dd=((p-(a+f[...,None]*e))**2).sum(-1)
        take=dd<d
        d=np.where(take,dd,d)
        cand=np.zeros_like(bary);cand[...,i]=1-f;cand[...,j]=f
        bary=np.where(take[...,None],cand,bary)
    if not np.isfinite(d).all():raise ValueError('NEAREST_NUMERIC')
    return d,bary

def transfer_chart_source_v1(*,source_xyz,source_faces, source_face_ids,source_chart,source_row_kind,source_rigid_owner,
             source_W,source_mapped,generated_xyz,generated_faces,generated_component,component_to_chart,
             max_distance,ambiguity_distance=1e-8,ambiguity_w_l1=1e-5,max_pairs=500000):
    if not (type(max_pairs) is int and 0<max_pairs<=2_000_000 and np.isfinite(max_distance) and
            0<max_distance<=4/512 and np.isfinite(ambiguity_distance) and 0<=ambiguity_distance<=1e-6 and
            np.isfinite(ambiguity_w_l1) and 0<=ambiguity_w_l1<=1e-5):
        raise ValueError("TRANSFER_LIMITS")
    if not isinstance(source_W,csr_matrix):raise ValueError("SOURCE_WEIGHT_CSR")
    for k,a in (("faces",source_faces),("source_face_ids",source_face_ids),("source_chart",source_chart),
                ("source_row_kind",source_row_kind),("source_rigid_owner",source_rigid_owner),
                ("generated_faces",generated_faces),("generated_component",generated_component),
                ("component_to_chart",component_to_chart)):
        if not isinstance(a,np.ndarray) or a.dtype.kind not in "iu":raise ValueError("TRANSFER_INT_"+k)
    if not isinstance(source_mapped,np.ndarray) or source_mapped.dtype!=bool:raise ValueError("SOURCE_MASK")
    x=np.asarray(source_xyz,np.float64); f=np.asarray(source_faces,np.int64)
    y=np.asarray(generated_xyz,np.float64); ff=np.asarray(generated_faces,np.int64);c=np.asarray(generated_component,np.int64)
    N,J=source_W.shape;M=len(y)
    if not (0<N<=2_000_000 and 0<M<=100000 and 4<=J<=512 and len(f)<=4_000_000 and
            x.shape==(N,3) and y.shape==(M,3) and ff.ndim==2 and ff.shape[1]==3 and len(ff)>0 and len(ff)<=500000
            and np.all((ff>=0)&(ff<M)) and c.shape==(M,) and (c>=0).all() and
            component_to_chart.ndim==2 and component_to_chart.shape[1]==2 and len(component_to_chart)>0
            and (component_to_chart>=0).all() and np.isin(source_row_kind,[UNKNOWN,SKIN,RIGID,MORPH]).all()):
        raise ValueError("TRANSFER_CAPACITY_OR_DOMAIN")
    if len(x)!=N or source_mapped.shape!=(N,) or source_row_kind.shape!=(N,) or source_rigid_owner.shape!=(N,):
        raise ValueError('SOURCE_ROWS')
    if not (np.isfinite(x).all() and np.isfinite(y).all() and f.shape==(len(source_face_ids),3)
            and source_chart.shape==(len(f),) and len(np.unique(source_face_ids))==len(f)):
        raise ValueError('GEOMETRY_DOMAIN')
    if not np.array_equal(np.unique(c),np.sort(component_to_chart[:,0])) or len(np.unique(component_to_chart[:,0]))!=len(component_to_chart):
        raise ValueError('COMPONENT_MAP')
    if np.any(c[ff]!=c[ff[:,0],None]):raise ValueError('GENERATED_CROSS_CHART')
    if not np.all((f>=0)&(f<N)):raise ValueError('SOURCE_INDEX')
    known=np.asarray(source_mapped,bool)
    if (source_W.data<0).any() or not np.isfinite(source_W.data).all() or not np.allclose(source_W.sum(1).A.ravel()[known],1.,atol=1e-6):
        raise ValueError('SOURCE_WEIGHT_DOMAIN')
    face_kind=np.full(len(f),UNKNOWN,np.int64)
    skin=(source_row_kind[f]==SKIN).all(1);rig=(source_row_kind[f]==RIGID).all(1)&(source_rigid_owner[f]>=0).all(1)&(source_rigid_owner[f]==source_rigid_owner[f[:,0],None]).all(1)
    morph=(source_row_kind[f]==MORPH).any(1)
    face_kind[skin]=SKIN;face_kind[rig]=RIGID;face_kind[morph]=MORPH
    face_known=known[f].all(1)&(skin|rig)&~morph
    face_idx=np.full(M,-1,np.int64); bary=np.zeros((M,3),np.float64);dist=np.full(M,np.inf,np.float64)
    ambiguous=np.zeros(M,bool)
    tri=x[f]
    for co,ch in component_to_chart:
        rows=np.flatnonzero(c==co);faces=np.flatnonzero(source_chart==ch)
        if not len(faces):raise ValueError('NO_BOUND_SOURCE_CHART')
        if len(faces)>max_pairs:raise ValueError("SOURCE_CHART_PAIR_RESOURCE_HOLD")
        # Deterministic source-face ID order only resolves mechanically equal ties.
        faces=faces[np.argsort(source_face_ids[faces],kind='stable')]
        chunk=max(1,min(1024,max_pairs//len(faces)))
        for i in range(0,len(rows),chunk):
            ri=rows[i:i+chunk];d,b=closest_points(y[ri],tri[faces]);k=np.argmin(d,1);ar=np.arange(len(ri))
            local=faces[k];best=np.sqrt(d[ar,k]);bc=b[ar,k]
            face_idx[ri]=local;bary[ri]=bc;dist[ri]=best
            tie=np.sqrt(d)<=best[:,None]+ambiguity_distance
            for ii in np.flatnonzero(tie.sum(1)>1):
                al=np.flatnonzero(tie[ii]);afs=faces[al]
                if not face_known[afs].all() or np.any(face_kind[afs]!=face_kind[local[ii]]):
                    ambiguous[ri[ii]]=True;continue
                C=csr_matrix((b[ii,al].ravel(),(np.repeat(np.arange(len(al)),3),f[afs].ravel())),shape=(len(al),N))
                W=C@source_W
                # Equality in support AND mass; any genuine occurrence mismatch is hold.
                B=W.getrow(0)
                for j in range(1,len(al)):
                    if float(abs(W.getrow(j)-B).sum())>ambiguity_w_l1:
                        ambiguous[ri[ii]]=True;break
    if (face_idx<0).any() or not np.allclose(bary.sum(1),1,atol=1e-8) or (bary<-1e-10).any():raise ValueError('INCOMPLETE_PROJECTION')
    # Exact barycentric interpolation over original indexed triangle, not nearest vertex/coordinate.
    C=csr_matrix((bary.ravel(),(np.repeat(np.arange(M),3),f[face_idx].ravel())),shape=(M,N))
    W=(C@source_W).tocsr();W.eliminate_zeros();W.sort_indices()
    count=np.diff(W.indptr).astype(np.int64);sumW=np.asarray(W.sum(1)).ravel()
    geometric=dist<=max_distance
    valid=geometric&~ambiguous&face_known[face_idx]&(count>0)&(count<=4)&(np.abs(sumW-1)<=1e-6)
    kind=face_kind[face_idx].copy();kind[~geometric|ambiguous]=UNKNOWN
    # Morph rows retain type but never receive skin support.
    weight=np.zeros((M,4),np.float32); raw=np.zeros((M,4),np.int64)
    for i in np.flatnonzero(valid):
        a,b=W.indptr[i:i+2];idx=W.indices[a:b];v=W.data[a:b]
        if (v<=0).any():raise ValueError('INTERPOLATED_NONPOSITIVE')
        raw[i,:len(idx)]=idx;weight[i,:len(idx)]=v.astype(np.float32)
    if not np.allclose(weight[valid].sum(1),1,atol=1e-6):raise ValueError('FP32_SIMPLEX')
    return dict(source_face_row=face_idx,source_face_id=source_face_ids[face_idx],source_barycentric=bary,
         source_distance=dist,source_geometric_known=geometric,source_ambiguity_mask=ambiguous,
         source_row_kind=kind,row_valid=valid,support_raw=raw,support_weight=weight,support_count=(weight>0).sum(1),
         raw_interpolated_support_count=count,source_skin_known=valid&(kind==SKIN),source_rigid_owner_known=valid&(kind==RIGID),
         morph_hold=(kind==MORPH),C=C,W=W)
