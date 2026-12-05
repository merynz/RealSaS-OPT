"""Bounded native indexed affine LBS comparison for F10. No source authority."""
import numpy as np


def replay_native_pose_bank_v8(vertices, skin, matrices, observed, known, *,
        tolerance=2e-5, max_work=128_000_000, chunk=8192):
    """Compare actual independent source evaluation; never manufacture masks.

    Inputs are native bind XYZ and full source-ordered skin; matrices are
    world-space skin actions, not local transforms. Nonrigid affine actions
    are supported here, but not qualified as rigid FK. Unknown rows remain
    unknown. Only declared comparable rows are checked. Work is bounded by
    the number of positive influence entries on known vertices across poses.
    """
    x,w,m,y,k=map(np.asarray,(vertices,skin,matrices,observed,known))
    n=len(x) if x.ndim==2 else 0;j=w.shape[1] if w.ndim==2 else 0
    p=m.shape[0] if m.ndim==4 else 0
    if (not n or not j or not 1<=p<=4096 or n*j>32_000_000
            or x.shape!=(n,3) or w.shape!=(n,j) or m.shape!=(p,j,4,4)
            or y.shape!=(p,n,3) or k.shape!=(p,n) or k.dtype!=np.bool_
            or not k.any(1).all() or any(a.dtype.kind!='f' or not np.isfinite(a).all() for a in (x,w,m,y))
            or np.any(w<0) or not np.allclose(w.sum(1,dtype=np.float64),1,atol=1e-5,rtol=0)
            or not np.array_equal(m[...,3,:],np.broadcast_to([0,0,0,1],(p,j,4)))
            or type(tolerance) not in (int,float) or not 0<tolerance<=2e-5
            or type(max_work) is not int or not 1<=max_work<=128_000_000
            or type(chunk) is not int or not 1<=chunk<=65536):
        raise ValueError('FACTORY_NATIVE_POSE_DOMAIN')
    rows,cols=np.nonzero(w);weights=w[rows,cols].astype(np.float64)
    counts=np.bincount(rows,minlength=n)
    work=int(np.sum(k@counts))
    if work>max_work:raise ValueError('FACTORY_NATIVE_POSE_WORK_HOLD')
    x=x.astype(np.float64);m=m.astype(np.float64)
    reports=[]
    for i in range(p):
        ix=np.flatnonzero(k[i,rows]);out=np.zeros((n,3),np.float64)
        for lo in range(0,len(ix),chunk):
            q=ix[lo:lo+chunk];r=rows[q];a=m[i,cols[q]]
            value=np.einsum('nij,nj->ni',a[:,:3,:3],x[r])+a[:,:3,3]
            np.add.at(out,r,value*weights[q,None])
        maximum=float(np.linalg.norm(out[k[i]]-y[i,k[i]],axis=-1).max())
        if maximum>tolerance:raise ValueError('FACTORY_NATIVE_POSE_INDEPENDENT_LBS_HOLD:'+str(i))
        r=m[i,:,:3,:3]
        rigid=np.max(np.abs(r.transpose(0,2,1)@r-np.eye(3)),axis=(1,2))<=1e-5
        rigid&=np.linalg.det(r)>0
        reports.append(dict(pose_index=i,known_vertices=int(k[i].sum()),maximum_l2_error=maximum,
            rigid_linear_joint_count=int(rigid.sum()),joint_count=j))
    return dict(pose_count=p,positive_influence_work=work,poses=reports,
        numerical_lbs_replayed=True,rigid_fk_qualified=False,source_authority_qualified=False)
