"""Exact exclusive-domain chart diagnostic; not a production admission."""
import numpy as np

def polar(m):
    u,s,v=np.linalg.svd(m); r=u@v
    if np.any(np.linalg.det(r)<=0):raise ValueError('IMPROPER_FRAME')
    return r,(v.transpose(0,2,1)*s[:,None,:])@v

def move(m,x):return x@m[:3,:3].T+m[:3,3]

def factor(w,pal,ib,parts,c,tol=1e-5):
    # Fixed node-local basis; no projection of animated transforms.
    D=np.broadcast_to(np.eye(4),w.shape).copy();D[:,:3,:3]=polar(w[:,:3,:3])[1];Di=np.linalg.inv(D)
    C=np.diag([c,c,c,1.]);B=C@np.linalg.inv(ib)@Di[pal];W=w@Di
    gram=np.max(abs(B[:,:3,:3].transpose(0,2,1)@B[:,:3,:3]-np.eye(3)),axis=(1,2))
    out=[dict(p,x_new=move(C,p['xc'])) for p in parts];charts=[];blocked=[];unknown=[]
    for j in np.flatnonzero(gram>tol):
        masks=[];n=0;bad=False;original=False
        for p in parts:
            pos=p['w']>0;has=((p['ix']==j)&pos).any(1);other=((p['ix']!=j)&pos).any(1);masks.append(has);n+=int(has.sum())
            bad|=bool((has&other).any() or np.any(has[p['f']].any(1)!=has[p['f']].all(1)))
            original|=bool(has.any() and p['host'] is None)
        if not n:unknown.append(int(pal[j]));continue
        if bad:blocked.append(dict(node=int(pal[j]),vertices=n));continue
        # Existing measured bind pivot preserved. A host with no original
        # skin support uses default frame as chart origin, not bind truth.
        if original:B[j,:3,:3]=polar(B[j:j+1,:3,:3])[0][0]
        else:B[j]=W[pal[j]]
        Q=B[j]@D[pal[j]]@ib[j]
        for p,m in zip(out,masks):p['x_new'][m]=move(Q,p['xc'][m])
        charts.append(dict(node=int(pal[j]),vertices=n,original_skin_bind=original,chart=Q.tolist(),initial_gram=float(gram[j])))
    return dict(D=D,Di=Di,B=B,ib=np.linalg.inv(B),parts=out,charts=charts,blocked=blocked,unknown=unknown,gram=gram)
