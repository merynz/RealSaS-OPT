"""Conservative embedding diagnostics on exact indexed representative surfaces.
No welding of original mesh, no signed teacher admission. Floating-point
separation is a diagnostic with an explicit scale-relative uncertainty band.
"""
from __future__ import annotations
from collections import defaultdict, Counter
import numpy as np


def topology(faces):
    edges=defaultdict(list); links=defaultdict(list)
    for a,b,c in faces.tolist():
        for x,y in ((a,b),(b,c),(c,a)):
            edges[tuple(sorted((x,y)))].append((x,y))
        for x,y,z in ((a,b,c),(b,c,a),(c,a,b)):
            links[x].append((y,z))
    bad_links=0
    for v, pairs in links.items():
        adj=defaultdict(list)
        for a,b in pairs: adj[a].append(b);adj[b].append(a)
        seen=set(); stack=[next(iter(adj))]
        while stack:
            q=stack.pop()
            if q in seen: continue
            seen.add(q);stack.extend(adj[q])
        if len(seen)!=len(adj) or any(len(a)!=2 for a in adj.values()): bad_links+=1
    return dict(boundary=sum(len(v)==1 for v in edges.values()),nonmanifold=sum(len(v)>2 for v in edges.values()),orientation=sum(len(v)==2 and v[0]!=v[1][::-1] for v in edges.values()),bad_vertex_links=bad_links)


def separate_pair(a,b,fa,fb,tol):
    # SAT axes for two triangles, including coplanar in-plane separation.
    ea=np.roll(a,-1,axis=0)-a;eb=np.roll(b,-1,axis=0)-b
    na=np.cross(ea[0],ea[1]);nb=np.cross(eb[0],eb[1])
    axes=np.concatenate(([na,nb],np.cross(ea[:,None],eb[None]).reshape(-1,3),np.cross(na,ea),np.cross(nb,eb),np.cross(na,eb),np.cross(nb,ea)))
    norms=np.linalg.norm(axes,axis=1);axes=axes[norms>0]/norms[norms>0,None]
    if not len(axes):return False
    pa=(a-a[0])@axes.T;pb=(b-a[0])@axes.T
    if ((pa.max(0)+tol<pb.min(0))|(pb.max(0)+tol<pa.min(0))).any():return True
    shared=set(fa)&set(fb)
    if not shared or len(shared)==3:return False
    ma=np.array([x in shared for x in fa]);mb=np.array([x in shared for x in fb]);ref=pa[ma][0]
    cop=(np.abs(pa[ma]-ref)<=tol).all(0)&(np.abs(pb[mb]-ref)<=tol).all(0)
    da=pa[~ma]-ref;db=pb[~mb]-ref
    # At least one triangle touches the separating plane only on shared simplex.
    # Other must be on the opposite side (within floating uncertainty band).
    for sign in (1,-1):
        x=sign*da;y=sign*db
        strict_a=(x>tol).all(0);strict_b=(y<-tol).all(0)
        # Nonshared vertices on the plane on one side are allowed only if
        # numerically coincident with the plane; any uncertain overlap holds.
        if (cop & ((strict_a & (y<=0).all(0)) | (strict_b & (x>=0).all(0)))).any():return True
    return False


def inspect_embedding(vertices,faces,*,pair_budget=2_000_000,relative_tol=1e-10):
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces)
    if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all() or f.ndim!=2 or f.shape[1]!=3 or not len(f) or f.dtype.kind not in 'iu' or f.min()<0 or f.max()>=len(v) or type(pair_budget) is not int or pair_budget<1 or not 0<relative_tol<1e-3:raise ValueError('EMBEDDING_INPUT')
    t=v[f];scale=float(np.linalg.norm(t.max((0,1))-t.min((0,1))));tol=max(scale*relative_tol,np.finfo(float).tiny)
    areas=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    out=topology(f);out.update(faces=len(f),degenerate=int((areas<=tol*tol).sum()),duplicate_faces=len(f)-len(np.unique(np.sort(f,axis=1),axis=0)),pair_checks=0,ambiguous_pairs=0,relative_tol=relative_tol,signed_field_admission=False,teacher_admission=False)
    if any(out[k] for k in ('boundary','nonmanifold','orientation','bad_vertex_links','degenerate','duplicate_faces')):
        out['status']='TOPOLOGY_HOLD';return out
    lo=t.min(1);hi=t.max(1);order=np.argsort(lo[:,0],kind='stable');active=[]
    for i in order:
        active=[j for j in active if hi[j,0]+tol>=lo[i,0]]
        for j in active:
            if (hi[j]+tol<lo[i]).any() or (hi[i]+tol<lo[j]).any():continue
            if out['pair_checks']>=pair_budget:out['status']='RESOURCE_HOLD';return out
            out['pair_checks']+=1
            if not separate_pair(t[i],t[j],f[i].tolist(),f[j].tolist(),tol):out['ambiguous_pairs']+=1
        active.append(i)
    out['status']='EMBEDDING_DIAGNOSTIC_CLEAR' if not out['ambiguous_pairs'] else 'EMBEDDING_CONTACT_OR_UNCERTAINTY_HOLD'
    return out


def winding_diagnostic(points, triangles, *, pair_budget=32768):
    """Solid-angle sum for an isolated, audited closed surface. Not a union sign."""
    p=np.asarray(points,dtype=float);t=np.asarray(triangles,dtype=float)
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or t.ndim!=3 or t.shape[1:]!=(3,3) or not len(t) or not np.isfinite(p).all() or not np.isfinite(t).all() or type(pair_budget) is not int or pair_budget<1:raise ValueError('WINDING_INPUT')
    out=np.zeros(len(p));ts=min(len(t),max(1,int(pair_budget**.5)));qs=max(1,pair_budget//ts)
    for i in range(0,len(t),ts):
        for j in range(0,len(p),qs):
            a,b,c=(t[i:i+ts][None]-p[j:j+qs,None,None]).transpose(2,0,1,3)
            la,lb,lc=(np.linalg.norm(z,axis=-1) for z in (a,b,c))
            num=np.einsum('qti,qti->qt',a,np.cross(b,c)); den=la*lb*lc+np.einsum('qti,qti->qt',a,b)*lc+np.einsum('qti,qti->qt',b,c)*la+np.einsum('qti,qti->qt',c,a)*lb
            out[j:j+len(a)]+=np.sum(2*np.arctan2(num,den),axis=1)/(4*np.pi)
    return out
