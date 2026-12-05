"""F03 on-demand exact native triangle distance; no dense component fields."""
from __future__ import annotations
import numpy as np
import trimesh
from scipy.spatial import cKDTree


def measure_native_geometry_queries_v8(vertices, faces, query, *,
        max_box_tests=96_000_000, max_triangle_tests=8_000_000,
        chunk=8192, tie_tolerance=1e-8, sign=False):
    """Distance to the entire indexed surface, not a nearest vertex proxy.

    A referenced vertex gives a rigorous upper bound. Triangle bounding-box
    distance is a lower bound. No candidate outside that upper bound can
    be closer. Distinct tied material addresses remain ambiguous. Normal
    is a flat geometric face normal only on a unique interior nearest hit.
    Optional sign is a numeric winding candidate, never solid admission.
    """
    v=np.asarray(vertices,dtype=np.float64);f=np.asarray(faces);q=np.asarray(query,dtype=np.float64)
    if (v.ndim!=2 or v.shape[1]!=3 or not 3<=len(v)<=262144
            or f.ndim!=2 or f.shape[1]!=3 or not 1<=len(f)<=524288
            or f.dtype.kind not in 'iu' or np.any(f<0) or np.any(f>=len(v))
            or q.ndim!=2 or q.shape[1]!=3 or not 1<=len(q)<=8192
            or not np.isfinite(v).all() or not np.isfinite(q).all()
            or type(sign) is not bool or type(tie_tolerance) not in (int,float)
            or not 0<tie_tolerance<=1e-5
            or any(type(x) is not int or x<1 for x in (max_box_tests,max_triangle_tests,chunk))
            or max_box_tests>96_000_000 or max_triangle_tests>8_000_000 or chunk>65536):
        raise ValueError('FACTORY_F03_DOMAIN')
    if len(q)*len(f)>max_box_tests:raise ValueError('FACTORY_F03_BOX_BUDGET_HOLD')
    tri=v[f];cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);norm=np.linalg.norm(cross,axis=1)
    if not np.isfinite(norm).all() or np.any(norm<=1e-14):raise ValueError('FACTORY_F03_DEGENERATE_SURFACE_HOLD')
    lo=tri.min(1);hi=tri.max(1);tree=cKDTree(v[np.unique(f)])
    upper,_=tree.query(q);d=np.empty(len(q));face=np.full(len(q),-1,np.int64)
    bary=np.zeros((len(q),3));normal=np.zeros((len(q),3));known=np.zeros(len(q),bool)
    normal_known=known.copy();tie_count=np.zeros(len(q),np.int64);work=0
    for i,x in enumerate(q):
        lower=np.maximum(np.maximum(lo-x,x-hi),0)
        ids=np.flatnonzero(np.linalg.norm(lower,axis=1)<=upper[i]+tie_tolerance)
        work+=len(ids)
        if not len(ids) or work>max_triangle_tests:raise ValueError('FACTORY_F03_TRIANGLE_BUDGET_HOLD')
        distances=[];points=[]
        for j in range(0,len(ids),chunk):
            t=tri[ids[j:j+chunk]]
            p=trimesh.triangles.closest_point(t,np.broadcast_to(x,(len(t),3)))
            points.append(p);distances.append(np.linalg.norm(p-x,axis=1))
        ds=np.concatenate(distances);p=np.concatenate(points)
        best=int(ds.argmin());d[i]=ds[best];ties=np.flatnonzero(ds<=d[i]+tie_tolerance)
        tie_count[i]=len(ties)
        if len(ties)!=1:continue
        idx=ids[best];b=trimesh.triangles.points_to_barycentric(tri[idx:idx+1],p[best:best+1])[0]
        if not np.isfinite(b).all() or np.any(b< -1e-7) or np.any(b>1+1e-7):
            raise ValueError('FACTORY_F03_BARYCENTRIC_HOLD')
        b=np.clip(b,0,1);b/=b.sum()
        if np.linalg.norm(b@tri[idx]-p[best])>1e-7:raise ValueError('FACTORY_F03_ADDRESS_REPLAY_DRIFT')
        face[i]=idx;bary[i]=b;known[i]=True
        if np.min(b)>1e-6:
            normal[i]=cross[idx]/norm[idx];normal_known[i]=True
    sdf=np.zeros_like(d);signed_known=np.zeros(len(q),bool)
    if sign:
        mesh=trimesh.Trimesh(vertices=v,faces=f,process=False)
        if not mesh.is_volume or len(mesh.split(only_watertight=False))!=1:
            raise ValueError('FACTORY_F03_SIGN_CLOSED_SINGLE_SHELL_HOLD')
        for i,x in enumerate(q):
            if d[i]<=tie_tolerance:continue
            total=0.
            for t in np.array_split(tri,max(1,(len(tri)+chunk-1)//chunk)):
                a,b,c=(t-x).transpose(1,0,2);na,nb,nc=(np.linalg.norm(z,axis=1) for z in (a,b,c))
                num=np.einsum('ni,ni->n',a,np.cross(b,c))
                den=na*nb*nc+np.einsum('ni,ni->n',a,b)*nc+np.einsum('ni,ni->n',b,c)*na+np.einsum('ni,ni->n',c,a)*nb
                total+=float((2*np.arctan2(num,den)).sum())
            winding=total/(4*np.pi)
            if abs(winding)<1e-6 or abs(winding-1)<1e-6:
                signed_known[i]=True;sdf[i]=-d[i] if winding>.5 else d[i]
    return dict(query_xyz=q,udf=d,udf_valid=np.ones(len(q),bool),face_ids=face,barycentric=bary,
        address_valid=known,normal=normal,normal_valid=normal_known,tie_count=tie_count,
        sdf=sdf,sdf_valid=signed_known,box_tests=len(q)*len(f),triangle_tests=work)
