"""Bounded source-native numeric geometry and winding candidates. No admission."""
import numpy as np
import trimesh
from .native_surface_scope_v4 import need as require
from .component_distance_measure_v2 import triangle_union_udf

def selected_geometry(g, receipt):
    v, f, ids, selected = (g[k] for k in ("vertices_reference_yup","triangles",
                                           "native_face_ids","selected_face_ids"))
    require(v.ndim==2 and v.shape[1]==3 and len(v)==receipt["vertices"]
            and np.isfinite(v).all() and f.shape==(receipt["faces"],3)
            and f.dtype.kind in "iu" and f.min()>=0 and f.max()<len(v)
            and ids.shape==(len(f),) and ids.dtype.kind in "iu"
            and len(np.unique(ids))==len(ids) and selected.ndim==1
            and len(selected)==receipt["selected_faces"]>0
            and len(np.unique(selected))==len(selected) and np.isin(selected,ids).all(),
            "FIELD_NATIVE_GEOMETRY")
    mask=np.isin(ids,selected)
    return v,f,ids,mask


def winding(points, triangles):
    u=triangles[None]-points[:,None,None,:]
    a,b,c=u.transpose(2,0,1,3)
    na,nb,nc=(np.linalg.norm(x,axis=-1) for x in (a,b,c))
    num=np.einsum("qti,qti->qt",a,np.cross(b,c))
    den=na*nb*nc+(a*b).sum(-1)*nc+(b*c).sum(-1)*na+(c*a).sum(-1)*nb
    return (2*np.arctan2(num,den)).sum(1)/(4*np.pi)


def signed_probe_candidate(vertices, faces, *, max_faces=64, pair_budget=32768, backend='cpu'):
    require(type(max_faces) is int and max_faces>0,"FIELD_SIGN_PROBE_BUDGET")
    require(type(pair_budget) is int and pair_budget>0,"FIELD_PAIR_BUDGET")
    require(backend in ('cpu','cuda'),'SCOPE_BACKEND')
    udf_fn,wind_fn=triangle_union_udf,winding
    if backend=='cuda':
        from functools import partial
        from .component_distance_cuda_v1 import triangle_union_udf_tensor_v1
        from .scope_geometry_tensor_v1 import winding_tensor_v1
        udf_fn=partial(triangle_union_udf_tensor_v1,device='cuda')
        wind_fn=partial(winding_tensor_v1,device='cuda',pair_budget=pair_budget)
    mesh=trimesh.Trimesh(vertices=vertices,faces=faces,process=False)
    mesh.remove_unreferenced_vertices()
    require(mesh.is_volume and np.isfinite(mesh.volume) and mesh.volume>0
            and (mesh.area_faces>0).all(),"FIELD_SIGN_CLOSED_VOLUME_REQUIRED")
    scale=float(np.min(mesh.extents))
    require(scale>0,"FIELD_SIGN_SCALE")
    ix=np.linspace(0,len(mesh.faces)-1,min(max_faces,len(mesh.faces)),dtype=int)
    centers=mesh.triangles_center[ix]; normals=mesh.face_normals[ix]
    eps=scale*.005
    p=np.concatenate((centers-normals*eps,centers+normals*eps))
    chunk=max(1,pair_budget//max(1,len(mesh.faces)))
    # Winding is evaluated in triangle blocks too; no shell-count budget.
    wind=np.concatenate([sum((wind_fn(p[i:i+chunk],mesh.triangles[j:j+pair_budget])
                               for j in range(0,len(mesh.faces),pair_budget)))
                         for i in range(0,len(p),chunk)])
    d=udf_fn(p,mesh.triangles,pair_budget=pair_budget)
    inside=np.abs(wind-1)<1e-5
    outside=np.abs(wind)<1e-5
    valid=(inside|outside)&(d>1e-9*scale)
    require((inside&valid).any() and (outside&valid).any(),"FIELD_SIGN_BOTH_SIGNS_REQUIRED")
    signed=np.zeros_like(d)
    signed[valid]=np.where(inside[valid],-d[valid],d[valid])
    return dict(query_reference_yup=p,udf=d,sdf=signed,sdf_numeric_candidate=valid,
                winding=wind,trainer_mask=np.zeros(len(d),bool))


