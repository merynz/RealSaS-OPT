"""Independent sampled same-H support court on generated candidate geometry.

A deterministic shifted lattice compares the existing UDF head to exact
nearest-triangle distance (unsigned). This catches missing/excess support
at these probes, NOT unseen/coincident multiplicity or full coverage.
No source data, semantic labels, learned component slots or signed admission.
"""
from __future__ import annotations
import numpy as np
import torch
from torch.nn import functional as F
from .adaptive_udf_band_v2 import adaptive_udf_band_v2

@torch.no_grad()
def audit_same_h_mesh_support_v2(*,model,state,xyz,faces,depth,probe_axis=11,query_chunk=128,band_probe_budget=768):
    if (type(depth) is not int or not 3<=depth<=8
        or type(probe_axis) is not int or not 3<=probe_axis<=17
        or type(query_chunk) is not int or not 1<=query_chunk<=256
        or type(band_probe_budget) is not int or not 64<=band_probe_budget<=4096
        or xyz.ndim!=3 or xyz.shape[0]!=1 or xyz.shape[-1]!=3
        or faces.ndim!=2 or faces.shape[-1]!=3 or faces.dtype!=torch.long
        or not len(faces) or faces.min()<0 or faces.max()>=xyz.shape[1]
        or not torch.isfinite(xyz).all()):
        raise ValueError("GLOBAL_UDF_SUPPORT_INPUT")
    if len(faces)>400000:
        raise ValueError("GLOBAL_UDF_SUPPORT_RESOURCE_ABSTAIN")
    try:
        import trimesh
        import rtree
    except ImportError as exc:
        raise ValueError("GLOBAL_UDF_SUPPORT_BACKEND_REQUIRED") from exc
    scene=state.scene_triplanes
    # Off-grid deterministic interior probes, independent of mesh vertices.
    # Add both sides of selected face centroids to inspect thin surfaces.
    a=-1.+(np.arange(probe_axis)+.371)*2/probe_axis
    grid=np.stack(np.meshgrid(a,a,a,indexing="ij"),-1).reshape(-1,3)
    v=xyz[0].detach().double().cpu().numpy()
    f=faces.detach().cpu().numpy()
    ids=np.linspace(0,len(f)-1,min(128,len(f)),dtype=np.int64)
    tri=v[f[ids]]
    c=tri.mean(1)
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    norm=np.linalg.norm(n,axis=-1)
    n=n/np.maximum(norm[:,None],1e-15)
    step=2./(2**depth)
    def field(p):
        values=[]
        for i in range(0,len(p),query_chunk):
            q=torch.as_tensor(p[i:i+query_chunk],device=scene.device,dtype=scene.dtype)
            val=F.softplus(model.udf(model.iris.query(scene,q[None])["H"])).reshape(-1)
            if val.shape!=(len(q),) or not torch.isfinite(val).all():
                raise ValueError("GLOBAL_UDF_SUPPORT_FIELD")
            values.append(val.detach().double().cpu().numpy())
        return np.concatenate(values)
    # Field-directed independent dyadic probes, not a source/mesh inventory.
    # A bounded diagnostic can sample only a subset. Count that explicitly.
    audit_depth=min(depth,5)
    cells,band=adaptive_udf_band_v2(field,depth=audit_depth,halo_cells=.5,
        max_queries=50000,max_cells=40000,query_chunk=query_chunk)
    audit_step=2./2**audit_depth
    chosen=np.linspace(0,len(cells)-1,min(len(cells),band_probe_budget),dtype=np.int64)
    seeds=-1.+(cells[chosen]+.5)*audit_step
    u=field(seeds);eps=audit_step/8
    directions=np.eye(3)*eps
    grad=np.stack([(field(seeds+e)-field(seeds-e))/(2*eps) for e in directions],axis=1)
    projected=seeds-u[:,None]*grad
    in_domain=(abs(projected)<=1).all(1)
    valid=np.zeros(len(seeds),dtype=bool)
    if in_domain.any():
        valid[in_domain]=(abs(np.linalg.norm(grad[in_domain],axis=1)-1)<=.2)&(field(projected[in_domain])<=audit_step*.1)
    probes=np.concatenate((grid,seeds,projected[valid],c,np.clip(c+n*step*.37,-1,1),np.clip(c-n*step*.37,-1,1)))
    mesh=trimesh.Trimesh(vertices=v,faces=f,process=False)
    fd=[];md=[]
    try:
        for i in range(0,len(probes),query_chunk):
            p=probes[i:i+query_chunk]
            q=torch.as_tensor(p,device=scene.device,dtype=scene.dtype)
            val=F.softplus(model.udf(model.iris.query(scene,q[None])["H"])).reshape(-1)
            if val.shape!=(len(p),) or not torch.isfinite(val).all():
                raise ValueError("GLOBAL_UDF_SUPPORT_FIELD")
            _,d,_=trimesh.proximity.closest_point(mesh,q.detach().double().cpu().numpy())
            fd.append(val.detach().double().cpu().numpy());md.append(d)
    except (RuntimeError,ValueError,MemoryError) as exc:
        raise ValueError("GLOBAL_UDF_SUPPORT_QUERY_ABSTAIN") from exc
    a,b=np.concatenate(fd),np.concatenate(md)
    if not np.isfinite(b).all() or (b<0).any():
        raise ValueError("GLOBAL_UDF_SUPPORT_DISTANCE")
    delta=b-a
    # Research policy: one cell diagonal. Not a qualified physical tolerance.
    tol=float(np.sqrt(3)*step)
    missing=int((delta>tol).sum());extra=int((delta<-tol).sum())
    return dict(status="SAMPLED_AGREEMENT_ONLY" if not (missing or extra) else "SAMPLED_DISAGREEMENT_HOLD",
        probes=len(probes),lattice_probes=len(grid),band_depth=audit_depth,
        band_cells=len(cells),band_seed_probes=len(seeds),band_projected_probes=int(valid.sum()),
        band_projection_rejected=int((~valid).sum()),band_center_queries=band['center_queries'],
        missing_support_probes=missing,extra_support_probes=extra,
        max_missing_distance=float(max(0.,delta.max())),max_extra_distance=float(max(0.,-delta.min())),
        tolerance=tol,inventory_complete=False,signed_field_admission=False,
        product_admission_claimed=False)
