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

@torch.no_grad()
def audit_same_h_mesh_support_v2(*,model,state,xyz,faces,depth,probe_axis=11,query_chunk=128):
    if (type(depth) is not int or not 3<=depth<=8
        or type(probe_axis) is not int or not 3<=probe_axis<=17
        or type(query_chunk) is not int or not 1<=query_chunk<=256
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
    probes=np.concatenate((grid,c,np.clip(c+n*step*.37,-1,1),np.clip(c-n*step*.37,-1,1)))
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
        probes=len(probes),missing_support_probes=missing,extra_support_probes=extra,
        max_missing_distance=float(max(0.,delta.max())),max_extra_distance=float(max(0.,-delta.min())),
        tolerance=tol,inventory_complete=False,signed_field_admission=False,
        product_admission_claimed=False)
