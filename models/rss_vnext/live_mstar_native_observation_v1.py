from __future__ import annotations

"""Loss-only, current-step source observations of a student Mstar.

A matched component is a training hypothesis, not independently verified
candidate identity. The closest-triangle observation is derived afresh
from the current Mstar; no cached transport, no registry admission minted.
Source samples, native labels and association never enter inference inputs.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import Tensor
from .skin_surface_measure_loss_v1 import surface_skin_smooth_l1_v1
from .qualified_material_address_v1 import (
    LEGACY,QMAS,MaterialAddressStatusV1,MaterialProjectionBudgetV1,
    infer_material_addresses_v1,
)

@dataclass(frozen=True)
class LiveMStarObservationV1:
    candidate_face_ids:Tensor
    barycentric:Tensor
    accepted:Tensor
    # A local geometric inference is never a verified material address.
    address_status:Tensor | None = None

@torch.no_grad()
def propose_live_mstar_observation_v1(*,candidate_xyz,candidate_faces,
        candidate_face_components,source_xyz,source_normals,source_components,
        student_to_native,max_distance_ratio=.02,min_normal_dot=.5,source_span,
        policy=LEGACY,address_scope="SURFACE"):
    import trimesh
    if (policy not in (LEGACY,QMAS) or address_scope not in ("SURFACE","FACE")
        or candidate_xyz.ndim!=2 or candidate_xyz.shape[-1]!=3
        or candidate_faces.ndim!=2 or candidate_faces.shape[-1]!=3
        or candidate_faces.dtype!=torch.long or not len(candidate_faces)
        or candidate_face_components.shape!=(len(candidate_faces),)
        or candidate_face_components.dtype!=torch.long
        or source_xyz.ndim!=2 or source_xyz.shape[-1]!=3
        or source_normals.shape!=source_xyz.shape
        or source_components.shape!=(len(source_xyz),)
        or source_components.dtype!=torch.long or not len(source_xyz)
        or not isinstance(student_to_native,tuple) or not student_to_native
        or len(set(student_to_native))!=len(student_to_native)
        or set(candidate_face_components.unique().tolist())!=set(range(len(student_to_native)))
        or not set(source_components.unique().tolist()).issubset(student_to_native)
        or not 0<max_distance_ratio<=.07 or not 0<=min_normal_dot<=1
        or not np.isfinite(source_span) or source_span<=0
        or int(candidate_faces.min())<0 or int(candidate_faces.max())>=len(candidate_xyz)
        or any(t.device!=candidate_xyz.device for t in (
            candidate_faces,candidate_face_components,source_xyz,source_normals,source_components))
        or not all(bool(torch.isfinite(t).all()) for t in (candidate_xyz,source_xyz,source_normals))):
        raise ValueError("RSS_VNEXT_LIVE_MSTAR_OBSERVATION_DOMAIN")
    v=candidate_xyz.detach().double().cpu().numpy()
    f=candidate_faces.cpu().numpy()
    c=candidate_face_components.cpu().numpy()
    x=source_xyz.detach().double().cpu().numpy()
    n=source_normals.detach().double().cpu().numpy()
    sc=source_components.cpu().numpy()
    ids=np.full(len(x),-1,dtype=np.int64)
    bary=np.zeros((len(x),3),dtype=np.float64)
    status=np.full(len(x),MaterialAddressStatusV1.NO_SUPPORT,dtype=np.int64)
    budget=MaterialProjectionBudgetV1()
    for student,native in enumerate(student_to_native):
        rows=np.flatnonzero(sc==native)
        face_ids=np.flatnonzero(c==student)
        if not len(rows):
            continue
        if policy==QMAS:
            local,bc,reason=infer_material_addresses_v1(
                vertices=v,faces=f[face_ids],points=x[rows],normals=n[rows],
                distance_limit=source_span*max_distance_ratio,min_normal_dot=min_normal_dot,
                source_span=source_span,scope=address_scope,budget=budget,
            )
            status[rows]=reason
            keep=local>=0
            ids[rows[keep]]=face_ids[local[keep]]
            bary[rows[keep]]=bc[keep]
            continue
        mesh=trimesh.Trimesh(vertices=v,faces=f[face_ids],process=False)
        finder=(trimesh.proximity.closest_point_naive if len(face_ids)<=128
                else trimesh.proximity.closest_point)
        for start in range(0,len(rows),128):
            ix=rows[start:start+128]
            # No O(V*F) fallback for large real meshes.
            close,dist,local=finder(mesh,x[ix])
            fi=face_ids[local]
            tri=v[f[fi]]
            normal=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
            area=np.linalg.norm(normal,axis=-1)
            nn=np.linalg.norm(n[ix],axis=-1)
            cosine=(normal*n[ix]).sum(-1)/np.maximum(area*nn,1.e-20)
            bc=trimesh.triangles.points_to_barycentric(tri,close)
            ok=(np.isfinite(dist)&np.isfinite(bc).all(-1)&
                (dist<=source_span*max_distance_ratio)&(area>1.e-11)&
                (nn>1.e-8)&(cosine>=min_normal_dot)&
                (bc>=-1.e-6).all(-1)&(bc<=1+1.e-6).all(-1))
            selected=ix[ok]
            ids[selected]=fi[ok]
            weights=np.clip(bc[ok],0,1)
            bary[selected]=weights/np.maximum(weights.sum(-1,keepdims=True),1.e-12)
    device=candidate_xyz.device
    return LiveMStarObservationV1(
        torch.as_tensor(ids,device=device),
        torch.as_tensor(bary,device=device,dtype=(torch.float64 if candidate_xyz.dtype==torch.float64 else torch.float32)),
        torch.as_tensor(ids>=0,device=device),
        torch.as_tensor(status,device=device) if policy==QMAS else None,
    )

def live_mstar_skin_observation_loss_v1(*,support,candidate_faces,
                                      candidate_skin,target_skin,source_mass):
    mask=support.accepted
    if (candidate_skin.ndim!=3 or candidate_skin.shape[0]!=1
        or target_skin.shape!=(1,len(mask),candidate_skin.shape[-1])
        or source_mass.shape!=(len(mask),) or mask.dtype!=torch.bool
        or not bool(torch.isfinite(source_mass).all())
        or bool((source_mass<0).any()) or not bool(source_mass.sum()>0)):
        raise ValueError("RSS_VNEXT_LIVE_MSTAR_SKIN_DOMAIN")
    if support.address_status is not None:
        status=support.address_status
        if (status.shape!=mask.shape or status.dtype!=torch.long
            or status.device!=mask.device
            or bool(((status<0)|(status>int(MaterialAddressStatusV1.NORMAL_MISMATCH))).any())
            or not torch.equal(mask,status==int(MaterialAddressStatusV1.INFERRED_LOCAL))):
            raise ValueError("RSS_VNEXT_QMAS_ADDRESS_STATUS_DRIFT")
    ids=support.candidate_face_ids
    bary=support.barycentric
    if (ids.shape!=mask.shape or ids.dtype!=torch.long
        or bary.shape!=(len(mask),3) or not bary.is_floating_point()
        or ids.device!=mask.device or bary.device!=mask.device
        or not torch.equal(mask,ids>=0)
        or bool((ids[mask]>=len(candidate_faces)).any())
        or not bool(torch.isfinite(bary).all())
        or bool((bary[mask]<0).any())
        or not bool(torch.allclose(bary[mask].float().sum(-1),
            torch.ones_like(bary[mask,0],dtype=torch.float32),atol=1.e-6,rtol=0.))):
        raise ValueError("RSS_VNEXT_LIVE_MSTAR_ADDRESS_DRIFT")
    mass=source_mass.detach()
    coverage=mass[mask].sum()/mass.sum()
    if not bool(mask.any()) or not bool(coverage>0):
        # No correspondence -> no derived loss; native R3 remains active.
        return None,coverage
    tri=candidate_faces[support.candidate_face_ids[mask]]
    bary=support.barycentric[mask].detach().float()
    predicted=sum(candidate_skin[:,tri[:,k]].float()*bary[None,:,k,None] for k in range(3))
    # Coverage-weight the accepted subset, rather than amplify a tiny
    # surviving patch to full-character weight.
    loss=coverage*surface_skin_smooth_l1_v1(
        predicted,target_skin[:,mask],mass[None,mask])
    return loss,coverage
