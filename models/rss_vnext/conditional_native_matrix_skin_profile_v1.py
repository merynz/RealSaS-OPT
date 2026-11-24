from __future__ import annotations

"""Training-only conditional LBS profile on qualified same-M* pose addresses.

The inner problem is convex over the FULL joint simplex, with a native
weight anchor. This is a relaxation of sparse/FSQ production feasibility.
Source matrices are fixed: no claim about predicted FK or AXIS attribution.
A Frank-Wolfe dual gap brackets the unknown global optimum. Never equate a
finite-iteration objective with irreducible representation error.
"""
from dataclasses import dataclass

import torch
from torch import Tensor

from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1

SCHEMA = "RSSvNext.ConditionalNativeMatrixSkinProfile.v1"
ANCHOR = .01
MAX_VERTICES = 1024
MAX_DESIGN_ELEMENTS = 2_000_000
ITERATIONS = 64


@dataclass(frozen=True)
class ConditionalSkinProfileV1:
    prediction_gap_loss: Tensor
    prediction_value: Tensor
    optimum_lower: Tensor
    optimum_upper: Tensor
    solver_gap: Tensor
    sampled_area_fraction: Tensor
    sampled_vertices: int


def conditional_native_matrix_skin_profile_v1(
    *, rest: Tensor, faces: Tensor, predicted_skin: Tensor,
    native_skin: Tensor, matrices: Tensor, target: Tensor, mask: Tensor,
) -> ConditionalSkinProfileV1:
    """Only the student skin is live; geometry and matrix design are detached.

    A bounded deterministic subset of positive-area, pose-qualified vertices
    is used; the bounds apply to this sampled objective, not the full asset.
    Native support is not treated as an exhaustive joint mask.
    """
    if (rest.ndim!=3 or rest.shape[0]!=1 or rest.shape[-1]!=3
        or predicted_skin.ndim!=3 or predicted_skin.shape[:2]!=rest.shape[:2]
        or native_skin.shape!=predicted_skin.shape
        or matrices.ndim!=5 or matrices.shape[0]!=1
        or matrices.shape[2:]!=(predicted_skin.shape[-1],4,4)
        or target.shape!=(1,matrices.shape[1],rest.shape[1],3)
        or mask.shape!=target.shape[:-1] or mask.dtype!=torch.bool
        or any(t.device!=rest.device for t in (faces,predicted_skin,native_skin,matrices,target,mask))
        or any(not t.is_floating_point() or not bool(torch.isfinite(t).all())
               for t in (rest,predicted_skin,native_skin,matrices,target))
        or predicted_skin.shape[-1]<1 or matrices.shape[1]<1):
        raise ValueError("RSS_VNEXT_PROFILED_SKIN_DOMAIN")
    dtype=torch.float64 if predicted_skin.dtype==torch.float64 else torch.float32
    with torch.autocast(device_type=rest.device.type,enabled=False):
        pred=predicted_skin[0].to(dtype)
        native=native_skin.detach()[0].to(dtype)
        for w in (pred.detach(),native):
            if bool((w< -1.e-7).any()) or not bool(((w.sum(-1)-1).abs()<2.e-3).all()):
                raise ValueError("RSS_VNEXT_PROFILED_SKIN_SIMPLEX")
        pred=pred.clamp_min(0)
        pred=pred/pred.sum(-1,keepdim=True)
        native=native.clamp_min(0)
        native=native/native.sum(-1,keepdim=True)
        mass=tessa_vertex_surface_mass_v1(rest,faces)[0].to(dtype)
        ids=torch.where(mask[0].any(0)&(mass>0))[0]
        if not ids.numel():
            raise ValueError("RSS_VNEXT_PROFILED_SKIN_NO_QUALIFIED_AREA")
        if ids.numel()>MAX_VERTICES:
            ids=ids[torch.linspace(0,ids.numel()-1,MAX_VERTICES,device=ids.device).round().long()]
        area=mass[ids].sum()
        qmass=mass[ids]/area
        x=rest.detach()[0].to(dtype)
        scale=(x.amax(0)-x.amin(0)).norm().clamp_min(1.e-6)
        m=matrices.detach()[0,:,:,:3,:].to(dtype)
        y=target.detach()[0].to(dtype)
        p,j=m.shape[:2]
        if p*j*3>MAX_DESIGN_ELEMENTS:
            raise ValueError("RSS_VNEXT_PROFILED_SKIN_DESIGN_CAPACITY")
        chunk=max(1,min(64,MAX_DESIGN_ELEMENTS//(p*j*3)))
        values=[]; uppers=[]; gaps=[]
        for offset in range(0,len(ids),chunk):
            ix=ids[offset:offset+chunk]
            with torch.no_grad():
                h=torch.cat((x[ix],torch.ones_like(x[ix,:1])),dim=-1)
                # [vertex, pose, output-coordinate, joint]
                A=torch.einsum("pjdc,vc->vpdj",m,h)
                valid=mask[0,:,ix].T.to(dtype)
                factor=(valid/valid.sum(-1,keepdim=True)).sqrt()/scale
                A=(A*factor[:,:,None,None]).reshape(len(ix),p*3,j)
                yy=(y[:,ix].transpose(0,1)*factor[:,:,None]).reshape(len(ix),p*3)
                nn=native[ix]
                def residual(w):
                    return torch.bmm(A,w.unsqueeze(-1)).squeeze(-1)-yy
                def value(w):
                    return residual(w).square().sum(-1)+ANCHOR*(w-nn).square().sum(-1)
                pp=pred[ix].detach()
                w=torch.where((value(pp)<=value(nn))[:,None],pp,nn)
                for _ in range(ITERATIONS):
                    e=residual(w)
                    g=2*(torch.bmm(A.transpose(1,2),e.unsqueeze(-1)).squeeze(-1)+ANCHOR*(w-nn))
                    corner=torch.zeros_like(w).scatter_(1,g.argmin(-1,keepdim=True),1.)
                    d=corner-w
                    ad=torch.bmm(A,d.unsqueeze(-1)).squeeze(-1)
                    descent=-(g*d).sum(-1)
                    curvature=2*(ad.square().sum(-1)+ANCHOR*d.square().sum(-1))
                    step=(descent/curvature.clamp_min(torch.finfo(dtype).tiny)).clamp(0,1)
                    w=w+step[:,None]*d
                e=residual(w)
                g=2*(torch.bmm(A.transpose(1,2),e.unsqueeze(-1)).squeeze(-1)+ANCHOR*(w-nn))
                dual=((g*w).sum(-1)-g.min(-1).values).clamp_min(0)
                upper=value(w)
            # A and the source target are constants. Backpropagation reaches
            # the SAME production skin tensor, not the iterative solver.
            # Contract joints BEFORE point evaluation, so autograd does not
            # retain the full [vertex,pose,coordinate,joint] oracle design.
            blended=torch.einsum("vj,pjdc->vpdc",pred[ix],m)
            posed=torch.einsum("vpdc,vc->vpd",blended,h)
            pv=((posed-y[:,ix].transpose(0,1))*factor[:,:,None]).square().sum((1,2))
            pv=pv+ANCHOR*(pred[ix]-nn).square().sum(-1)
            values.append(pv)
            uppers.append(upper)
            gaps.append(dual)
        pv=torch.cat(values)
        ub=torch.cat(uppers)
        dg=torch.cat(gaps)
        lo=(ub-dg).clamp_min(0)
        loss=(qmass*(pv-ub).clamp_min(0)).sum()
        result=ConditionalSkinProfileV1(
            loss,(qmass*pv.detach()).sum(),(qmass*lo).sum(),
            (qmass*ub).sum(),(qmass*dg).sum(),area.detach(),int(ids.numel()),
        )
        if any(not bool(torch.isfinite(t).all()) for t in (
            result.prediction_gap_loss,result.prediction_value,result.optimum_lower,
            result.optimum_upper,result.solver_gap,result.sampled_area_fraction,
        )):
            raise ValueError("RSS_VNEXT_PROFILED_SKIN_NONFINITE")
        return result
