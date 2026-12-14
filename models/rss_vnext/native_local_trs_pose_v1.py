"""Native local TRS execution on existing parent-first action graph.

No source-dependent operation in execution; caller provides local TRS and
inverse bind. Factorization is evidence generation, not training admission.
"""
import torch
from torch import Tensor
import torch.nn.functional as F


def _parents(parents):
    if (type(parents) is not tuple or not parents
            or any(type(p) is not int or p < -1 or p >= i for i,p in enumerate(parents))):
        raise ValueError('NATIVE_TRS_GRAPH_HOLD')
    return len(parents)


def factor_native_local_trs_v1(worlds:Tensor,parents:tuple[int,...],*,tolerance:float=1e-7):
    """Recover local T, proper R and positive diagonal S; never project shear."""
    j=_parents(parents)
    if (worlds.shape[-3:]!=(j,4,4) or not worlds.is_floating_point()
            or not bool(torch.isfinite(worlds).all()) or not 0<tolerance<=1e-7
            or not torch.equal(worlds[...,3,:],worlds.new_tensor([0,0,0,1]).expand_as(worlds[...,3,:]))):
        raise ValueError('NATIVE_TRS_WORLD_HOLD')
    w=worlds.double();local=[]
    for i,p in enumerate(parents):
        l=w[...,i,:,:] if p==-1 else torch.linalg.solve(w[...,p,:,:],w[...,i,:,:])
        local.append(l)
    L=torch.stack(local,-3);a=L[...,:3,:3];s=a.norm(dim=-2)
    if bool((s<=1e-12).any()) or bool((s.max(-1).values/s.min(-1).values>1e8).any()):
        raise ValueError('NATIVE_TRS_SCALE_HOLD')
    r=a/s.unsqueeze(-2);eye=torch.eye(3,device=w.device,dtype=w.dtype)
    if bool((torch.linalg.det(r)<=0).any()) or bool(((r.transpose(-1,-2)@r-eye).abs()>tolerance).any()):
        raise ValueError('NATIVE_TRS_NONTRS_HOLD')
    return dict(translation=L[...,:3,3],rotation6d=torch.cat((r[...,0],r[...,1]),-1),logscale=s.log())


def native_local_trs_worlds_v1(parents:tuple[int,...],translation:Tensor,rotation6d:Tensor,logscale:Tensor):
    """Differentiable native TRS FK; nonroot translation and scale preserved."""
    j=_parents(parents);shape=translation.shape[:-2]
    if (translation.shape!=shape+(j,3) or rotation6d.shape!=shape+(j,6) or logscale.shape!=shape+(j,3)
            or any(t.device!=translation.device or not t.is_floating_point() or not bool(torch.isfinite(t).all())
                   for t in (translation,rotation6d,logscale))):
        raise ValueError('NATIVE_TRS_PARAMETER_HOLD')
    dtype=torch.float64 if translation.dtype==torch.float64 else torch.float32
    with torch.autocast(device_type=translation.device.type,enabled=False):
        t=translation.to(dtype);a,b=rotation6d.to(dtype).split(3,-1);s=logscale.to(dtype)
        if bool((a.norm(dim=-1)<1e-6).any()) or bool((s.abs()>18).any()):
            raise ValueError('NATIVE_TRS_ROTATION_SCALE_HOLD')
        u=F.normalize(a,dim=-1);v=b-(u*b).sum(-1,keepdim=True)*u
        if bool((v.norm(dim=-1)<1e-6).any()):raise ValueError('NATIVE_TRS_ROTATION_SCALE_HOLD')
        v=F.normalize(v,dim=-1);R=torch.stack((u,v,torch.cross(u,v,dim=-1)),-1)
        local=torch.cat((R*s.exp().unsqueeze(-2),t.unsqueeze(-1)),-1)
        local=torch.cat((local,local.new_tensor([0,0,0,1]).expand(shape+(j,1,4))),-2)
        worlds=[]
        for i,p in enumerate(parents):worlds.append(local[...,i,:,:] if p==-1 else worlds[p]@local[...,i,:,:])
        result=torch.stack(worlds,-3)
        if not bool(torch.isfinite(result).all()):raise ValueError('NATIVE_TRS_NUMERIC_HOLD')
        return result


def native_local_trs_skin_matrices_v1(parents,translation,rotation6d,logscale,inverse_bind):
    """Existing LBS matrix ABI, no new mesh/skin format. Bind may be affine."""
    w=native_local_trs_worlds_v1(parents,translation,rotation6d,logscale)
    if (inverse_bind.shape!=(len(parents),4,4) or inverse_bind.device!=w.device
            or not inverse_bind.is_floating_point() or not bool(torch.isfinite(inverse_bind).all())
            or not torch.equal(inverse_bind[:,3],inverse_bind.new_tensor([0,0,0,1]).expand(len(parents),4))
            or bool((torch.linalg.det(inverse_bind[:,:3,:3].double())<=0).any())):
        raise ValueError('NATIVE_TRS_BIND_HOLD')
    return w@inverse_bind.to(w.dtype)
