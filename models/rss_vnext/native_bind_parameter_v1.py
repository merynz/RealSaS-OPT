"""Invertible affine bind parameters; static chart shear is not a control DOF."""
import torch
import torch.nn.functional as F
from torch import Tensor

def factor_bind_matrix_v1(bind:Tensor):
    if (bind.ndim!=3 or bind.shape[1:]!=(4,4) or not len(bind) or not bind.is_floating_point()
            or not bool(torch.isfinite(bind).all()) or not torch.equal(bind[:,3],bind.new_tensor([0,0,0,1]).expand(len(bind),4))):
        raise ValueError('NATIVE_BIND_MATRIX_HOLD')
    b=bind.double();a=b[:,:3,:3];sv=torch.linalg.svdvals(a)
    if bool((sv[:,-1]<=1e-12).any()) or bool((sv[:,0]/sv[:,-1]>1e8).any()) or bool((torch.linalg.det(a)<=0).any()):
        raise ValueError('NATIVE_BIND_CONDITION_HOLD')
    q,u=torch.linalg.qr(a);d=torch.diagonal(u,dim1=-2,dim2=-1);sign=d.sign();q=q*sign[:,None,:];u=u*sign[:,:,None];d=torch.diagonal(u,dim1=-2,dim2=-1)
    h=torch.stack((u[:,0,1]/d[:,0],u[:,0,2]/d[:,0],u[:,1,2]/d[:,1]),-1)
    return torch.cat((b[:,:3,3],q[:,:,0],q[:,:,1],d.log(),h),-1)

def realize_bind_matrix_v1(p:Tensor):
    if p.ndim!=2 or p.shape[1]!=15 or not len(p) or not p.is_floating_point() or not bool(torch.isfinite(p).all()):
        raise ValueError('NATIVE_BIND_PARAMETER_HOLD')
    t,a,b,s,h=p.split((3,3,3,3,3),-1)
    if bool((a.norm(dim=-1)<1e-6).any()) or bool((s.abs()>18).any()) or bool((h.abs()>1e4).any()):
        raise ValueError('NATIVE_BIND_PARAMETER_RANGE_HOLD')
    u=F.normalize(a,dim=-1);v=b-(u*b).sum(-1,keepdim=True)*u
    if bool((v.norm(dim=-1)<1e-6).any()):raise ValueError('NATIVE_BIND_ROTATION_HOLD')
    v=F.normalize(v,dim=-1);q=torch.stack((u,v,torch.cross(u,v,dim=-1)),-1);one=torch.ones_like(h[:,0]);zero=torch.zeros_like(one)
    upper=torch.stack((one,h[:,0],h[:,1],zero,one,h[:,2],zero,zero,one),-1).reshape(-1,3,3)
    linear=q@(s.exp()[:,:,None]*upper)
    B=torch.cat((linear,t[:,:,None]),-1);B=torch.cat((B,p.new_tensor([0,0,0,1]).expand(len(p),1,4)),1)
    if not bool(torch.isfinite(B).all()) or bool((torch.linalg.cond(linear.detach().double())>1e8).any()):raise ValueError('NATIVE_BIND_CONDITION_HOLD')
    return B

def inverse_bind_from_parameters_v1(p:Tensor):
    b=realize_bind_matrix_v1(p);inv,info=torch.linalg.inv_ex(b)
    if bool((info!=0).any()) or not bool(torch.isfinite(inv).all()):raise ValueError('NATIVE_BIND_INVERSE_HOLD')
    return torch.cat((inv[:,:3],b[:,3:]),1)
