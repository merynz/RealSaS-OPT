"""Explicit parent-local rotation control for native TRS.

This is an execution primitive, not legal DOF permission. Apply a proper
left delta to local R and retain T, S, the graph and inverse binds.
The induced world-space transform is generally affine, not SO(3).
"""
import torch
from torch import Tensor
import torch.nn.functional as F
from .native_local_trs_pose_v1 import native_local_trs_worlds_v1


def parent_rotation_delta_v1(axis:Tensor,radians:Tensor):
    if (axis.shape[-1:]!=(3,) or axis.shape[:-1]!=radians.shape
            or axis.device!=radians.device or axis.dtype!=radians.dtype
            or axis.dtype not in (torch.float32,torch.float64)
            or not bool(torch.isfinite(axis).all() and torch.isfinite(radians).all())
            or not bool(((axis.norm(dim=-1)-1).abs()<1e-5).all())):
        raise ValueError("NATIVE_PARENT_CONTROL_AXIS_DOMAIN")
    x,y,z=axis.unbind(-1);o=torch.zeros_like(x)
    K=torch.stack((o,-z,y,z,o,-x,-y,x,o),-1).reshape(*x.shape,3,3)
    I=torch.eye(3,dtype=axis.dtype,device=axis.device)
    return I+radians.sin()[...,None,None]*K+(1-radians.cos())[...,None,None]*(K@K)


def native_parent_rotation_control_v1(parents,translation:Tensor,rotation6d:Tensor,logscale:Tensor,
        *,action:int,axis_parent:Tensor,radians:Tensor):
    """Explicit candidate intervention, same state shape, no global axes guess.

    Caller supplies a reviewed parent-local directed axis. A numeric
    intervention does not imply a permitted angle, physical limit or
    runtime authorization. The original arrays are never mutated.
    """
    j=len(parents);shape=translation.shape[:-2]
    if (type(action) is not int or not 0<=action<j or parents[action]<0
            or translation.shape!=shape+(j,3) or rotation6d.shape!=shape+(j,6)
            or logscale.shape!=shape+(j,3) or axis_parent.shape!=shape+(3,)
            or radians.shape!=shape
            or any(t.dtype!=translation.dtype or t.device!=translation.device
                for t in (rotation6d,logscale,axis_parent,radians))):
        raise ValueError("NATIVE_PARENT_CONTROL_DOMAIN")
    d=parent_rotation_delta_v1(axis_parent,radians)
    a,b=rotation6d[...,action,:].split(3,-1)
    u=F.normalize(a,dim=-1);v=b-(u*b).sum(-1,keepdim=True)*u
    if not bool((a.norm(dim=-1)>1e-6).all() and (v.norm(dim=-1)>1e-6).all()):
        raise ValueError("NATIVE_PARENT_CONTROL_ROTATION")
    v=F.normalize(v,dim=-1)
    updated=torch.cat(((d@u[...,None]).squeeze(-1),(d@v[...,None]).squeeze(-1)),-1)
    out=torch.cat((rotation6d[...,:action,:],updated[...,None,:],rotation6d[...,action+1:,:]),-2)
    worlds=native_local_trs_worlds_v1(parents,translation,out,logscale)
    return dict(rotation6d=out,worlds=worlds)


def parent_delta_in_chart_v1(parent_linear:Tensor,delta:Tensor):
    """Conjugation, NOT the polar/SO(3) approximation of the parent."""
    if (parent_linear.shape!=delta.shape or parent_linear.shape[-2:]!=(3,3)
            or parent_linear.dtype!=delta.dtype or parent_linear.device!=delta.device
            or not bool(torch.isfinite(parent_linear).all() and torch.isfinite(delta).all())
            or not bool((torch.linalg.det(parent_linear.double())>0).all())
            or not bool((torch.linalg.cond(parent_linear.double())<=1e8).all())):
        raise ValueError("NATIVE_PARENT_CONTROL_AFFINE_DOMAIN")
    eye=torch.eye(3,device=delta.device,dtype=delta.dtype)
    if not (torch.allclose(delta.transpose(-1,-2)@delta,eye.expand_as(delta),atol=2e-6,rtol=0)
            and bool((torch.linalg.det(delta.double())>0).all())):
        raise ValueError("NATIVE_PARENT_CONTROL_DELTA_DOMAIN")
    return torch.linalg.solve(parent_linear.transpose(-1,-2),
        (parent_linear@delta).transpose(-1,-2)).transpose(-1,-2)


def native_parent_frame_trial_v1(parents,translation:Tensor,rotation6d:Tensor,logscale:Tensor,
        *,parent_control_frame_6d:Tensor,reviewed_candidate_mask:Tensor,action:int,radians:Tensor):
    """Explicit diagnostic consumer of the typed parent-frame readout.

    The mask is external reviewed candidate evidence, NOT inferred by
    thresholding a learned vector. No generated control or legal DOF
    authorization. Use only the directed first axis of a proper frame.
    """
    j=len(parents);shape=translation.shape[:-2]
    if (type(action) is not int or not 0<=action<j or parents[action]<0
            or reviewed_candidate_mask.shape!=(j,) or reviewed_candidate_mask.dtype!=torch.bool
            or reviewed_candidate_mask.device!=translation.device
            or not bool(reviewed_candidate_mask[action])
            or parent_control_frame_6d.shape!=shape+(j,6)
            or parent_control_frame_6d.dtype!=translation.dtype
            or parent_control_frame_6d.device!=translation.device):
        raise ValueError("NATIVE_PARENT_FRAME_TRIAL_REVIEW_HOLD")
    a,b=parent_control_frame_6d[...,action,:].split(3,-1)
    if not bool(torch.isfinite(a).all() and torch.isfinite(b).all() and (a.norm(dim=-1)>1e-6).all()):
        raise ValueError("NATIVE_PARENT_FRAME_TRIAL_BASIS_HOLD")
    u=F.normalize(a,dim=-1)
    v=b-(b*u).sum(-1,keepdim=True)*u
    if not bool((v.norm(dim=-1)>1e-6).all()):
        raise ValueError("NATIVE_PARENT_FRAME_TRIAL_BASIS_HOLD")
    return native_parent_rotation_control_v1(parents,translation,rotation6d,logscale,
        action=action,axis_parent=u,radians=radians)
