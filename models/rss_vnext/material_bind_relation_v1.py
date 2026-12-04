from __future__ import annotations

"""Canonical-to-bind relation inside the existing coupled material codec."""
from dataclasses import dataclass
import torch
from torch import Tensor, nn
import torch.nn.functional as F


def basis6d_v1(x: Tensor) -> Tensor:
    a,b=x.split(3,-1)
    u=F.normalize(a,dim=-1,eps=1e-8)
    v=F.normalize(b-(u*b).sum(-1,keepdim=True)*u,dim=-1,eps=1e-8)
    return torch.stack((u,v,torch.cross(u,v,dim=-1)),-1)


@dataclass(frozen=True)
class MaterialBindRelationV1:
    xyz: Tensor
    joint_xyz: Tensor
    joint_basis: Tensor


class MaterialBindRelationHeadV1(nn.Module):
    """Learn same-address bind relation; no source tensor enters decode."""
    def __init__(self,width):
        super().__init__()
        self.surface_input=nn.Linear(3,width,bias=False)
        self.joint_input=nn.Linear(9,width,bias=False)
        self.surface=nn.Linear(width,3)
        self.joint=nn.Linear(width,9)
        with torch.no_grad():
            self.surface.weight.mul_(.01)
            self.surface.bias.zero_()
            self.joint.weight.mul_(.01)
            self.joint.bias.copy_(torch.tensor([0.,0.,0.,1.,0.,0.,0.,1.,0.]))

    def encode_context(self, reference_xyz, reference_joints, bind_xyz, bind_joints, bind_basis):
        delta=bind_xyz-reference_xyz
        j=torch.cat((bind_joints-reference_joints,bind_basis[:,:,0],bind_basis[:,:,1]),-1)
        return self.surface_input(delta.to(self.surface_input.weight)),self.joint_input(j.to(self.joint_input.weight))

    def forward(self, out, reference_joints):
        if reference_joints.shape!=(out.articulation_h.shape[1],3):
            raise ValueError("MATERIAL_BIND_RELATION_JOINT_ADDRESS")
        j=self.joint(out.articulation_h[0]).float()
        b=out.xyz[0].float()+self.surface(out.surface_h[0]).float()
        return MaterialBindRelationV1(b,reference_joints.float()+j[:,:3],basis6d_v1(j[:,3:]))


def reference_skin_from_bind_relation_v1(bind, reference_joints, reference_basis):
    """G_ref G_bind^-1 for proper rigid frames; native loss may use predicted
    continuous rotations. No reference action is copied from source here."""
    r=reference_basis@bind.joint_basis.transpose(-1,-2)
    t=reference_joints-(r@bind.joint_xyz[...,None]).squeeze(-1)
    upper=torch.cat((r,t[...,None]),-1)
    return torch.cat((upper,upper.new_tensor([0.,0.,0.,1.]).expand(len(r),1,4)),1)


def require_stationary_bind_replay_v1(bind, reference_xyz, reference_joints,
                                      reference_basis, skin, bind_target, *, limits):
    """Independent stationary court. No repair, inverse or copied skin."""
    import math
    from .material_record_pose_v1 import bind_to_canonical_v1
    if (not isinstance(limits,dict) or set(limits)!={"bind_xyz","bind_joint","bind_basis","reference_cycle"}
            or any(type(v) not in (float,int) or not math.isfinite(v) or v<0 for v in limits.values())):
        raise ValueError("MATERIAL_STATIONARY_BIND_THRESHOLD")
    for r in (bind.joint_basis,reference_basis):
        eye=torch.eye(3,device=r.device,dtype=r.dtype).expand_as(r)
        if (not bool(torch.isfinite(r).all()) or
                not torch.allclose(r.transpose(-1,-2)@r,eye,atol=1e-5,rtol=0)
                or bool((torch.linalg.det(r)<=0).any())):
            raise ValueError("MATERIAL_STATIONARY_BIND_FRAME_HOLD")
    b,j,r=bind_target
    m=reference_skin_from_bind_relation_v1(bind,reference_joints,reference_basis)
    replay=bind_to_canonical_v1(bind.xyz,skin,m)
    errors=dict(bind_xyz=(bind.xyz.double()-b.double()).norm(dim=-1).max(),
                bind_joint=(bind.joint_xyz.double()-j.double()).norm(dim=-1).max(),
                bind_basis=(bind.joint_basis.double()-r.double()).norm(dim=(-1,-2)).max(),
                reference_cycle=(replay.double()-reference_xyz.double()).norm(dim=-1).max())
    if any(not bool(v<=limits[k]) for k,v in errors.items()):
        raise ValueError("MATERIAL_STATIONARY_BIND_REPLAY_HOLD")
    return errors
