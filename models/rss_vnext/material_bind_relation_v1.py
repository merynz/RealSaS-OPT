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
