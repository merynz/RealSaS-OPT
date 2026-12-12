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


@dataclass(frozen=True)
class NativeMaterialBindRelationV1:
    """One bind relation in native action order, including static affine chart.

    The 15-vector represents B, not B^-1. Neither its shear nor its scale
    is an animated control. The origin offset belongs to pose execution.
    """
    xyz: Tensor
    parameters: Tensor

    def inverse_bind(self) -> Tensor:
        from .native_bind_parameter_v1 import inverse_bind_from_parameters_v1
        with torch.autocast(device_type=self.parameters.device.type, enabled=False):
            return inverse_bind_from_parameters_v1(self.parameters)


class MaterialBindRelationHeadV1(nn.Module):
    """Learn same-address bind relation; no source tensor enters decode."""
    def __init__(self,width):
        super().__init__()
        self.surface_input=nn.Linear(3,width,bias=False)
        self.joint_input=nn.Linear(30,width,bias=False)
        self.surface=nn.Linear(width,3)
        self.joint=nn.Linear(width,15)
        with torch.no_grad():
            self.surface.weight.mul_(.01)
            self.surface.bias.zero_()
            self.joint.weight.mul_(.01)
            self.joint.bias.copy_(torch.tensor([0.,0.,0.,1.,0.,0.,0.,1.,0.,0.,0.,0.,0.,0.,0.]))

    def encode_context(self, reference_xyz, reference_joints, bind_xyz, bind_joints, bind_basis):
        delta=bind_xyz-reference_xyz
        j=torch.cat((bind_joints-reference_joints,bind_basis[:,:,0],bind_basis[:,:,1]),-1)
        # Rigid is the zero log-scale / zero shear subdomain of the same codec.
        j=F.pad(j,(0,21))
        return self.surface_input(delta.to(self.surface_input.weight)),self.joint_input(j.to(self.joint_input.weight))

    def encode_native_context(self, reference_xyz, reference_joints, bind_xyz, bind_parameters, *, reference_pose=None):
        """Encoder-side supervision only, in the exact same material/action order."""
        if (reference_xyz.ndim!=2 or reference_xyz.shape[-1]!=3 or
                bind_xyz.shape!=reference_xyz.shape or reference_joints.ndim!=2 or
                reference_joints.shape[-1]!=3 or bind_parameters.shape!=(len(reference_joints),15) or
                any(t.device!=reference_xyz.device or not t.is_floating_point() or
                    not bool(torch.isfinite(t).all()) for t in
                    (reference_xyz,reference_joints,bind_xyz,bind_parameters))):
            raise ValueError("MATERIAL_NATIVE_BIND_CONTEXT_DOMAIN")
        j=torch.cat((bind_parameters[:,:3]-reference_joints,bind_parameters[:,3:]),-1)
        # Same articulation encoder, not a second latent or motion owner.
        # The full native record path must provide the actual local chart.
        if reference_pose is None:
            j=F.pad(j,(0,15))  # isolated bind-head diagnostic only
        else:
            shapes=dict(translation=(len(j),3),rotation6d=(len(j),6),
                        logscale=(len(j),3),output_origin_offset=(3,))
            if (type(reference_pose) is not dict or
                    set(reference_pose)!=set(shapes)|{"reference_xyz"} or
                    not torch.equal(reference_pose["reference_xyz"],reference_xyz) or
                    any(reference_pose[k].shape!=shape or
                        reference_pose[k].device!=j.device or
                        not reference_pose[k].is_floating_point() or
                        not bool(torch.isfinite(reference_pose[k]).all())
                        for k,shape in shapes.items())):
                raise ValueError("MATERIAL_NATIVE_REFERENCE_CONTEXT_DOMAIN")
            j=torch.cat((j,reference_pose["translation"],reference_pose["rotation6d"],
                reference_pose["logscale"],reference_pose["output_origin_offset"][None].expand(len(j),3)),-1)
        return (self.surface_input((bind_xyz-reference_xyz).to(self.surface_input.weight)),
                self.joint_input(j.to(self.joint_input.weight)))

    def _decode(self, out, reference_joints):
        if (out.articulation_h.ndim!=3 or out.articulation_h.shape[0]!=1 or
                reference_joints.shape!=(out.articulation_h.shape[1],3)):
            raise ValueError("MATERIAL_BIND_RELATION_JOINT_ADDRESS")
        j=self.joint(out.articulation_h[0]).float()
        b=out.xyz[0].float()+self.surface(out.surface_h[0]).float()
        return b,torch.cat((reference_joints.float()+j[:,:3],j[:,3:]),-1)

    def decode_native(self, out, reference_joints):
        """Source-free affine prediction from the existing coupled latent.

        Explicit until the native TRS teacher, reference pose and runtime
        receipts are wired. No fallback from a failed affine realization.
        """
        b,p=self._decode(out,reference_joints)
        return NativeMaterialBindRelationV1(b,p)

    def forward(self, out, reference_joints):
        """Legacy rigid contract, retained for existing qualified V65 consumers."""
        b,p=self._decode(out,reference_joints)
        return MaterialBindRelationV1(b,p[:,:3],basis6d_v1(p[:,3:9]))


def native_bind_relation_terms_v1(bind, *, bind_xyz, bind_parameters, area):
    """Static same-address loss, independent of the animated pose controls.

    Targets are supervision only. The caller must bind the actual native
    teacher receipt and verify action/vertex order before invoking this loss.
    Measure rotation in SO(3), not the arbitrary lengths of the 6D vectors.
    """
    if not isinstance(bind,NativeMaterialBindRelationV1):
        raise ValueError("MATERIAL_NATIVE_BIND_LOSS_DOMAIN")
    p=bind.parameters
    if (
            bind_xyz.shape!=bind.xyz.shape or bind_parameters.shape!=p.shape or
            area.shape!=(len(bind.xyz),) or not len(area) or not len(p) or
            any(t.device!=p.device or not t.is_floating_point() or not bool(torch.isfinite(t).all())
                for t in (bind.xyz, p, bind_xyz, bind_parameters, area)) or
            bool((area<0).any()) or not bool(area.sum()>0)):
        raise ValueError("MATERIAL_NATIVE_BIND_LOSS_DOMAIN")
    from .native_bind_parameter_v1 import realize_bind_matrix_v1
    # Validate both chart domains, without projecting invalid targets to rigid.
    with torch.autocast(device_type=p.device.type,enabled=False):
        q=bind_parameters.to(p.dtype)
        realize_bind_matrix_v1(p)
        realize_bind_matrix_v1(q)
        a=area.to(bind.xyz.dtype);a=a/a.sum()
        return dict(
            bind_position=(a*(bind.xyz-bind_xyz.to(bind.xyz.dtype)).square().sum(-1)).sum(),
            bind_joint_position=F.mse_loss(p[:,:3],q[:,:3]),
            bind_joint_basis=F.mse_loss(basis6d_v1(p[:,3:9]),basis6d_v1(q[:,3:9])),
            bind_logscale=F.mse_loss(p[:,9:12],q[:,9:12]),
            bind_shear=F.mse_loss(p[:,12:15],q[:,12:15]))


def lift_rigid_bind_head_state_v1(state):
    """Explicit local-state migration, NOT a stationary checkpoint receipt.

    Preserve every old parameter, initialize affine residuals to zero. The
    caller must requalify optimizer ownership and all parent-state receipts.
    Never invoke implicitly while loading a sealed V65 checkpoint.
    """
    expected={"surface_input.weight","joint_input.weight","surface.weight","surface.bias","joint.weight","joint.bias"}
    if set(state)!=expected:
        raise ValueError("MATERIAL_BIND_MIGRATION_KEYS")
    w=state["joint.weight"];e=state["joint_input.weight"];b=state["joint.bias"]
    if w.ndim!=2 or w.shape[0]!=9 or e.shape!=(w.shape[1],9) or b.shape!=(9,):
        raise ValueError("MATERIAL_BIND_MIGRATION_SHAPE")
    return {**state,"joint.weight":F.pad(w,(0,0,0,6)),
            "joint.bias":F.pad(b,(0,6)),"joint_input.weight":F.pad(e,(0,21))}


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


def validate_generated_bind_limits_v1(limits):
    import math
    if (not isinstance(limits,dict) or set(limits)!={"reference_cycle","rigid_local_offset"}
            or any(type(v) not in (int,float) or not math.isfinite(v) or v<0 for v in limits.values())):
        raise ValueError("MATERIAL_GENERATED_BIND_LIMITS_REQUIRED")


def require_generated_bind_replay_v1(bind, reference_xyz, reference_joints,
                                     reference_basis, skin, parents, *, limits):
    """Source-free rigid-FK trial court. No correction or hidden rebind.

    A reference cycle alone does not qualify the hierarchy. Compare each
    parent-local child offset too. Nonrigid/translation-capable reference
    actions need their own qualified operator, not a relaxed tolerance.
    """
    validate_generated_bind_limits_v1(limits)
    posed,matrices,errors=measure_generated_bind_replay_v1(bind,reference_xyz,reference_joints,
        reference_basis,skin,parents)
    if any(not bool(v<=limits[k]) for k,v in errors.items()):
        raise ValueError("MATERIAL_GENERATED_BIND_REPLAY_HOLD")
    return posed,matrices,errors


def measure_generated_bind_replay_v1(bind, reference_xyz, reference_joints,
                                      reference_basis, skin, parents):
    """Differentiable residuals on valid frames; no admission threshold."""
    from .material_record_pose_v1 import bind_to_canonical_v1, _parents
    j=len(reference_joints)
    _parents(parents,j)
    if (bind.xyz.shape!=reference_xyz.shape or bind.joint_xyz.shape!=(j,3)
            or reference_joints.shape!=(j,3) or bind.joint_basis.shape!=(j,3,3)
            or reference_basis.shape!=(j,3,3)):
        raise ValueError("MATERIAL_GENERATED_BIND_DOMAIN")
    for r in (bind.joint_basis,reference_basis):
        eye=torch.eye(3,device=r.device,dtype=r.dtype).expand_as(r)
        if (not bool(torch.isfinite(r).all()) or
                not torch.allclose(r.transpose(-1,-2)@r,eye,atol=1e-5,rtol=0)
                or bool((torch.linalg.det(r)<=0).any())):
            raise ValueError("MATERIAL_GENERATED_BIND_FRAME_HOLD")
    children=torch.tensor([i for i,p in enumerate(parents) if p>=0],
                           dtype=torch.long,device=reference_joints.device)
    par=torch.tensor([p for p in parents if p>=0],dtype=torch.long,device=children.device)
    b=bind.joint_xyz.double()
    a=reference_joints.double()
    local_b=(bind.joint_basis[par].double().transpose(-1,-2)@(b[children]-b[par])[...,None]).squeeze(-1)
    local_a=(reference_basis[par].double().transpose(-1,-2)@(a[children]-a[par])[...,None]).squeeze(-1)
    offset=(local_a-local_b).norm(dim=-1)
    if not bool(torch.isfinite(offset).all()):
        raise ValueError("MATERIAL_GENERATED_BIND_NUMERIC_HOLD")
    matrices=reference_skin_from_bind_relation_v1(bind,reference_joints,reference_basis)
    posed=bind_to_canonical_v1(bind.xyz,skin,matrices)
    errors=dict(reference_cycle=(posed.double()-reference_xyz.double()).norm(dim=-1).max(),
        rigid_local_offset=offset.max() if len(offset) else a.new_zeros(()))
    if any(not bool(torch.isfinite(v)) for v in errors.values()):
        raise ValueError("MATERIAL_GENERATED_BIND_NUMERIC_HOLD")
    return posed,matrices,errors
