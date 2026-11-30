from __future__ import annotations

"""Teacher-addressed, student-pivot FK consequence for AXIS.

Native world skin rotations determine local rotation actions in a common
bind-space basis. Only the root receives the measured root displacement.
Non-root translation, scale, control frames, IK, unknown correspondence and
free-running topology are NOT certified. This is an isolated pivot objective,
not a replacement for independent native geometry/skin/pose supervision.
"""
from dataclasses import dataclass
import math
from .axis_rollout_pose_fk_v1 import source_fk_quantization_tolerance_v1

import torch
from torch import Tensor

from .humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
from models.axis.rig_program_model_v6 import RigTokenKindV6

SCHEMA="RSSvNext.TeacherAddressedStudentPivotFK.v1"


@dataclass(frozen=True)
class StudentPivotFKResultV1:
    loss: Tensor | None
    qualified_pose_count: int
    source_pose_count: int
    sampled_area_fraction: Tensor
    native_replay_max_translation_error: Tensor


def student_axis_pivots_v1(*, coord_logits, sequence, config, refinement_head=None, axis_hidden=None):
    """Hard argmax forward, soft coordinate expectation backward.

    Use preceding causal position, not the position containing the JOINT.
    Only the source joint count/order and parent graph are teacher-forced.
    """
    idx=torch.where(sequence.attention_mask[0].bool() &
                    (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
    if (coord_logits.ndim!=4 or coord_logits.shape[:2]!=sequence.kind_ids.shape
        or coord_logits.shape[0]!=1 or coord_logits.shape[2:]!=(3,config.coord_bins)
        or not len(idx) or bool((idx==0).any())):
        raise ValueError("RSS_VNEXT_STUDENT_PIVOT_LOGIT_ADDRESS")
    logits=coord_logits[0,idx-1].float()
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("RSS_VNEXT_STUDENT_PIVOT_LOGIT_NONFINITE")
    grid=config.coordinate_grid(device=logits.device,dtype=logits.dtype)
    soft=(logits.softmax(-1)*grid).sum(-1)
    coarse=logits.argmax(-1)
    if config.coordinate_policy=="CORE_TAIL_REFINED_V1":
        if refinement_head is None or axis_hidden is None or axis_hidden.shape[:2]!=sequence.kind_ids.shape:
            raise ValueError("RSS_VNEXT_REFINED_STUDENT_PIVOT_HEAD_REQUIRED")
        result=refinement_head(axis_hidden[0,idx-1],coarse)
        hard=refinement_head.straight_through_decode(result).float()
    else:
        hard=grid[coarse]
    return hard+(soft-soft.detach())


def _skin_translation(*, pivots:Tensor, rotations:Tensor,
                      parents:tuple[int,...], root_delta:Tensor)->Tensor:
    """FK in a common canonical bind basis; rotations are cumulative world R.

    Parent-transformed child pivot gives the child posed pivot, with no
    hidden per-joint translation channel. This is algebraically equivalent
    to recursive local R_parent^T R_child and bind-offset propagation.
    """
    translations=[]
    for j,parent in enumerate(parents):
        x=pivots[j]
        rotated=torch.einsum("pab,b->pa",rotations[:,j],x)
        if parent==-1:
            posed=x+(root_delta if root_delta.ndim==2 else root_delta[:,j])
        else:
            posed=torch.einsum("pab,b->pa",rotations[:,parent],x)+translations[parent]
        translations.append(posed-rotated)
    return torch.stack(translations,dim=1)


def teacher_addressed_student_pivot_fk_v1(
    *, coord_logits:Tensor, sequence, config, rest:Tensor, faces:Tensor,
    native_skin:Tensor, matrices:Tensor, mask:Tensor,
    refinement_head=None, axis_hidden=None,
)->StudentPivotFKResultV1:
    """Reuse admitted source matrices, on the exact live candidate address.

    Use detached independently admitted skin, same rest geometry on both
    sides, and fixed teacher joint identities to isolate pivot consequences.
    Unknown or non-rigid poses are excluded and counted, never zero labels.
    """
    source_xyz,parents=axis_joint_rest_from_sequence_v1(sequence,config)
    j=len(parents)
    if (rest.ndim!=3 or rest.shape[0]!=1 or rest.shape[-1]!=3
        or native_skin.shape!=(1,rest.shape[1],j)
        or matrices.ndim!=5 or matrices.shape[0]!=1 or matrices.shape[2:]!=(j,4,4)
        or matrices.shape[1]<1 or mask.shape!=(1,matrices.shape[1],rest.shape[1])
        or mask.dtype!=torch.bool
        or any(t.device!=rest.device for t in (coord_logits,source_xyz,faces,native_skin,matrices,mask))
        or any(not t.is_floating_point() or not bool(torch.isfinite(t).all())
               for t in (rest,native_skin,matrices))
        or bool((native_skin< -1.e-7).any())
        or not bool(((native_skin.sum(-1)-1).abs()<1.e-4).all())):
        raise ValueError("RSS_VNEXT_STUDENT_PIVOT_FK_DOMAIN")
    with torch.autocast(device_type=rest.device.type,enabled=False):
        pivots=student_axis_pivots_v1(coord_logits=coord_logits,sequence=sequence,config=config,
            refinement_head=refinement_head,axis_hidden=axis_hidden)
        with torch.no_grad():
            m=matrices.detach()[0].float()
            r=m[:,:,:3,:3]
            t=m[:,:,:3,3]
            eye=torch.eye(3,device=r.device,dtype=r.dtype)
            bottom=m.new_tensor([0.,0.,0.,1.])
            rigid=((r.transpose(-1,-2)@r-eye).abs().amax(dim=(-1,-2,-3))<1.e-4)
            rigid &= ((torch.linalg.det(r)-1).abs().amax(-1)<1.e-4)
            rigid &= ((m[:,:,3,:]-bottom).abs().amax(dim=(-1,-2))<1.e-5)
            # Every root has its own measured source displacement.
            root_delta=torch.einsum("pjab,jb->pja",r-eye,source_xyz)+t
            replay=_skin_translation(pivots=source_xyz,rotations=r,parents=parents,root_delta=root_delta)
            err=(replay-t).norm(dim=-1).amax(-1)
            # Bound local pivot quantization error without letting cumulative
            # hierarchy depth hide independently translated child joints.
            if config.coordinate_policy in ("CORE_TAIL_V1","CORE_TAIL_REFINED_V1"):
                tolerance,cell_eligible=source_fk_quantization_tolerance_v1(sequence,config)
                # Wide tail cells do not relax the physical error budget.
                if not bool(cell_eligible.all()):
                    return StudentPivotFKResultV1(None,0,len(r),rest.new_zeros(()),err.amax())
            else:
                tolerance=math.sqrt(3)*(config.coord_max-config.coord_min)/(config.coord_bins-1)+1.e-5
            local_valid=torch.ones(len(r),dtype=torch.bool,device=r.device)
            for k,parent in enumerate(parents):
                if parent>=0:
                    x=source_xyz[k]
                    delta=(torch.einsum("pab,b->pa",r[:,parent]-r[:,k],x)
                           +t[:,parent]-t[:,k])
                    local_valid &= delta.norm(dim=-1)<=(tolerance[k] if isinstance(tolerance,Tensor) else tolerance)
            mass=tessa_vertex_surface_mass_v1(rest,faces)[0]
            eligible=rigid & local_valid & ((mask[0]& (mass>0)[None]).any(-1))
            pose_ids=torch.where(eligible)[0]
            count=int(pose_ids.numel())
            if not count:
                return StudentPivotFKResultV1(None,0,len(r),mass.new_zeros(()),err.amax())
            if count>32:
                pose_ids=pose_ids[torch.linspace(0,count-1,32,device=r.device).round().long()]
            supported=mask[0,pose_ids].any(0)&(mass>0)
            ids=torch.where(supported)[0]
            if len(ids)>1024:
                ids=ids[torch.linspace(0,len(ids)-1,1024,device=r.device).round().long()]
            w=native_skin.detach()[0,ids].float()
            q=mass[ids][None]*mask[0,pose_ids][:,ids]
            area=mass[ids].sum()
            scale=(rest.detach()[0].float().amax(0)-rest.detach()[0].float().amin(0)).norm().clamp_min(1.e-6)
            # On the same rest/skin, world rotations cancel exactly. Compare
            # student FK translation to actual native LBS translation.
            target=torch.einsum("vj,pjd->pvd",w,t[pose_ids])
            q=q/q.sum()
        student_t=_skin_translation(pivots=pivots,rotations=r[pose_ids],
                                    parents=parents,root_delta=root_delta[pose_ids])
        actual=torch.einsum("vj,pjd->pvd",w,student_t)
        loss=(q*((actual-target)/scale).square().sum(-1)).sum()
        if not bool(torch.isfinite(loss)):
            raise ValueError("RSS_VNEXT_STUDENT_PIVOT_FK_NONFINITE")
        return StudentPivotFKResultV1(loss,count,len(r),area,err.amax())
