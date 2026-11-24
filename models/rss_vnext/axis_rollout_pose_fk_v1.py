from __future__ import annotations

"""Qualified authored rotation actions on a matched free-running student rig.

Source skin rotations are loss-only actions in a common canonical bind basis.
Translations are reconstructed around student pivots, never copied from the
source except for measured root displacement. No IK/DOF/control authority.
"""
import math
import torch
from torch import Tensor
from models.axis.rig_program_model_v6 import RigTokenKindV6
from .humanoid_tailorrig_geodesic_skin_v1 import axis_joint_rest_from_sequence_v1
from .axis_rollout_skin_correspondence_v1 import rollout_skin_column_view_v1


def rollout_pivots_source_order_v1(sequence,config,coord_logits,court,*,locked_count=0):
    hard,_=axis_joint_rest_from_sequence_v1(sequence,config)
    idx=torch.where(sequence.attention_mask[0].bool() &
                    (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
    if (coord_logits.shape!=(*sequence.kind_ids.shape,3,config.coord_bins)
        or not len(idx) or bool((idx==0).any()) or not 0<=locked_count<=len(idx)):
        raise ValueError("RSS_VNEXT_ROLLOUT_PIVOT_ADDRESS")
    logits=coord_logits[0,idx-1].float()
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("RSS_VNEXT_ROLLOUT_PIVOT_NONFINITE")
    grid=torch.linspace(config.coord_min,config.coord_max,config.coord_bins,
                        device=logits.device,dtype=logits.dtype)
    soft=(logits.softmax(-1)*grid).sum(-1)
    # Preserve the ACTUAL emitted coordinate even if training dropout changes
    # the re-scored argmax. Locked template joints have no causal-logit gradient.
    active=(torch.arange(len(idx),device=logits.device)>=locked_count)[:,None]
    student=hard.float()+active*(soft-soft.detach())
    return rollout_skin_column_view_v1(student.T,court).T


@torch.no_grad()
def qualified_rotation_pose_mask_v1(matrices,source_pivots,parents,*,tolerance):
    if (matrices.ndim!=4 or matrices.shape[1:]!=(len(parents),4,4)
        or source_pivots.shape!=(len(parents),3) or not parents
        or any(p < -1 or p>=i for i,p in enumerate(parents))
        or not math.isfinite(tolerance) or tolerance<=0):
        raise ValueError("RSS_VNEXT_ROLLOUT_FK_DOMAIN")
    m=matrices.detach().float()
    x=source_pivots.detach().float()
    r,t=m[...,:3,:3],m[...,:3,3]
    eye=torch.eye(3,device=m.device,dtype=m.dtype)
    valid=((r.transpose(-1,-2)@r-eye).abs().amax(dim=(-1,-2,-3))<1.e-4)
    valid &= ((torch.linalg.det(r)-1).abs().amax(-1)<1.e-4)
    valid &= ((m[...,3,:]-m.new_tensor([0.,0.,0.,1.])).abs().amax(dim=(-1,-2))<1.e-5)
    for j,p in enumerate(parents):
        if p>=0:
            error=torch.einsum("pab,b->pa",r[:,p]-r[:,j],x[j])+t[:,p]-t[:,j]
            valid &= error.norm(dim=-1)<=tolerance
    return valid


def replay_rotation_actions_on_student_v1(matrices,source_pivots,student_pivots,parents):
    """Input matrices must already pass rigid/local source action qualification."""
    m=matrices.detach().float()
    source=source_pivots.detach().float()
    student=student_pivots.float()
    if student.shape!=source.shape or source.shape!=(len(parents),3):
        raise ValueError("RSS_VNEXT_ROLLOUT_FK_PIVOT_SHAPE")
    r,t=m[...,:3,:3],m[...,:3,3]
    translations=[]
    for j,p in enumerate(parents):
        x=student[j]
        if p==-1:
            root_delta=torch.einsum("pab,b->pa",r[:,j],source[j])+t[:,j]-source[j]
            posed=x+root_delta
        else:
            posed=torch.einsum("pab,b->pa",r[:,p],x)+translations[p]
        translations.append(posed-torch.einsum("pab,b->pa",r[:,j],x))
    upper=torch.cat((r,torch.stack(translations,dim=1)[...,None]),dim=-1)
    return torch.cat((upper,m[...,3:4,:]),dim=-2)
