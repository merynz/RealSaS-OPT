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
from .humanoid_reciprocal_skin_v1 import axis_joint_rest_from_sequence_v1
from .axis_rollout_skin_correspondence_v1 import rollout_skin_column_view_v1


def refined_pivot_local_gradient_v1(*,refinement_head,causal_hidden,coarse):
    """Local STE derivative, zero in forward; coarse choice remains discrete.

    The same sparse head sees the preceding causal state and emitted coarse
    cell. Re-scoring must never change an already emitted program.
    """
    if refinement_head is None or causal_hidden is None:
        raise ValueError("RSS_VNEXT_REFINED_PIVOT_HEAD_REQUIRED")
    result=refinement_head(causal_hidden,coarse)
    value=refinement_head.straight_through_decode(result).float()
    return value-value.detach()


def rollout_pivots_source_order_v1(sequence,config,coord_logits,court,*,locked_count=0,
                                   refinement_head=None,axis_hidden=None):
    hard,_=axis_joint_rest_from_sequence_v1(sequence,config)
    idx=torch.where(sequence.attention_mask[0].bool() &
                    (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
    if (coord_logits.shape!=(*sequence.kind_ids.shape,3,config.coord_bins)
        or not len(idx) or bool((idx==0).any()) or not 0<=locked_count<=len(idx)):
        raise ValueError("RSS_VNEXT_ROLLOUT_PIVOT_ADDRESS")
    logits=coord_logits[0,idx-1].float()
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("RSS_VNEXT_ROLLOUT_PIVOT_NONFINITE")
    grid=config.coordinate_grid(device=logits.device,dtype=logits.dtype)
    soft=(logits.softmax(-1)*grid).sum(-1)
    # Preserve the ACTUAL emitted coordinate even if training dropout changes
    # the re-scored argmax. Locked template joints have no causal-logit gradient.
    active=(torch.arange(len(idx),device=logits.device)>=locked_count)[:,None]
    delta=soft-soft.detach()
    if config.coordinate_policy=="CORE_TAIL_REFINED_V1":
        if axis_hidden is None or axis_hidden.shape[:2]!=sequence.kind_ids.shape:
            raise ValueError("RSS_VNEXT_REFINED_ROLLOUT_HIDDEN_ADDRESS")
        delta=delta+refined_pivot_local_gradient_v1(refinement_head=refinement_head,
            causal_hidden=axis_hidden[0,idx-1],coarse=sequence.coord_indices[0,idx])
    student=hard.float()+active*delta
    return rollout_skin_column_view_v1(student.T,court).T


@torch.no_grad()
def source_fk_quantization_tolerance_v1(sequence,config):
    """Bound rotation-action residual from pivot representation uncertainty.

    A difference of two proper rotations has operator norm <=2. Preserve
    the legacy canonical error budget; a wide tail cell does not grant
    permission for a larger mechanical error. Wide-cell joints require
    a finer coordinate witness before this pose loss can be used.
    """
    if sequence.kind_ids.shape[0]!=1:
        raise ValueError("RSS_VNEXT_FK_QUANTIZATION_BATCH")
    idx=torch.where(sequence.attention_mask[0].bool()&
                    (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
    if not len(idx):
        raise ValueError("RSS_VNEXT_FK_QUANTIZATION_EMPTY")
    coarse=sequence.coord_indices[0,idx]
    if config.coordinate_policy=="CORE_TAIL_REFINED_V1":
        from models.axis.rig_program_model_v6 import refined_coordinate_payload_v1
        refined_coordinate_payload_v1(sequence)
        grid=config.coordinate_grid(device=coarse.device,dtype=torch.float64)
        lo=.5*(grid[coarse]-grid[(coarse-1).clamp(min=0)])
        hi=.5*(grid[(coarse+1).clamp(max=config.coord_bins-1)]-grid[coarse])
        half=torch.maximum(lo,hi)
        radius=torch.where(half>1./255.+1e-12,half/1024.,half).norm(dim=-1)
    else:
        radius=config.coordinate_cell_radius(coarse)
    budget=2.*math.sqrt(3.)/255.+1.e-5
    bound=2.*radius+1.e-5
    parents=sequence.pointer_a[0,idx]
    # A root has no parent continuity equation. Other wide cells are not
    # treated as invalid native data; this particular FK loss stays held.
    eligible=(bound<=budget+1.e-10)|(parents==-1)
    return bound.clamp(max=budget),eligible

@torch.no_grad()
def qualified_rotation_pose_mask_v1(matrices,source_pivots,parents,*,tolerance):
    if (matrices.ndim!=4 or matrices.shape[1:]!=(len(parents),4,4)
        or source_pivots.shape!=(len(parents),3) or not parents
        or any(p < -1 or p>=i for i,p in enumerate(parents))):
        raise ValueError("RSS_VNEXT_ROLLOUT_FK_DOMAIN")
    if isinstance(tolerance,Tensor):
        if (tolerance.shape!=(len(parents),) or tolerance.device!=matrices.device
            or not bool(torch.isfinite(tolerance).all()) or bool((tolerance<=0).any())):
            raise ValueError("RSS_VNEXT_ROLLOUT_FK_TOLERANCE_DOMAIN")
    elif not math.isfinite(tolerance) or tolerance<=0:
        raise ValueError("RSS_VNEXT_ROLLOUT_FK_TOLERANCE_DOMAIN")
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
            valid &= error.norm(dim=-1)<=(tolerance[j] if isinstance(tolerance,Tensor) else tolerance)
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


def role_addressed_rollout_pivot_loss_v1(source,student,config,coord_logits,*,role_parents,
                                         refinement_head=None,axis_hidden=None):
    """Loss-only metric supervision on independently reviewed source roles.

    Unlike the geometric skin court, the hypothesized role match deliberately
    has no distance cutoff: large pivot errors must still receive a signal.
    Missing roles do not create negative coordinates, and non-role joints
    never acquire targets from proximity. No skin or attachment authority.
    """
    from .axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
    def read(seq):
        if seq.kind_ids.shape[0]!=1:
            raise ValueError("RSS_VNEXT_ROLLOUT_ROLE_PIVOT_BATCH")
        idx=torch.where(seq.attention_mask[0].bool()&
                        (seq.kind_ids[0]==int(RigTokenKindV6.JOINT)))[0]
        if not len(idx) or bool((idx==0).any()):
            raise ValueError("RSS_VNEXT_ROLLOUT_ROLE_PIVOT_ADDRESS")
        roles=seq.pointer_b[0,idx]
        source_body_path_mask_v2(joint_parents=seq.pointer_a[0,idx],
                                 joint_roles=roles,role_parents=role_parents,
                                 allow_forest=config.root_policy=="NATIVE_FOREST_V1")
        xyz,_=axis_joint_rest_from_sequence_v1(seq,config)
        return idx,xyz,{int(role):i for i,role in enumerate(roles.tolist()) if role>=0}
    _,source_xyz,src=read(source)
    positions,student_xyz,dst=read(student)
    if (coord_logits.shape!=(*student.kind_ids.shape,3,config.coord_bins)
        or source_xyz.device!=coord_logits.device or student_xyz.device!=coord_logits.device
        or config.coord_bins<2 or not config.coord_max>config.coord_min):
        raise ValueError("RSS_VNEXT_ROLLOUT_ROLE_PIVOT_LOGIT_DOMAIN")
    shared=sorted(set(src)&set(dst))
    report={"rollout_role_source_count":len(src),"rollout_role_student_count":len(dst),
            "rollout_role_matched_count":len(shared)}
    if not shared:
        return None,report
    si=[src[r] for r in shared]
    ti=[dst[r] for r in shared]
    logits=coord_logits[0,positions[ti]-1].float()
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("RSS_VNEXT_ROLLOUT_ROLE_PIVOT_NONFINITE")
    with torch.autocast(device_type=logits.device.type,enabled=False):
        target=source_xyz[si].detach().float()
        hard=student_xyz[ti].detach().float()
        grid=config.coordinate_grid(device=logits.device,dtype=torch.float32)
        # Preserve canonical metric loss scale when the vocabulary grows.
        # Tail range is not a change of physical units.
        span=2. if config.coordinate_policy in ("CORE_TAIL_V1","CORE_TAIL_REFINED_V1") else float(config.coord_max-config.coord_min)
        # Expected metric distance, not distance to an expected coordinate:
        # two distant modes must not cancel to a seemingly correct pivot.
        distance=(grid[None,None,:]-target[...,None]).abs()/span
        expected=(logits.softmax(-1)*distance).sum(-1).mean(-1)
        loss=expected.sum()/len(src)
        if config.coordinate_policy=="CORE_TAIL_REFINED_V1":
            if axis_hidden is None or axis_hidden.shape[:2]!=student.kind_ids.shape:
                raise ValueError("RSS_VNEXT_REFINED_ROLE_HIDDEN_ADDRESS")
            coarse=student.coord_indices[0,positions[ti]]
            delta=refined_pivot_local_gradient_v1(refinement_head=refinement_head,
                causal_hidden=axis_hidden[0,positions[ti]-1],coarse=coarse)
            # Keep the coarse expected absolute-distance loss. The fine
            # term has only local-head gradient around the actual emission.
            fine_metric=((hard+delta-target).abs()/span).mean(-1).sum()/len(src)
            loss=loss+fine_metric
        report["rollout_role_emitted_pivot_mean_error"]=float(
            (hard-target).norm(dim=-1).mean())
        report["rollout_role_emitted_pivot_max_error"]=float(
            (hard-target).norm(dim=-1).max())
    return loss,report
