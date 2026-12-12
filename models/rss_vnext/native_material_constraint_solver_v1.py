"""Bounded diagnostic native multi-action constraint solver.

Only explicit reviewed hinge candidates participate. The numerical box
and residual tolerance are caller trial policy, never legal DOF limits.
A HOLD never publishes a corrected pose. No source constraint authority.
"""
import math
import torch
from torch import Tensor
import torch.nn.functional as F
from .native_local_trs_pose_v1 import native_local_trs_worlds_v1
from .native_parent_control_v1 import parent_rotation_delta_v1
from .native_material_pair_constraint_v1 import (
    native_material_pair_points_v1,native_material_pair_goal_residual_v1)


def solve_native_material_goals_v1(parents,translation,rotation6d,logscale,*,
        parent_control_frame_6d,reviewed_candidate_mask,free_actions,
        fixed_actions,fixed_radians,lower_radians,upper_radians,
        bind_xyz,skin,inverse_bind,faces,face_pairs,barycentric,output_origin_offset,
        anchor_actions,target_local_gap,reviewed_goal_mask,
        tolerance:float,max_iterations:int=40,damping:float=1e-5):
    """Single-state projected damped Gauss-Newton over native hinge deltas.

    Fixed and free actions disjoint. All selected rotations are composed
    from the original local R, simultaneously, then existing FK and LBS.
    No accumulated incremental pose drift or source graph changes.
    A failed local trial is not proof of global infeasibility.
    """
    j=len(parents);dev=translation.device;dtype=translation.dtype
    actions=(*free_actions,*fixed_actions);nf=len(free_actions)
    if (type(free_actions) is not tuple or type(fixed_actions) is not tuple
            or not 1<=nf<=32 or len(actions)>64 or len(set(actions))!=len(actions)
            or any(type(k) is not int or not 0<=k<j or parents[k]<0 for k in actions)
            or dtype not in (torch.float32,torch.float64)
            or translation.shape!=(j,3) or rotation6d.shape!=(j,6) or logscale.shape!=(j,3)
            or parent_control_frame_6d.shape!=(j,6)
            or reviewed_candidate_mask.shape!=(j,) or reviewed_candidate_mask.dtype!=torch.bool
            or reviewed_candidate_mask.device!=dev or not bool(reviewed_candidate_mask[list(actions)].all())
            or fixed_radians.shape!=(len(fixed_actions),)
            or lower_radians.shape!=(nf,) or upper_radians.shape!=(nf,)
            or any(v.device!=dev or v.dtype!=dtype or not bool(torch.isfinite(v).all()) for v in
                (translation,rotation6d,logscale,parent_control_frame_6d,fixed_radians,lower_radians,upper_radians))
            or not bool((lower_radians<=0).all() and (upper_radians>=0).all()
                and (lower_radians<upper_radians).all())
            or not bool((lower_radians.abs()<=math.pi).all() and (upper_radians.abs()<=math.pi).all()
                and (fixed_radians.abs()<=math.pi).all())
            or not math.isfinite(tolerance) or tolerance<=0
            or not math.isfinite(damping) or damping<=0
            or type(max_iterations) is not int or not 1<=max_iterations<=100
            or reviewed_goal_mask.numel()>64):
        raise ValueError("NATIVE_MULTI_GOAL_POLICY_HOLD")
    # This solver is an inference diagnostic, not a differentiable training
    # objective. Snapshot all input tensors; only angle parameters vary.
    translation,rotation6d,logscale=(v.detach() for v in (translation,rotation6d,logscale))
    frame=parent_control_frame_6d[list(actions)].detach()
    a,b=frame.split(3,-1);u=F.normalize(a,dim=-1)
    if not bool((a.norm(dim=-1)>1e-6).all() and
                ((b-u*(u*b).sum(-1,keepdim=True)).norm(dim=-1)>1e-6).all()):
        raise ValueError("NATIVE_MULTI_GOAL_FRAME_HOLD")
    x,y=rotation6d[list(actions)].split(3,-1);xnorm=F.normalize(x,dim=-1)
    yn=y-xnorm*(xnorm*y).sum(-1,keepdim=True)
    if not bool((x.norm(dim=-1)>1e-6).all() and (yn.norm(dim=-1)>1e-6).all()):
        raise ValueError("NATIVE_MULTI_GOAL_ROTATION_HOLD")
    yn=F.normalize(yn,dim=-1)
    idx=torch.tensor(actions,device=dev,dtype=torch.long)
    fixed=fixed_radians.detach();lo=lower_radians.detach();hi=upper_radians.detach()
    eye=torch.eye(nf,dtype=dtype,device=dev)
    def evaluate(q,details=False):
        D=parent_rotation_delta_v1(u,torch.cat((q,fixed)))
        r=torch.cat(((D@xnorm[...,None]).squeeze(-1),(D@yn[...,None]).squeeze(-1)),-1)
        pose=rotation6d.index_copy(0,idx,r)
        W=native_local_trs_worlds_v1(parents,translation,pose,logscale)
        P=native_material_pair_points_v1(bind_xyz.detach(),skin.detach(),W[None],
            inverse_bind.detach(),faces,face_pairs,barycentric.detach(),output_origin_offset.detach())
        result=native_material_pair_goal_residual_v1(P,W[None],anchor_actions,
            target_local_gap=target_local_gap.detach(),reviewed_goal_mask=reviewed_goal_mask)
        residual=result["residual"].reshape(-1)
        return (residual,pose,W,P) if details else residual
    with torch.enable_grad(),torch.autocast(device_type=dev.type,enabled=False):
        q=torch.zeros(nf,dtype=dtype,device=dev)
        def jac(q):
            return torch.autograd.functional.jacobian(evaluate,q,create_graph=False)
        def norms(r):
            return r.reshape(-1,3).norm(dim=-1)
        def score(r):
            return float(r.square().sum())
        r=evaluate(q).detach();initial=norms(r)
        J=jac(q);sv=torch.linalg.svdvals(J.double())
        cutoff=max(1e-10,float(sv.max())*(1e-6 if dtype==torch.float32 else 1e-8))
        rank=int((sv>cutoff).sum());lam=float(damping);iterations=0
        for _ in range(max_iterations):
            if float(norms(r).max())<=tolerance:break
            iterations+=1
            # Freeze currently bound variables whose negative gradient points
            # out of the box. Re-evaluate the active set each iteration.
            g=J.T@r
            active=((q<=lo+1e-10)&(g>0))|((q>=hi-1e-10)&(g<0))
            if bool(active.all()):break
            B=J[:,~active];gg=g[~active]
            d=torch.zeros_like(q)
            d[~active]=torch.linalg.solve(B.T@B+lam*eye[~active][:,~active],-gg)
            accepted=False
            for k in range(12):
                q1=torch.maximum(lo,torch.minimum(hi,q+d*(.5**k)))
                if torch.equal(q1,q):continue
                r1=evaluate(q1).detach()
                if score(r1)<score(r):
                    q,r=q1.detach(),r1;accepted=True;break
            if accepted:
                J=jac(q);lam=max(damping*1e-3,lam*.5)
            else:
                lam*=10
                if lam>1e8:break
        r,pose,W,P=evaluate(q,details=True)
        final=norms(r).detach()
        ok=bool((final<=tolerance).all())
        return dict(status="PASS_DIAGNOSTIC_GOAL" if ok else "HOLD_RESIDUAL",
            initial_pair_residual_l2=initial.detach(),final_pair_residual_l2=final,
            free_radians=q.detach(),fixed_radians=fixed.clone(),
            initial_jacobian_singular_values=sv.detach(),initial_jacobian_rank=rank,
            iterations=iterations,rotation6d=pose.detach() if ok else None,
            worlds=W.detach() if ok else None,points=P.detach() if ok else None,
            physical_constraint_qualified=False,legal_dof_qualified=False,
            teacher_admission=False,training_admission=False)
