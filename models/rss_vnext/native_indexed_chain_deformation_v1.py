from __future__ import annotations

"""Native-domain TailorRig-inspired augmentation, not authored motion truth.

All rotation probes are constructed on the source skeleton, then applied
identically to source and predicted skin. No candidate/source mesh match,
no learned joint correspondence, no inferred legal DOF or control intent.
"""
import torch
from torch import Tensor
from .animation_ready_mesh import posed_lbs_from_joint_matrices

SCHEMA="RSSvNext.NativeIndexedChainDeformation.v1"


def native_chain_groups_v1(parents:tuple[int,...],device)->Tensor:
    # Parent-first forest, each physical root owns a separate chain.
    # A root is a point seed, never an edge to a fabricated global joint.
    if not parents or any(type(p) is not int or p < -1 or p>=i for i,p in enumerate(parents)):
        raise ValueError("RSS_VNEXT_NATIVE_CHAIN_PARENT_DOMAIN")
    children=[0]*len(parents)
    for p in parents:
        if p>=0:children[p]+=1
    groups=[]
    next_id=0
    for p in parents:
        if p==-1 or parents[p]==-1 or children[p]!=1:
            groups.append(next_id)
            next_id+=1
        else:
            groups.append(groups[p])
    return torch.tensor(groups,device=device,dtype=torch.long)


def native_rotation_probes_v1(pivots:Tensor,parents:tuple[int,...],seed:int)->Tensor:
    # Three random small axis-angle poses, deterministic CPU RNG for resume.
    # Axis-angle uses canonical bind basis, NOT source authored control frames.
    if type(seed) is not int or seed<0:
        raise ValueError("RSS_VNEXT_NATIVE_PROBE_SEED")
    native_chain_groups_v1(parents,pivots.device)
    if pivots.shape!=(len(parents),3) or not bool(torch.isfinite(pivots).all()):
        raise ValueError("RSS_VNEXT_NATIVE_PROBE_PIVOTS")
    with torch.no_grad(),torch.autocast(device_type=pivots.device.type,enabled=False):
        x=pivots.detach().float()
        gen=torch.Generator(device="cpu").manual_seed(seed%(2**63-1))
        axis=torch.randn(3,len(parents),3,generator=gen)
        axis=torch.nn.functional.normalize(axis,dim=-1).to(x.device)
        angle=((torch.rand(3,len(parents),generator=gen)*2-1)*.2617993878).to(x.device)
        u,v,w=axis.unbind(-1)
        z=torch.zeros_like(u)
        cross=torch.stack((z,-w,v,w,z,-u,-v,u,z),-1).reshape(3,len(parents),3,3)
        eye=torch.eye(3,device=x.device)
        local=eye+angle.sin()[...,None,None]*cross+(1-angle.cos())[...,None,None]*(cross@cross)
        rs=[]; ts=[]
        for j,p in enumerate(parents):
            if p==-1:
                r=local[:,j]
                posed=x[j].expand(3,3)
            else:
                r=rs[p]@local[:,j]
                posed=torch.einsum("pab,b->pa",rs[p],x[j])+ts[p]
            rs.append(r)
            ts.append(posed-torch.einsum("pab,b->pa",r,x[j]))
        m=torch.eye(4,device=x.device).expand(1,3,len(parents),4,4).clone()
        m[0,:,:,:3,:3]=torch.stack(rs,dim=1)
        m[0,:,:,:3,3]=torch.stack(ts,dim=1)
        return m


def native_indexed_chain_deformation_v1(*,xyz:Tensor,faces:Tensor,
        tri:Tensor,bary:Tensor,mass:Tensor,dense:Tensor,skin:Tensor,
        native_skin:Tensor,pivots:Tensor,parents:tuple[int,...],seed:int,
        student_xyz:Tensor|None=None,student_pivots:Tensor|None=None,
        fixed_anatomical_scale:bool=False):
    """Chain KL and pose replay on actor-local addresses; LBS BEFORE interpolation.

    Optional decoded rest XYZ and predicted pivots couple geometry/rig/skin.
    Source topology and rotation actions remain teacher-forced. Historical
    skin-only callers omit both optional arguments and retain their behavior.
    """
    with torch.autocast(device_type=xyz.device.type,enabled=False):
        groups=native_chain_groups_v1(parents,xyz.device)
        j=len(groups)
        if (dense.shape!=skin.shape or skin.shape!=(1,xyz.shape[1],j)
            or native_skin.shape!=(xyz.shape[1],j)):
            raise ValueError("RSS_VNEXT_NATIVE_CHAIN_DEFORMATION_DOMAIN")
        if student_xyz is not None and (student_xyz.shape!=xyz.shape or
                student_xyz.device!=xyz.device or not bool(torch.isfinite(student_xyz).all())):
            raise ValueError("RSS_VNEXT_NATIVE_STUDENT_XYZ_DOMAIN")
        if student_pivots is not None and (student_pivots.shape!=pivots.shape or
                student_pivots.device!=pivots.device or not bool(torch.isfinite(student_pivots).all())):
            raise ValueError("RSS_VNEXT_NATIVE_STUDENT_PIVOT_DOMAIN")
        def observe(values):
            return sum(values[:,tri[:,k]].float()*bary[None,:,k,None] for k in range(3))
        # Gather qualified triangle corners BEFORE any dtype conversion;
        # no full V x J copy merely for sampled chain supervision.
        p=observe(dense)
        gt=observe(native_skin.detach()[None])
        k=int(groups.max())+1
        idx=groups.view(1,1,j).expand_as(p)
        pchain=p.new_zeros(1,p.shape[1],k).scatter_add_(2,idx,p)
        qchain=gt.new_zeros(1,gt.shape[1],k).scatter_add_(2,idx,gt)
        chain=(mass*(qchain*(qchain.clamp_min(1.e-8).log()-
                                  pchain.clamp_min(1.e-8).log())).sum(-1)[0]).sum()
        # Select unique triangle corners to bound pose workspace. Applying
        # LBS after averaging skin/XYZ would be mathematically incorrect.
        ids,inverse=torch.unique(tri.reshape(-1),sorted=True,return_inverse=True)
        inverse=inverse.reshape_as(tri)
        m=native_rotation_probes_v1(pivots,parents,seed)
        x=xyz.detach().float()[:,ids]
        predicted_x=x if student_xyz is None else student_xyz[:,ids].float()
        predicted_m=m
        if student_pivots is not None:
            from .axis_rollout_pose_fk_v1 import replay_rotation_actions_on_student_v1
            predicted_m=replay_rotation_actions_on_student_v1(
                m[0],pivots,student_pivots,parents)[None]
        pred=posed_lbs_from_joint_matrices(predicted_x,skin[:,ids].float(),predicted_m)
        with torch.no_grad():
            truth=posed_lbs_from_joint_matrices(x,native_skin.detach()[None,ids].float(),m)
        error=pred-truth
        samples=sum(error[:,:,inverse[:,i]]*bary[None,None,:,i,None] for i in range(3))
        scale=(xyz.detach().float().amax(1)-xyz.detach().float().amin(1)).norm().clamp_min(1.e-6)
        if fixed_anatomical_scale:
            scale=xyz.new_tensor(1.).float()
        deform=(mass[None]*(samples[0]/scale).abs().sum(-1)).sum()/3.
        if not bool(torch.isfinite(chain)&torch.isfinite(deform)):
            raise ValueError("RSS_VNEXT_NATIVE_CHAIN_DEFORMATION_NONFINITE")
        return chain,deform
