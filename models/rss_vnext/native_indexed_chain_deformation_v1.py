from __future__ import annotations

"""Native-domain TailorRig-inspired augmentation, not authored motion truth.

All rotation probes are constructed on the source skeleton, then applied
identically to source and predicted skin. No candidate/source mesh match,
no learned joint correspondence, no inferred legal DOF or control intent.
"""
import torch
from torch import Tensor
from .animation_ready_mesh import posed_lbs_from_joint_matrices
from .native_csr_skin_rows_v1 import NativeCSRSourceSkinRowsV1,native_skin_rows_v1

SCHEMA="RSSvNext.NativeIndexedChainDeformation.v1"


def native_chain_groups_v1(parents:tuple[int,...],device,*,allow_forest=False)->Tensor:
    if not parents or parents[0]!=-1 or any(
        p<(-1 if allow_forest else 0) or p>=i for i,p in enumerate(parents) if i>0
    ):
        raise ValueError("RSS_VNEXT_NATIVE_CHAIN_PARENT_DOMAIN")
    children=[0]*len(parents)
    for p in parents[1:]:
        if p>=0:children[p]+=1
    groups=[0]
    next_id=1
    for p in parents[1:]:
        if p==-1 or parents[p]==-1 or children[p]!=1:
            groups.append(next_id)
            next_id+=1
        else:
            groups.append(groups[p])
    return torch.tensor(groups,device=device,dtype=torch.long)


def native_rotation_probes_v1(pivots:Tensor,parents:tuple[int,...],seed:int,*,allow_forest=False)->Tensor:
    # Three random small axis-angle poses, deterministic CPU RNG for resume.
    # Axis-angle uses canonical bind basis, NOT source authored control frames.
    if type(seed) is not int or seed<0:
        raise ValueError("RSS_VNEXT_NATIVE_PROBE_SEED")
    native_chain_groups_v1(parents,pivots.device,allow_forest=allow_forest)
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
        native_skin:Tensor|NativeCSRSourceSkinRowsV1,pivots:Tensor,parents:tuple[int,...],seed:int,allow_forest=False,
        student_vertex_ids:Tensor|None=None):
    """Chain KL at native barycentric addresses; LBS BEFORE interpolation."""
    with torch.autocast(device_type=xyz.device.type,enabled=False):
        groups=native_chain_groups_v1(parents,xyz.device,allow_forest=allow_forest)
        j=len(groups)
        ids,inverse=torch.unique(tri.reshape(-1),sorted=True,return_inverse=True)
        inverse=inverse.reshape_as(tri)
        if student_vertex_ids is not None and (
            student_vertex_ids.dtype!=torch.long or student_vertex_ids.device!=xyz.device
            or not torch.equal(student_vertex_ids,ids)):
            raise ValueError("RSS_VNEXT_NATIVE_CHAIN_STUDENT_VERTEX_ADDRESS")
        n_out=xyz.shape[1] if student_vertex_ids is None else len(ids)
        student_tri=tri if student_vertex_ids is None else inverse
        if (dense.shape!=skin.shape or skin.shape!=(1,n_out,j)
            or native_skin.shape!=(xyz.shape[1],j)):
            raise ValueError("RSS_VNEXT_NATIVE_CHAIN_DEFORMATION_DOMAIN")
        def observe(values,addresses):
            return sum(values[:,addresses[:,k]].float()*bary[None,:,k,None] for k in range(3))
        # Gather qualified triangle corners BEFORE any dtype conversion;
        # no full V x J copy merely for sampled chain supervision.
        p=observe(dense,student_tri)
        with torch.no_grad():
            if isinstance(native_skin,NativeCSRSourceSkinRowsV1):
                gt,known=native_skin.barycentric(tri,bary.to(native_skin.weights.dtype))
                if not bool(known.all()):
                    raise ValueError("RSS_VNEXT_NATIVE_CHAIN_UNSUPPORTED_TRIANGLE")
                gt=gt[None].float()
            else:
                gt=observe(native_skin.detach()[None],tri)
        k=int(groups.max())+1
        idx=groups.view(1,1,j).expand_as(p)
        pchain=p.new_zeros(1,p.shape[1],k).scatter_add_(2,idx,p)
        qchain=gt.new_zeros(1,gt.shape[1],k).scatter_add_(2,idx,gt)
        chain=(mass*(qchain*(qchain.clamp_min(1.e-8).log()-
                                  pchain.clamp_min(1.e-8).log())).sum(-1)[0]).sum()
        # Select unique triangle corners to bound pose workspace. Applying
        # LBS after averaging skin/XYZ would be mathematically incorrect.
        m=native_rotation_probes_v1(pivots,parents,seed,allow_forest=allow_forest)
        x=xyz.detach().float()[:,ids]
        # Bound each source gather AND its paired student LBS workspace.
        # Concatenate only posed XYZ; do not retain a full source V x J tensor.
        chunk=max(1,4_000_000//j)
        pred_parts=[]; truth_parts=[]
        for start in range(0,len(ids),chunk):
            subset=ids[start:start+chunk]
            points=x[:,start:start+chunk]
            student_rows=skin[:,subset] if student_vertex_ids is None else skin[:,start:start+chunk]
            pred_parts.append(posed_lbs_from_joint_matrices(points,student_rows.float(),m))
            with torch.no_grad():
                weights=native_skin_rows_v1(native_skin,subset).detach()[None].float()
                truth_parts.append(posed_lbs_from_joint_matrices(points,weights,m))
        pred=torch.cat(pred_parts,dim=2)
        truth=torch.cat(truth_parts,dim=2)
        error=pred-truth
        samples=sum(error[:,:,inverse[:,i]]*bary[None,None,:,i,None] for i in range(3))
        scale=(xyz.detach().float().amax(1)-xyz.detach().float().amin(1)).norm().clamp_min(1.e-6)
        deform=(mass[None]*(samples[0]/scale).abs().sum(-1)).sum()/3.
        if not bool(torch.isfinite(chain)&torch.isfinite(deform)):
            raise ValueError("RSS_VNEXT_NATIVE_CHAIN_DEFORMATION_NONFINITE")
        return chain,deform
