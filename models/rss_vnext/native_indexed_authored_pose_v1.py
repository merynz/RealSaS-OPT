from __future__ import annotations

"""Independently observed native pose targets; no M* correspondence."""
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .animation_ready_mesh import posed_lbs_from_joint_matrices
from .native_csr_skin_rows_v1 import NativeCSRSourceSkinRowsV1,native_skin_identity_v1

SCHEMA="RealSaS.RSSvNext.NativeIndexedAuthoredPose.v1"
ADMISSION="QUALIFIED_NATIVE_INDEXED_AUTHORED_LBS_POSE"
CSR_SCHEMA="RealSaS.RSSvNext.NativeIndexedAuthoredPoseCSR.v1"

@dataclass(frozen=True)
class NativeIndexedAuthoredPoseV1:
    matrices:Tensor       # [1,P,J,4,4], source skin matrices
    posed_vertices:Tensor # [1,P,N,3], independent native posed truth
    vertex_mask:Tensor    # [1,P,N], LBS-comparable observed vertices

def native_indexed_authored_pose_loss_v1(*,pose,witness,native_skin,student_skin,
        tri,bary,mass,registry:Mapping,manifest:str,source_key:str,
        axis_sequence_sha256:str,native_joint_order_sha256:str,step:int,
        student_fk=None,student_vertex_ids:Tensor|None=None):
    if not isinstance(pose,NativeIndexedAuthoredPoseV1):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_TYPE")
    m,y,mask=pose.matrices,pose.posed_vertices,pose.vertex_mask
    n=len(witness.vertices)
    j=native_skin.shape[-1]
    ids,inverse=torch.unique(tri.flatten(),sorted=True,return_inverse=True)
    inverse=inverse.reshape_as(tri)
    if student_vertex_ids is not None and (
        student_vertex_ids.dtype!=torch.long or student_vertex_ids.device!=tri.device
        or not torch.equal(student_vertex_ids,ids)):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_STUDENT_VERTEX_ADDRESS")
    n_out=n if student_vertex_ids is None else len(ids)
    p=m.shape[1] if m.ndim==5 else 0
    if (not 1<=p<=4096 or m.shape!=(1,p,j,4,4)
        or y.shape!=(1,p,n,3) or mask.shape!=(1,p,n)
        or mask.dtype!=torch.bool or not bool(mask.any())
        or student_skin.shape!=(1,n_out,j)
        or any(t.device!=student_skin.device for t in (m,y,mask,tri,bary,mass))
        or any(not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in (m,y))
        or type(step) is not int or step<0):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_DOMAIN")
    csr=isinstance(native_skin,NativeCSRSourceSkinRowsV1)
    expected={
        "schema":CSR_SCHEMA if csr else SCHEMA,"admission_status":ADMISSION,
        "dataset_manifest_sha256":manifest,"source_qualification_key":source_key,
        "source_asset_sha256":witness.source_asset_sha256,
        "native_face_witness_sha256":witness.receipt_sha256(),
        "native_skin_sha256":native_skin_identity_v1(native_skin),
        "axis_teacher_sequence_sha256":axis_sequence_sha256,
        "native_skin_joint_order_sha256":native_joint_order_sha256,
        "source_matrices_sha256":tensor_sha256_v1(m),
        "source_posed_vertices_sha256":tensor_sha256_v1(y),
        "source_pose_vertex_mask_sha256":tensor_sha256_v1(mask),
        "independently_observed_native_pose":True,
        "canonical_source_joint_order_verified":True,
        "masked_vertices_lbs_comparable":True,
        "source_pose_loss_only":True,"rights_source_qualified":True,
    }
    row=registry.get(source_key+(":native_authored_pose_csr" if csr else ":native_authored_pose"))
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_RECEIPT_DRIFT")
    # Bound pose workspace; apply LBS at triangle corners BEFORE interpolation.
    with torch.no_grad():
        eligible=torch.cat([
            mask[0,start:start+16][:,tri].all(-1).any(-1)
            for start in range(0,p,16)
        ]).nonzero().flatten()
        if not len(eligible):
            raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_NO_SAMPLED_TRUTH")
        if student_fk is not None:
            from .axis_rollout_pose_fk_v1 import qualified_rotation_pose_mask_v1
            source_pivots,student_pivots,parents,tolerance=student_fk
            rigid=qualified_rotation_pose_mask_v1(m[0],source_pivots,parents,tolerance=tolerance)
            eligible=eligible[rigid[eligible]]
            if not len(eligible):
                return None,0,0
        chosen=eligible[(torch.arange(min(8,len(eligible)),device=m.device)+step)%len(eligible)]
        x=witness.vertices.detach()[None,ids].float()
        scale=(witness.vertices.detach().float().amax(0)-witness.vertices.detach().float().amin(0)).norm().clamp_min(1.e-6)
    with torch.autocast(device_type=student_skin.device.type,enabled=False):
        actions=m[:,chosen].detach().float()
        if student_fk is not None:
            from .axis_rollout_pose_fk_v1 import replay_rotation_actions_on_student_v1
            actions=replay_rotation_actions_on_student_v1(
                actions[0],source_pivots,student_pivots,parents)[None]
        chunk=max(1,4_000_000//j)
        def student_rows(start):
            return (student_skin[:,ids[start:start+chunk]] if student_vertex_ids is None
                    else student_skin[:,start:start+chunk])
        pred=torch.cat([posed_lbs_from_joint_matrices(x[:,start:start+chunk],
            student_rows(start).float(),actions)
            for start in range(0,len(ids),chunk)],dim=2)
        target=y[0,chosen[:,None],ids[None,:]].detach().float()[None]
        delta=pred-target
        samples=sum(delta[:,:,inverse[:,k]]*bary[None,None,:,k,None].detach().float()
                    for k in range(3))
        valid=mask[0,chosen[:,None,None],tri[None]].all(-1)
        qmass=valid.float()*mass.detach().float()[None]
        denom=qmass.sum()
        if not bool(denom>0):
            raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_NO_QUALIFIED_AREA")
        loss=(qmass*(samples[0]/scale).abs().sum(-1)).sum()/denom
        if not bool(torch.isfinite(loss)):
            raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_NONFINITE")
    return loss,int(chosen.numel()),int(valid.sum())
