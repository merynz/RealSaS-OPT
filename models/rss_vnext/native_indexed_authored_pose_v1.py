from __future__ import annotations

"""Independently observed native pose targets; no M* correspondence."""
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .animation_ready_mesh import posed_lbs_from_joint_matrices

SCHEMA="RealSaS.RSSvNext.NativeIndexedAuthoredPose.v1"
ADMISSION="QUALIFIED_NATIVE_INDEXED_AUTHORED_LBS_POSE"

@dataclass(frozen=True)
class NativeIndexedAuthoredPoseV1:
    matrices:Tensor       # [1,P,J,4,4], source skin matrices
    posed_vertices:Tensor # [1,P,N,3], independent native posed truth
    vertex_mask:Tensor    # [1,P,N], LBS-comparable observed vertices

def native_indexed_authored_pose_loss_v1(*,pose,witness,native_skin,student_skin,
        tri,bary,mass,registry:Mapping,manifest:str,source_key:str,
        axis_sequence_sha256:str,native_joint_order_sha256:str,step:int,
        student_fk=None,student_xyz:Tensor|None=None,retain_nonrotation:bool=False,
        anatomical_frame=None):
    # A canonical-first decoder may provide an explicit predicted BIND in
    # anatomical units. Do not apply source actions directly to posed Y.
    # Source actions are privileged native loss-only, never inference input.
    if anatomical_frame is not None:
        from .material_canonical_frame_v1 import AnatomicalFrameV1
        if (not isinstance(anatomical_frame, AnatomicalFrameV1) or student_xyz is None
                or student_fk is not None or retain_nonrotation):
            raise ValueError("CANONICAL_AUTHORED_BIND_REPLAY_DOMAIN")
    # Existing matched-rollout callers still request a rotation-only subset.
    # Material reconstruction can preserve all measured LBS evidence while
    # replaying only qualified rotation actions around predicted pivots.
    if type(retain_nonrotation) is not bool or (retain_nonrotation and student_fk is None):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_ACTION_POLICY")
    if not isinstance(pose,NativeIndexedAuthoredPoseV1):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_TYPE")
    m,y,mask=pose.matrices,pose.posed_vertices,pose.vertex_mask
    n=len(witness.vertices)
    j=native_skin.shape[-1]
    p=m.shape[1] if m.ndim==5 else 0
    if (not 1<=p<=4096 or m.shape!=(1,p,j,4,4)
        or y.shape!=(1,p,n,3) or mask.shape!=(1,p,n)
        or mask.dtype!=torch.bool or not bool(mask.any())
        or student_skin.shape!=(1,n,j)
        or any(t.device!=student_skin.device for t in (m,y,mask,tri,bary,mass))
        or any(not t.is_floating_point() or not bool(torch.isfinite(t).all()) for t in (m,y))
        or type(step) is not int or step<0):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_POSE_DOMAIN")
    if student_xyz is not None and (student_xyz.shape!=(1,n,3)
            or student_xyz.device!=student_skin.device or not bool(torch.isfinite(student_xyz).all())):
        raise ValueError("RSS_VNEXT_NATIVE_AUTHORED_STUDENT_XYZ_DOMAIN")
    expected={
        "schema":SCHEMA,"admission_status":ADMISSION,
        "dataset_manifest_sha256":manifest,"source_qualification_key":source_key,
        "source_asset_sha256":witness.source_asset_sha256,
        "native_face_witness_sha256":witness.receipt_sha256(),
        "native_skin_sha256":tensor_sha256_v1(native_skin),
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
    row=registry.get(source_key+":native_authored_pose")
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
            if not retain_nonrotation:
                eligible=eligible[rigid[eligible]]
                if not len(eligible):
                    return None,0,0
        chosen=eligible[(torch.arange(min(8,len(eligible)),device=m.device)+step)%len(eligible)]
        ids,inverse=torch.unique(tri.flatten(),sorted=True,return_inverse=True)
        inverse=inverse.reshape_as(tri)
        x=witness.vertices.detach()[None,ids].float()
        scale=(witness.vertices.detach().float().amax(0)-witness.vertices.detach().float().amin(0)).norm().clamp_min(1.e-6)
        if anatomical_frame is not None:
            x=anatomical_frame.to_anatomical(witness.vertices.detach()[None,ids]).float()
            scale=x.new_tensor(1.)  # anatomical length units, not full actor bbox
    with torch.autocast(device_type=student_skin.device.type,enabled=False):
        actions=m[:,chosen].detach().float()
        if anatomical_frame is not None:
            actions=anatomical_frame.source_skin_to_anatomical(m[:,chosen].detach()).float()
        if student_fk is not None:
            from .axis_rollout_pose_fk_v1 import replay_rotation_actions_on_student_v1
            if retain_nonrotation:
                # Reconstruct only eligible rotation actions. Nonrotation
                # matrices remain independent measured source skin actions;
                # they supervise XYZ/skin, not the predicted FK pivots.
                selected=torch.where(rigid[chosen])[0]
                if len(selected):
                    replay=replay_rotation_actions_on_student_v1(
                        actions[0,selected],source_pivots,student_pivots,parents)
                    actions=actions.index_copy(1,selected,replay[None])
            else:
                actions=replay_rotation_actions_on_student_v1(
                    actions[0],source_pivots,student_pivots,parents)[None]
        predicted_x=x if student_xyz is None else student_xyz[:,ids].float()
        pred=posed_lbs_from_joint_matrices(predicted_x,student_skin[:,ids].float(),actions)
        target=y[0,chosen[:,None],ids[None,:]].detach()[None]
        if anatomical_frame is not None:
            target=anatomical_frame.to_anatomical(target)
        delta=pred-target.float()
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


def native_reference_relative_trs_v1(predicted, source_reference, source_motion):
    """Explicit authored local commands on a predicted reference pose.

    Source commands are loss-side inputs, not generated motion or inference
    evidence. Translation differences are in the fixed parent-local chart,
    rotation increments are right-composed in the local reference frame,
    and positive scale ratios are additive in log space. With the exact
    reference pose this reconstructs the exact sampled local TRS. It does
    NOT assert arbitrary cross-actor retargeting or world-affine equivalence.
    """
    from .material_bind_relation_v1 import basis6d_v1
    fields={"translation","rotation6d","logscale"}
    if (type(predicted) is not dict or set(predicted)!=fields or
            type(source_reference) is not dict or set(source_reference)!=fields or
            type(source_motion) is not dict or set(source_motion)!=fields):
        raise ValueError("NATIVE_AUTHORED_TRS_FIELDS")
    p=predicted; j=len(p["translation"])
    s=source_motion["translation"].shape[0]
    dims=dict(translation=3,rotation6d=6,logscale=3)
    dev=p["translation"].device
    if (not j or not 1<=s<=8 or any(
            p[k].shape!=(j,d) or source_reference[k].shape!=(j,d)
            or source_motion[k].shape!=(s,j,d) for k,d in dims.items())
            or any(v.device!=dev or not v.is_floating_point() or
                not bool(torch.isfinite(v).all())
                for m in (p,source_reference,source_motion) for v in m.values())):
        raise ValueError("NATIVE_AUTHORED_TRS_DOMAIN")
    # Use FP64 if the predicted reference is FP64, otherwise FP32; never
    # perform rotation algebra inside an autocast half-precision region.
    dtype=torch.float64 if p["translation"].dtype==torch.float64 else torch.float32
    with torch.autocast(device_type=dev.type,enabled=False):
        p={k:v.to(dtype) for k,v in p.items()}
        q={k:v.detach().to(dtype) for k,v in source_reference.items()}
        u={k:v.detach().to(dtype) for k,v in source_motion.items()}
        def rotation(v):
            a,b=v.split(3,-1)
            if bool((a.norm(dim=-1)<1e-6).any()):
                raise ValueError("NATIVE_AUTHORED_TRS_ROTATION_HOLD")
            z=torch.nn.functional.normalize(a,dim=-1)
            if bool(((b-(z*b).sum(-1,keepdim=True)*z).norm(dim=-1)<1e-6).any()):
                raise ValueError("NATIVE_AUTHORED_TRS_ROTATION_HOLD")
            return basis6d_v1(v)
        r=rotation(p["rotation6d"])[None]@(
            rotation(q["rotation6d"]).transpose(-1,-2)[None]@rotation(u["rotation6d"]))
        return dict(translation=p["translation"][None]+(u["translation"]-q["translation"][None]),
            rotation6d=torch.cat((r[...,0],r[...,1]),-1),
            logscale=p["logscale"][None]+(u["logscale"]-q["logscale"][None]))


def native_trs_authored_pose_loss_v1(*,bind,predicted_pose,parents,student_skin,
        source_reference,source_motion,posed_xyz,tri,bary,mass):
    """Replay authored commands with predicted bind, reference TRS and skin.

    Sample native triangle corners before barycentric interpolation. No source
    inverse bind, source posed world matrices, generated-to-source match or
    source skin enters execution. Targets are detached. The caller owns exact
    state/address provenance, disjoint fit/evaluation selection, and admission.
    """
    from .material_bind_relation_v1 import NativeMaterialBindRelationV1
    from .native_local_trs_pose_v1 import native_local_trs_skin_matrices_v1
    if (not isinstance(bind,NativeMaterialBindRelationV1)
            or set(predicted_pose)!={"translation","rotation6d","logscale","output_origin_offset"}):
        raise ValueError("NATIVE_AUTHORED_TRS_BIND_DOMAIN")
    x=bind.xyz; n=len(x); j=len(parents); s=len(posed_xyz)
    if (x.shape!=(n,3) or student_skin.shape!=(n,j)
            or not 1<=s<=8 or posed_xyz.shape!=(s,n,3)
            or predicted_pose["output_origin_offset"].shape!=(3,)
            or tri.ndim!=2 or tri.shape[-1]!=3 or tri.dtype!=torch.long
            or not len(tri) or bool(((tri<0)|(tri>=n)).any())
            or bary.shape!=tri.shape or mass.shape!=(len(tri),)
            or any(t.device!=x.device for t in (student_skin,posed_xyz,tri,bary,mass))
            or any(not t.is_floating_point() or not bool(torch.isfinite(t).all())
                for t in (x,student_skin,posed_xyz,bary,mass))
            or bool((bary<0).any()) or bool(((bary.sum(-1)-1).abs()>1e-5).any())
            or bool((mass<0).any()) or not bool(mass.sum()>0)):
        raise ValueError("NATIVE_AUTHORED_TRS_SAMPLE_DOMAIN")
    params=native_reference_relative_trs_v1(
        {k:v for k,v in predicted_pose.items() if k!="output_origin_offset"},
        source_reference,source_motion)
    if params["translation"].shape[0]!=s:
        raise ValueError("NATIVE_AUTHORED_TRS_STATE_COUNT")
    matrices=native_local_trs_skin_matrices_v1(parents,**params,inverse_bind=bind.inverse_bind())
    ids,ix=torch.unique(tri.flatten(),sorted=True,return_inverse=True)
    ix=ix.reshape_as(tri)
    dtype=torch.float64 if x.dtype==torch.float64 else torch.float32
    with torch.autocast(device_type=x.device.type,enabled=False):
        pred=posed_lbs_from_joint_matrices(x[None,ids].to(dtype),
            student_skin[None,ids].to(dtype),matrices[None].to(dtype))[0]
        pred=pred+predicted_pose["output_origin_offset"].to(pred)
        # Target is a native surface position, not a motion execution input.
        delta=pred-posed_xyz.detach()[:,ids].to(pred)
        d=(delta[:,ix]*bary.detach().to(pred)[None,:,:,None]).sum(-2)
        a=mass.detach().to(pred);a=a/a.sum()
        loss=(d.square().sum(-1)*a[None]).sum(-1).mean()
        if not bool(torch.isfinite(loss)):
            raise ValueError("NATIVE_AUTHORED_TRS_NUMERIC_HOLD")
    return loss
