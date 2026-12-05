from __future__ import annotations

"""Native same-address anonymous removal intervention, not cross-mesh matching."""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor
from .native_face_layer_truth_v1 import tensor_sha256_v1
from .surface_appearance_lattice_v1 import lattice_barycentric_v1
from .student_layered_raster_v1 import layered_student_rgba_v1


@dataclass(frozen=True)
class NativeSLRSubsetV1:
    camera: Tensor # anatomical reference camera, 13D
    anchor_face: int # native indexed intervention address
    removed_face_mask: Tensor # independent source evidence, never forward
    rgba_white: Tensor # [2,H,W,4], full/removal sRGB white RGB and alpha
    valid: Tensor # independently measured pixels

    def receipt_fields(self,witness,canonical,*,manifest,source_key):
        return dict(schema="RSSvNext.NativeAnatomicalAnonymousSubsetRender.v1",
            dataset_manifest_sha256=manifest,source_qualification_key=source_key,
            source_witness_sha256=witness.receipt_sha256(),
            canonical_frame_sha256=canonical.frame.sha256(),
            posed_global_sha256=tensor_sha256_v1(canonical.posed_global),
            independent_reference_xyz_sha256=tensor_sha256_v1(canonical.observed_reference_xyz),
            camera_sha256=tensor_sha256_v1(self.camera),anchor_face=self.anchor_face,
            removed_faces_sha256=tensor_sha256_v1(self.removed_face_mask),
            rgba_sha256=tensor_sha256_v1(self.rgba_white),valid_sha256=tensor_sha256_v1(self.valid),
            independently_rendered_same_pose_camera=True,
            source_removal_instance_independently_qualified=True,
            source_color_policy="SRGB_WHITE_COMPOSITE_AND_ALPHA_V1",
            no_generated_prediction_as_source=True,rights_source_qualified=True)

    def admit(self,witness,canonical,*,manifest,source_key,registry):
        f=witness.faces
        t=self.rgba_white
        if (type(self.anchor_face) is not int or not 0<=self.anchor_face<len(f)
                or self.removed_face_mask.shape!=(len(f),) or self.removed_face_mask.dtype!=torch.bool
                or not bool(self.removed_face_mask[self.anchor_face])
                or self.camera.shape!=(13,) or t.ndim!=4 or t.shape[0]!=2 or t.shape[-1]!=4
                or not 8<=t.shape[1]<=1024 or not 8<=t.shape[2]<=1024
                or self.valid.shape!=t.shape[:-1] or self.valid.dtype!=torch.bool
                or not bool(self.valid.flatten(1).any(-1).all())
                or any(x.device!=f.device for x in (self.camera,t,self.valid,self.removed_face_mask))
                or not t.is_floating_point() or not bool(torch.isfinite(t).all())
                or bool(((t<0)|(t>1)).any())):
            raise ValueError("MATERIAL_SLR_SUBSET_SOURCE_DOMAIN")
        from .realsas_flexicubes_mesh_render_v1 import _camera_check
        _camera_check(self.camera[None,None])
        fields=self.receipt_fields(witness,canonical,manifest=manifest,source_key=source_key)
        row=registry.get(source_key+":native_slr_subset")
        if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in fields.items()):
            raise ValueError("MATERIAL_SLR_SUBSET_SOURCE_RECEIPT_HOLD")
        return self


def material_subset_rgba_v1(domain,out,faces,pred,*,camera,anchor_face,height,width,
                           subdivision,max_faces,max_queries,max_layers,samples):
    if (type(max_queries) is not int or max_queries<1 or type(max_faces) is not int
            or not 1<=len(faces)<=max_faces or not 0<=anchor_face<len(faces)):
        raise ValueError("MATERIAL_SLR_SUBSET_BUDGET")
    bary=lattice_barycentric_v1(subdivision,device=faces.device,dtype=torch.float32)
    n=len(bary)
    if len(faces)*n>max_queries:
        raise ValueError("MATERIAL_SLR_SUBSET_QUERY_BUDGET_HOLD")
    rows=[]
    for f in faces.split(max(1,8192//n)):
        ids=f[:,None].expand(-1,n,-1).reshape(-1,3)
        b=bary[None].expand(len(f),-1,-1).reshape(-1,3)
        rows.append(domain.query_appearance(out.surface_h,out.xyz,ids,b).float().reshape(len(f),n,5))
    logits=torch.cat(rows)
    x=out.xyz[0].float()
    cam=camera.detach().float()
    d=x-cam[:3]; z=d@cam[9:12]
    with torch.no_grad():
        lo,hi=z.min()-.05,z.max()+.05
    clip=torch.stack(((d@cam[3:6])/cam[12],(d@cam[6:9])/cam[12],
        (z-lo)*2/(hi-lo)-1,torch.ones_like(z)),-1)[None]
    e=pred.instance_embedding
    # Student-predicted membership, anchor itself removed. No source mask.
    keep=1-(8*(e*e[anchor_face]).sum(-1)-4).sigmoid()
    keep=keep.index_fill(0,faces.new_tensor([anchor_face]),0.)
    kw=dict(clip=clip,faces=faces,lattice=logits,opacity=logits[...,3],
        subdivision=subdivision,height=height,width=width,max_faces=max_faces,
        max_layers=max_layers,samples=samples)
    result=[]
    for k in (None,keep):
        rgb,alpha=layered_student_rgba_v1(face_keep=k,**kw)
        result.append(torch.cat((rgb,alpha),-1).flip(0))
    return torch.stack(result)


def native_slr_subset_loss_v1(domain,out,witness,pred,target,canonical,*,manifest,source_key,registry,budgets):
    if type(target) is not NativeSLRSubsetV1 or not isinstance(budgets,Mapping):
        raise ValueError("MATERIAL_SLR_SUBSET_TARGET_REQUIRED")
    target.admit(witness,canonical,manifest=manifest,source_key=source_key,registry=registry)
    if set(budgets)!={"subdivision","max_faces","max_queries","max_layers","samples"}:
        raise ValueError("MATERIAL_SLR_SUBSET_BUDGET")
    actual=material_subset_rgba_v1(domain,out,witness.faces,pred,camera=target.camera,
        anchor_face=target.anchor_face,height=target.rgba_white.shape[1],
        width=target.rgba_white.shape[2],**budgets)
    error=(actual-target.rgba_white.detach().to(actual)).square().mean(-1)
    return torch.stack([error[k][target.valid[k]].mean() for k in range(2)]).mean()
