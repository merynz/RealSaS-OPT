from __future__ import annotations

"""Independent native material-hit supervision, not geometric coverage.

Each source ray supplies an ordered, complete list of material surface hits
with canonical rest positions. Source hit addresses are LOSS ONLY. The
student's RGB and material opacity are both projections of the same H.
No density-to-opacity conversion or generated image as ground truth.
This is not a posed student mesh multi-hit rasterizer.
"""
from dataclasses import dataclass
import torch
from torch import Tensor
from torch.nn import functional as F

SCHEMA = "RealSaS.RSSvNext.SourceMaterialHitTeacher.v1"
MAX_HITS = 8
MAX_SAMPLES = 65536
CHUNK = 8192


@dataclass(frozen=True)
class SourceMaterialHitTeacherV1:
    rest_xyz: Tensor      # [1,R,K,3], native inverse-deformed surface samples
    depth: Tensor         # [1,R,K], independently measured posed ray depth
    rgb: Tensor           # [1,R,K,3], straight color, same space as composite
    opacity: Tensor       # [1,R,K], material opacity, NOT coverage
    valid: Tensor         # [1,R,K], contiguous ordered hits
    qualified: Tensor     # [1,R], complete rays only, no truncated/unknown layers
    rgb_white: Tensor     # [1,R,3], independent source material composite
    alpha: Tensor         # [1,R,1], independent source material composite
    source_material_binding_sha256: str

    def validate(self, device):
        xyz=self.rest_xyz
        if (not isinstance(xyz,Tensor) or xyz.ndim!=4 or xyz.shape[0]!=1
            or xyz.shape[-1]!=3):
            raise ValueError("RSS_MATERIAL_HIT_DOMAIN")
        b,r,k,_=xyz.shape
        if not 1<=r or not 1<=k<=MAX_HITS or r*k>MAX_SAMPLES:
            raise ValueError("RSS_MATERIAL_HIT_BUDGET")
        shapes=((xyz,(b,r,k,3)),(self.depth,(b,r,k)),(self.rgb,(b,r,k,3)),
                (self.opacity,(b,r,k)),(self.valid,(b,r,k)),
                (self.qualified,(b,r)),(self.rgb_white,(b,r,3)),(self.alpha,(b,r,1)))
        for t,shape in shapes:
            if not isinstance(t,Tensor) or t.shape!=shape or t.device!=device:
                raise ValueError("RSS_MATERIAL_HIT_SHAPE")
        if (self.valid.dtype!=torch.bool or self.qualified.dtype!=torch.bool
            or not bool(self.qualified.any())
            or bool((self.valid[...,1:] & ~self.valid[...,:-1]).any())
            or not bool(self.valid[self.qualified].any())
            or bool((self.valid & ~self.qualified.unsqueeze(-1)).any())):
            raise ValueError("RSS_MATERIAL_HIT_COMPLETENESS")
        for t in (xyz,self.depth,self.rgb,self.opacity,self.rgb_white,self.alpha):
            if not t.is_floating_point() or not bool(torch.isfinite(t).all()):
                raise ValueError("RSS_MATERIAL_HIT_FINITE")
        for t in (self.rgb,self.opacity,self.rgb_white,self.alpha):
            if bool(((t<0)|(t>1)).any()):
                raise ValueError("RSS_MATERIAL_HIT_RANGE")
        if (bool((self.depth[self.valid]<=0).any())
            or bool(((self.depth[...,1:]<=self.depth[...,:-1]) & self.valid[...,1:]).any())):
            raise ValueError("RSS_MATERIAL_HIT_DEPTH_ORDER")
        if (type(self.source_material_binding_sha256) is not str
            or len(self.source_material_binding_sha256)!=64
            or any(c not in "0123456789abcdef" for c in self.source_material_binding_sha256)):
            raise ValueError("RSS_MATERIAL_HIT_BINDING")
        # The independently rendered composite must be consistent with the
        # declared straight RGB, material opacity and complete depth order.
        rgb,alpha=composite_material_hits_v1(self.rgb,self.opacity,self.valid)
        q=self.qualified
        if (not torch.allclose(rgb[q],self.rgb_white[q].float(),atol=2/255,rtol=0)
            or not torch.allclose(alpha[q],self.alpha[q].float(),atol=2/255,rtol=0)):
            raise ValueError("RSS_MATERIAL_HIT_SOURCE_COMPOSITE_DRIFT")

    def receipt_fields(self,digest):
        return {
            "material_hit_schema":SCHEMA,
            "material_hit_source_binding_sha256":self.source_material_binding_sha256,
            **{"material_hit_"+k+"_sha256":digest(getattr(self,k)) for k in
               ("rest_xyz","depth","rgb","opacity","valid","qualified","rgb_white","alpha")},
            "material_hit_independent_source_renderer":True,
            "material_hit_complete_depth_order":True,
            "material_hit_opacity_is_not_coverage_or_density":True,
            "material_hit_generated_truth":False,
            "material_hit_loss_only":True,
        }


def composite_material_hits_v1(rgb: Tensor, opacity: Tensor, valid: Tensor):
    """Front-to-back premultiplied over; output white matte and alpha."""
    a=opacity.float()*valid
    rgb=rgb.float()
    transmit=torch.cat((torch.ones_like(a[...,:1]),
                         torch.cumprod(1.-a[...,:-1],dim=-1)),dim=-1)
    weight=a*transmit
    alpha=weight.sum(dim=-1,keepdim=True)
    white=(rgb*weight.unsqueeze(-1)).sum(dim=-2)+(1.-alpha)
    return white,alpha


def qualified_surface_material_hit_loss_v1(*,model,state,target,receipt,tensor_digest):
    target.validate(state.scene_triplanes.device)
    if any(receipt.get(k)!=v for k,v in target.receipt_fields(tensor_digest).items()):
        raise ValueError("RSS_MATERIAL_HIT_RECEIPT_DRIFT")
    head=getattr(model,"graphics_material_opacity",None)
    if head is None or not model.cfg.surface_material_opacity_enabled:
        raise ValueError("RSS_MATERIAL_HIT_HEAD_REQUIRED")
    if (state.scene_conditioning_authority!="GENERATED_SIX_VIEW_SHARED_SCENE"
        or state.camera_features is not None):
        raise ValueError("RSS_MATERIAL_HIT_SOURCE_CONDITIONING")
    # Query only supported material hits. Padding is never an H observation.
    points=target.rest_xyz[target.valid]
    rgb_logits=[]
    opacity_logits=[]
    for chunk in points.split(CHUNK):
        h=model.iris.query(state.scene_triplanes,
                           chunk[None].to(state.scene_triplanes.dtype))["H"]
        rgb=model.graphics(h)
        opacity=head(h)
        if rgb.shape!=(1,len(chunk),5) or opacity.shape!=(1,len(chunk),1):
            raise RuntimeError("RSS_MATERIAL_HIT_HEAD_ABI")
        rgb_logits.append(rgb[0,:,:3].float())
        opacity_logits.append(opacity[0,:,0].float())
    rgb=torch.sigmoid(torch.cat(rgb_logits))
    logits=torch.cat(opacity_logits)
    alpha=torch.sigmoid(logits)
    predicted_rgb=torch.zeros_like(target.rgb,dtype=torch.float32)
    predicted_alpha=torch.zeros_like(target.opacity,dtype=torch.float32)
    predicted_rgb[target.valid]=rgb
    predicted_alpha[target.valid]=alpha
    white,coverage=composite_material_hits_v1(predicted_rgb,predicted_alpha,target.valid)
    q=target.qualified
    # Supervise intrinsic opacity separately from composited pixels;
    # opaque front layers cannot erase valid rear-layer material gradients.
    parts={
        "material_rgb":F.smooth_l1_loss(rgb,target.rgb[target.valid].float()),
        "material_opacity":F.binary_cross_entropy_with_logits(logits,target.opacity[target.valid].float()),
        "material_composite_rgb":F.smooth_l1_loss(white[q],target.rgb_white[q].float()),
        "material_composite_alpha":F.smooth_l1_loss(coverage[q],target.alpha[q].float()),
    }
    total=sum(parts.values())
    if not bool(torch.isfinite(total)):
        raise RuntimeError("RSS_MATERIAL_HIT_LOSS_NONFINITE")
    return total,parts
