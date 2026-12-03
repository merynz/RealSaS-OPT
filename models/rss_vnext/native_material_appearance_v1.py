from __future__ import annotations

"""Native face-addressed material color samples, not rendered-ray RGB truth.

Source base-color RGB is sRGB-encoded straight color (linear source
material evaluation converted once), alpha is independently measured
effective surface opacity. Source UV/material evaluation belongs to the
Factory; this operator cannot invent it from geometry, visible pixels or
a model. Source labels are native reconstruction inputs/targets only.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from torch import Tensor
from torch.nn import functional as F
from .native_face_layer_truth_v1 import tensor_sha256_v1

SCHEMA="RSSvNext.NativeMaterialAppearance.v1"
POLICY="NATIVE_FACE_BARYCENTRIC_BASE_COLOR_OPACITY_V1"


@dataclass(frozen=True)
class NativeMaterialAppearanceV1:
    face_ids:Tensor
    barycentric:Tensor
    rgba:Tensor
    mass:Tensor
    source_appearance_sha256:str

    def receipt_fields(self,witness,*,manifest,source_key):
        n=len(self.face_ids)
        tensors=(self.barycentric,self.rgba,self.mass)
        if (self.face_ids.shape!=(n,) or self.face_ids.dtype!=torch.long
            or not 1<=n<=2_000_000
            or int(self.face_ids.min())<0 or int(self.face_ids.max())>=len(witness.faces)
            or self.barycentric.shape!=(n,3) or self.rgba.shape!=(n,4)
            or self.mass.shape!=(n,) or self.face_ids.device!=witness.vertices.device
            or any(t.device!=self.face_ids.device or not t.is_floating_point()
                   or not bool(torch.isfinite(t).all()) for t in tensors)
            or bool((self.barycentric<0).any() or (self.barycentric>1).any()
                    or (self.rgba<0).any() or (self.rgba>1).any()
                    or (self.mass<=0).any())
            or not bool(((self.barycentric.float().sum(-1)-1.).abs()<1.e-5).all())
            or not isinstance(self.source_appearance_sha256,str)
            or len(self.source_appearance_sha256)!=64
            or any(c not in "0123456789abcdef" for c in self.source_appearance_sha256)):
            raise ValueError("NATIVE_MATERIAL_APPEARANCE_DOMAIN")
        return dict(schema=SCHEMA,admission_status="QUALIFIED_NATIVE_BASE_COLOR_OPACITY",
            dataset_manifest_sha256=manifest,source_qualification_key=source_key,
            source_asset_sha256=witness.source_asset_sha256,
            source_face_witness_sha256=witness.receipt_sha256(),
            source_appearance_sha256=self.source_appearance_sha256,
            face_ids_sha256=tensor_sha256_v1(self.face_ids),
            barycentric_sha256=tensor_sha256_v1(self.barycentric),
            rgba_sha256=tensor_sha256_v1(self.rgba),mass_sha256=tensor_sha256_v1(self.mass),
            color_space="SRGB_ENCODED_STRAIGHT_BASE_COLOR",
            alpha_semantics="EFFECTIVE_SOURCE_MATERIAL_OPACITY",
            native_corner_material_sampling_independently_verified=True,
            source_mass_measure_independently_verified=True,
            source_lit_ray_rgb_not_base_color=True,rights_source_qualified=True)


def appearance_binding_v1(teacher,manifest):
    from .training_engine import content_fields_sha256
    a=teacher.native_material_appearance
    if a is None:
        return None
    if not isinstance(a,NativeMaterialAppearanceV1):
        raise ValueError("NATIVE_MATERIAL_APPEARANCE_TYPE")
    return content_fields_sha256(a.receipt_fields(teacher.source_face_witness,
        manifest=manifest,source_key=teacher.source_qualification_key))


def admit_native_material_appearance_v1(teacher,manifest,registry):
    a=teacher.native_material_appearance
    if a is None:
        return None
    if not isinstance(a,NativeMaterialAppearanceV1):
        raise ValueError("NATIVE_MATERIAL_APPEARANCE_TYPE")
    expected=a.receipt_fields(teacher.source_face_witness,
        manifest=manifest,source_key=teacher.source_qualification_key)
    row=registry.get(teacher.source_qualification_key+":native_material_appearance")
    if not isinstance(row,Mapping) or any(row.get(k)!=v for k,v in expected.items()):
        raise ValueError("NATIVE_MATERIAL_APPEARANCE_NOT_ADMITTED")
    return a


@torch.no_grad()
def native_material_appearance_context_v1(witness,appearance):
    """Bounded native sample-to-raw-corner feature reduction.

    Not coordinate-nearest transfer. Missing rows have presence zero,
    transparent measured rows presence one. Color moments alone do not
    guarantee high-frequency texture reconstruction.
    """
    n=len(witness.vertices)
    out=witness.vertices.new_zeros(n,5,dtype=torch.float32)
    if appearance is None:
        return out
    moment=out[:,:4].clone()
    mass=out[:,4].clone()
    total=appearance.mass.detach().double().sum()
    if not bool(torch.isfinite(total)) or not bool(total>0):
        raise ValueError("NATIVE_MATERIAL_APPEARANCE_MASS_DOMAIN")
    for start in range(0,len(appearance.face_ids),8192):
        sl=slice(start,start+8192)
        ids=witness.faces[appearance.face_ids[sl]].reshape(-1)
        rgba=appearance.rgba[sl].detach().float()
        rgba=torch.cat((rgba[:,:3]*rgba[:,3:],rgba[:,3:]),-1)
        measure=(appearance.barycentric[sl].detach().float()*
                 (appearance.mass[sl,None].detach().double()/total).float()).reshape(-1)
        moment.index_add_(0,ids,(rgba[:,None,:]*measure.reshape(-1,3,1)).reshape(-1,4))
        mass.index_add_(0,ids,measure)
    known=mass>0
    out[known,:4]=moment[known]/mass[known,None]
    out[:,4]=known.float()
    if not bool(torch.isfinite(out).all()):
        raise ValueError("NATIVE_MATERIAL_APPEARANCE_CONTEXT_NONFINITE")
    return out


def native_material_appearance_loss_v1(domain,out,witness,appearance):
    """Native face+barycentric reconstruction; no generated-mesh matcher."""
    total=out.surface_h.new_zeros((),dtype=torch.float32)
    mass=appearance.mass.detach().double()
    scale=mass.sum()
    if not bool(torch.isfinite(scale)) or not bool(scale>0):
        raise ValueError("NATIVE_MATERIAL_APPEARANCE_MASS_DOMAIN")
    mass=(mass/scale).float()
    alpha=appearance.rgba[:,3].detach().float()
    rgb_mass=mass*alpha
    rgb_denom=rgb_mass.sum().clamp_min(1.e-12)
    from torch.utils.checkpoint import checkpoint
    for start in range(0,len(appearance.face_ids),2048):
        sl=slice(start,start+2048)
        ids=witness.faces[appearance.face_ids[sl]]
        bary=appearance.barycentric[sl].detach()
        target=appearance.rgba[sl].detach().float()
        def block(h,xyz,ids=ids,bary=bary,target=target,wm=mass[sl],wr=rgb_mass[sl]):
            logits=domain.query_appearance(h,xyz,ids,bary).float()
            err=(logits[:,:3].sigmoid()-target[:,:3]).square().mean(-1)
            # Explicit residual-scale prediction, not calibrated uncertainty.
            uncertainty=F.smooth_l1_loss(logits[:,4],(err.detach()+1.e-4).log(),reduction="none")
            opacity=F.binary_cross_entropy_with_logits(logits[:,3],target[:,3],reduction="none")
            return ((err+.05*uncertainty)*wr).sum()/rgb_denom+(opacity*wm).sum()
        total=total+checkpoint(block,out.surface_h,out.xyz,use_reentrant=False)
    if not bool(torch.isfinite(total)):
        raise ValueError("NATIVE_MATERIAL_APPEARANCE_LOSS_NONFINITE")
    return total
