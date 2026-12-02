from __future__ import annotations

"""Reference field ABI, mathematically reimplemented without vendoring renderer code.

The carrier here is concatenated sampled triplane features (240 dimensions).
Legacy 384-dimensional residual H readouts are not compatible by shape or semantics.
"""
from dataclasses import dataclass
from typing import Mapping
import torch
from torch import Tensor, nn
import torch.nn.functional as F

ROLE_ORDER = ("hair","face","body","cloth")
PLANE_ORDER = ("XY","XZ","ZY")
BODY_EXTENT = (1.4,1.4,2.1)
BODY_CELLS = (100,100,150)
HIGHRES_BODY_CELLS = (256,256,384)
FC_WEIGHT_SCALE = .5
FC_RAW_SCALE = .1
DEFORMATION_MULTIPLIER = 4.
PROFILE = "REFERENCE_SLRM_XY_XZ_ZY_CONCAT240_V1"


def sample_reference_carrier_v1(planes: Tensor, xyz: Tensor) -> Tensor:
    if (planes.ndim!=5 or planes.shape[1:3]!=(3,80)
        or xyz.ndim!=3 or xyz.shape[0]!=planes.shape[0] or xyz.shape[-1]!=3
        or xyz.device!=planes.device or not xyz.is_floating_point()
        or not planes.is_floating_point() or not bool(torch.isfinite(xyz).all())):
        raise ValueError("REFERENCE_FIELD_SAMPLE_DOMAIN")
    b,_,c,h,w=planes.shape
    x,y,z=xyz.unbind(-1)
    uv=torch.stack((torch.stack((x,y),-1),torch.stack((x,z),-1),
                    torch.stack((z,y),-1)),1)
    uv=uv.reshape(b*3,1,xyz.shape[1],2).to(planes.dtype)
    sampled=F.grid_sample(planes.reshape(b*3,c,h,w),uv,
                          mode="bilinear",padding_mode="zeros",align_corners=False)
    return sampled.reshape(b,3,c,xyz.shape[1]).permute(0,3,1,2).reshape(b,xyz.shape[1],240)


def _mlp(in_dim, out_dim):
    widths=(in_dim,64,64,64,out_dim)
    layers=[]
    for i,(a,b) in enumerate(zip(widths,widths[1:])):
        layer=nn.Linear(a,b)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if i<3:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def reference_rgb(logits):
    return 1.002*logits.sigmoid()-.001


class ReferenceNeRFFieldV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=_mlp(240,4)
        self.semantic_net=_mlp(240,4)

    def forward(self, planes, xyz):
        h=sample_reference_carrier_v1(planes,xyz)
        raw=self.net(h)
        logits=self.semantic_net(h)
        return dict(H=h,sigma=raw[...,:1],rgb=reference_rgb(raw[...,1:]),
                    semantic_logits=logits,semantic=logits.softmax(-1))

    def restore_ancestor(self, checkpoint: Mapping):
        source=checkpoint.get("state_dict")
        if not isinstance(source,Mapping):
            raise ValueError("REFERENCE_NERF_ANCESTOR_STATE")
        prefix="lrm_generator.synthesizer.decoder."
        inherited={k[len(prefix):]:v for k,v in source.items() if k.startswith(prefix)}
        expected={k:v for k,v in self.state_dict().items() if k.startswith("net.")}
        if set(inherited)!=set(expected):
            raise ValueError("REFERENCE_NERF_ANCESTOR_KEYS")
        for k,v in inherited.items():
            if (not isinstance(v,Tensor) or v.shape!=expected[k].shape
                or not v.is_floating_point() or not bool(torch.isfinite(v).all())):
                raise ValueError("REFERENCE_NERF_ANCESTOR_TENSOR:"+k)
        info=self.load_state_dict(inherited,strict=False)
        if set(info.missing_keys)!={k for k in self.state_dict() if k.startswith("semantic_net.")} or info.unexpected_keys:
            raise ValueError("REFERENCE_NERF_ANCESTOR_LOAD")
        return tuple(sorted(inherited))


class ReferenceMeshFieldV1(nn.Module):
    def __init__(self):
        super().__init__()
        self.net_sdf=_mlp(240,1)
        self.net_rgb=_mlp(240,3)
        self.net_deformation=_mlp(240,3)
        self.net_weight=_mlp(8*240,21)
        self.semantic_net=_mlp(240,4)

    def forward(self,planes,xyz):
        h=sample_reference_carrier_v1(planes,xyz)
        logits=self.semantic_net(h)
        return dict(H=h,field=self.net_sdf(h).squeeze(-1),
                    rgb=reference_rgb(self.net_rgb(h)),semantic_logits=logits,
                    semantic=logits.softmax(-1),
                    deformation_raw=self.net_deformation(h))

    def cube_parameters(self,corner_h):
        if corner_h.ndim!=4 or corner_h.shape[-2:]!=(8,240):
            raise ValueError("REFERENCE_FIELD_CUBE_CARRIER")
        return FC_RAW_SCALE*self.net_weight(corner_h.flatten(-2))


def reference_semantic_signed_v1(field, probability, level):
    if (type(level) is not int or level not in (0,1,2) or probability.shape!=(*field.shape,4)):
        raise ValueError("REFERENCE_FIELD_SEMANTIC_LEVEL")
    if level==0:
        return field
    keep=(1,2,3) if level==1 else (1,2)
    drop=(0,) if level==1 else (0,3)
    return torch.maximum(field,probability[...,list(drop)].amax(-1)-probability[...,list(keep)].amax(-1))


@dataclass(frozen=True)
class ReferenceGridV1:
    cells: tuple[int,int,int]=BODY_CELLS
    extent: tuple[float,float,float]=BODY_EXTENT
    def validate(self):
        from .sparse_layer_sign_scan_v1 import qualify_sparse_resolution_v1
        qualify_sparse_resolution_v1(self.cells)
        import math
        if (type(self.extent) is not tuple or len(self.extent)!=3
            or any(type(x) not in (int,float) or not math.isfinite(x) or x<=0 for x in self.extent)):
            raise ValueError("REFERENCE_GRID_EXTENT")
        return self

    def xyz(self,ids,*,dtype=torch.float32):
        self.validate()
        nx,ny,nz=self.cells
        if (ids.ndim!=1 or ids.dtype!=torch.long or
            bool((ids<0).any()) or bool((ids>=(nx+1)*(ny+1)*(nz+1)).any())):
            raise ValueError("REFERENCE_GRID_VERTEX_ID")
        idx=torch.stack((ids//((ny+1)*(nz+1)),ids//(nz+1)%(ny+1),ids%(nz+1)),dim=-1)
        # Published grid rounds the unit lattice to 5 decimals before centering.
        unit=torch.round(idx.float()/idx.new_tensor(self.cells).float()*1e5)/1e5-.5
        return (unit*unit.new_tensor(self.extent)).to(dtype)

    def deform(self, xyz, raw):
        if xyz.shape!=raw.shape or xyz.shape[-1]!=3:
            raise ValueError("REFERENCE_GRID_DEFORMATION_DOMAIN")
        return xyz+raw.tanh()/(self.cells[2]*DEFORMATION_MULTIPLIER)


def render_reference_midpoints_v1(*, rgb, sigma, probability, depth, level):
    """Released renderer math, including its epsilon-renormalized semantic output."""
    if (type(level) is not int or level not in (0,1,2)
        or depth.ndim!=4 or depth.shape[-1]!=1 or depth.shape[-2]<2
        or sigma.shape!=depth.shape or rgb.shape!=(*depth.shape[:-1],3)
        or probability.shape!=(*depth.shape[:-1],4)
        or not bool((depth[...,1:,:]>=depth[...,:-1,:]).all())):
        raise ValueError("REFERENCE_RAY_MIDPOINT_DOMAIN")
    def mid(t):
        return (t[...,1:,:]+t[...,:-1,:])*.5
    alpha=-torch.expm1(-F.softplus(mid(sigma)-1)*(depth[...,1:,:]-depth[...,:-1,:]))
    p=mid(probability)
    if level:
        keep=p.new_tensor([0.,1.,1.,1. if level==1 else 0.])
        mass=(p*keep).sum(-1,keepdim=True)
        alpha=alpha*mass
        p=((p+1e-6)*keep)/(mass+1e-6)
    trans=torch.cumprod(torch.cat((torch.ones_like(alpha[...,:1,:]),1-alpha+1e-10),-2),-2)[...,:-1,:]
    weights=alpha*trans
    opacity=weights.sum(-2)
    d=(weights*mid(depth)).sum(-2)
    return dict(rgb=(weights*mid(rgb)).sum(-2)+1-opacity,
                depth=d.clamp(depth.min(),depth.max()),
                semantic=(weights*p).sum(-2),alpha=opacity,weights=weights)
