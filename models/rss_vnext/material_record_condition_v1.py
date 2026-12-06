from __future__ import annotations

"""Observation-only record conditioning; not an upstream execution receipt."""
from dataclasses import dataclass
from hashlib import sha256
import json

import torch
from torch import Tensor, nn

POLICY = 'ORIGINAL_IMAGE_H_COMPLETE_PLANES_SPARSE_SHAPE_SLAT_INDEXED_PROPOSAL_V1'
G_WIDTH = 32  # microsoft/TRELLIS.2-4B shape SLAT, not texture SLAT


def tensor_pin_v1(t: Tensor) -> str:
    x = t.detach().cpu().contiguous()
    header = json.dumps(dict(dtype=str(x.dtype),shape=list(x.shape)),sort_keys=True,separators=(',',':')).encode('utf8')
    return sha256(header+b'\x00'+x.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def _pin(s, n=64):
    return type(s) is str and len(s)==n and all(c in '0123456789abcdef' for c in s)


@dataclass(frozen=True)
class MaterialShapeProposalV1:
    """Unmodified upstream sparse rows and indexed decoded triangles.

    Frame maps are explicit affine maps into canonical A-pose IRIS units.
    Grid map consumes integer sparse coordinates (including any center offset).
    Geometry here is a predicted proposal, not native bind geometry.
    """
    source_rgba_sha256: str
    upstream_revision: str
    checkpoint_manifest_sha256: str
    preprocessing_sha256: str
    grid_resolution: int
    coords: Tensor
    features: Tensor
    vertices: Tensor
    faces: Tensor
    grid_to_a: Tensor
    mesh_to_a: Tensor

    def validate(self):
        if (not _pin(self.source_rgba_sha256) or not _pin(self.upstream_revision,40)
                or not _pin(self.checkpoint_manifest_sha256) or not _pin(self.preprocessing_sha256)
                or type(self.grid_resolution) is not int or not 1<=self.grid_resolution<=4096):
            raise ValueError('MATERIAL_PROPOSAL_PROVENANCE_DOMAIN')
        c,g,x,f=self.coords,self.features,self.vertices,self.faces
        if (c.ndim!=2 or c.shape[1]!=3 or c.dtype!=torch.long or not len(c)
                or g.shape!=(len(c),G_WIDTH) or x.ndim!=2 or x.shape[1]!=3 or not len(x)
                or f.ndim!=2 or f.shape[1]!=3 or f.dtype!=torch.long or not len(f)
                or any(t.device!=g.device for t in (c,x,f,self.grid_to_a,self.mesh_to_a))
                or bool(((c<0)|(c>=self.grid_resolution)).any())
                or len(torch.unique(c,dim=0))!=len(c)
                or bool(((f<0)|(f>=len(x))).any())):
            raise ValueError('MATERIAL_PROPOSAL_INDEX_DOMAIN')
        for t in (g,x,self.grid_to_a,self.mesh_to_a):
            if not t.is_floating_point() or t.requires_grad or not bool(torch.isfinite(t).all()):
                raise ValueError('MATERIAL_PROPOSAL_FROZEN_NUMERIC_DOMAIN')
        for m in (self.grid_to_a,self.mesh_to_a):
            if (m.shape!=(4,4) or not torch.equal(m[3],m.new_tensor([0,0,0,1]))
                    or not bool(torch.linalg.det(m[:3,:3].double())>0)):
                raise ValueError('MATERIAL_PROPOSAL_FRAME_DOMAIN')
        a=self._apply(c,self.grid_to_a); v=self._apply(x,self.mesh_to_a)
        if not bool(torch.isfinite(a).all() and torch.isfinite(v).all()) or bool((a.abs()>1.00001).any() or (v.abs()>1.00001).any()):
            raise ValueError('MATERIAL_PROPOSAL_FRAME_HOLD')
        return a,v

    @staticmethod
    def _apply(x,m):
        return x.double()@m[:3,:3].double().T+m[:3,3].double()

    def binding_fields(self):
        self.validate()
        return dict(schema='RSSvNext.PredictedShapeProposal.v1',source_rgba_sha256=self.source_rgba_sha256,
            upstream_revision=self.upstream_revision,checkpoint_manifest_sha256=self.checkpoint_manifest_sha256,
            preprocessing_sha256=self.preprocessing_sha256,grid_resolution=self.grid_resolution,
            **{k+'_sha256':tensor_pin_v1(getattr(self,k)) for k in ('coords','features','vertices','faces','grid_to_a','mesh_to_a')})


class MaterialRecordConditionerV1(nn.Module):
    """Five distinct banks; no pooling away original tokens or sparse H/G.

    P face tokens use oriented geometric moments and indexed vertex valence.
    The raw indexed proposal remains separately available to the edit program;
    face features do not claim to encode all incidence injectively.
    """
    def __init__(self, *, width: int, image_width: int, plane_channels: int):
        super().__init__()
        self.width,self.image_width,self.plane_channels=width,image_width,plane_channels
        self.image=nn.Linear(image_width+2,width)
        self.local=nn.Linear(width+3,width)
        self.plane=nn.Linear(plane_channels+5,width)
        self.sparse=nn.Linear(G_WIDTH+3,width)
        self.face=nn.Linear(9,width)
        self.bank_type=nn.Parameter(torch.zeros(5,width))

    def forward(self,original: Tensor,h: Tensor,xyz: Tensor,plane_tokens: Tensor,
                proposal: MaterialShapeProposalV1,*,max_tokens: int=524288,
                anatomical_frame=None,live_h=False):
        if type(proposal) is not MaterialShapeProposalV1:
            raise ValueError('MATERIAL_RECORD_PROPOSAL_REQUIRED')
        a,v=proposal.validate()
        if (type(live_h) is not bool or original.requires_grad or xyz.requires_grad
                or (live_h and (not self.training or not torch.is_grad_enabled()
                    or not h.requires_grad or not plane_tokens.requires_grad))
                or (not live_h and (h.requires_grad or plane_tokens.requires_grad))):
            raise ValueError('MATERIAL_RECORD_CONDITION_DOMAIN')
        if (original.ndim!=4 or original.shape[0]!=1 or min(original.shape[1:3])<1
                or original.shape[-1]!=self.image_width or h.ndim!=3 or h.shape[0]!=1
                or not h.shape[1] or h.shape[-1]!=self.width or xyz.shape!=(*h.shape[:2],3)
                or plane_tokens.ndim!=3 or plane_tokens.shape[0]!=1 or not plane_tokens.shape[1]
                or plane_tokens.shape[-1]!=self.plane_channels+5
                or any(t.device!=h.device or not t.is_floating_point() or not bool(torch.isfinite(t).all())
                    for t in (original,h,xyz,plane_tokens)) or proposal.features.device!=h.device
                or bool((xyz.abs()>1.00001).any())):
            raise ValueError('MATERIAL_RECORD_CONDITION_DOMAIN')
        views,patches=original.shape[1:3]
        size=views*patches+h.shape[1]+plane_tokens.shape[1]+len(a)+len(proposal.faces)
        if type(max_tokens) is not int or max_tokens<1 or size>max_tokens:
            raise ValueError('MATERIAL_RECORD_CONDITION_BUDGET_HOLD')
        dtype=self.bank_type.dtype
        def cast(t): return t.to(dtype=dtype)
        view=torch.arange(views,device=h.device,dtype=torch.float32)/max(1,views-1)
        patch=torch.arange(patches,device=h.device,dtype=torch.float32)/max(1,patches-1)
        ids=torch.stack(torch.meshgrid(view,patch,indexing='ij'),-1)[None]
        if anatomical_frame is not None:
            from .material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
            if not isinstance(anatomical_frame,ObservationAnatomicalFrameV1):
                raise ValueError("MATERIAL_RECORD_OBSERVATION_FRAME_REQUIRED")
            a,v=anatomical_frame.points(a),anatomical_frame.points(v)
            xyz=anatomical_frame.points(xyz)
            plane_tokens=anatomical_frame.plane_tokens(plane_tokens)
        tri=v[proposal.faces]
        centroid=tri.mean(1)
        cross=torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1)
        degree=torch.bincount(proposal.faces.flatten(),minlength=len(v)).double().log1p()
        d=degree[proposal.faces].sort(-1).values
        banks=(self.image(cast(torch.cat((original,ids.to(original)), -1)).flatten(1,2)),
               self.local(cast(torch.cat((h,xyz.to(h)), -1))),self.plane(cast(plane_tokens)),
               self.sparse(cast(torch.cat((proposal.features.double(),a),-1)))[None],
               self.face(cast(torch.cat((centroid,cross,d),-1)))[None])
        out=torch.cat(tuple(b+self.bank_type[i] for i,b in enumerate(banks)),dim=1)
        if not bool(torch.isfinite(out).all()):
            raise ValueError('MATERIAL_RECORD_CONDITION_NONFINITE')
        return out
