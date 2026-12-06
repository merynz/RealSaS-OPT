from __future__ import annotations

"""Observation-only IRIS-grid to anatomy; native extent never enters forward."""
from dataclasses import dataclass
import math
import torch
from torch import Tensor, nn
import torch.nn.functional as F
from .material_canonical_frame_v1 import CanonicalGridAdapterV1

POLICY="PREDICTED_IRIS_GRID_TO_ANATOMY_DUAL_BANK_V1"


@dataclass(frozen=True)
class ObservationAnatomicalFrameV1:
    center: Tensor
    log_scale: Tensor  # log anatomical units per IRIS grid unit

    def scale(self):
        s=self.log_scale.double().exp()
        if (self.center.shape!=(3,) or self.log_scale.ndim!=0
                or not bool(torch.isfinite(self.center).all() and torch.isfinite(s))
                or not bool(s>0)):
            raise ValueError("OBSERVATION_ANATOMICAL_FRAME_NUMERIC_HOLD")
        return s

    def points(self, grid_xyz):
        return grid_xyz.double()*self.scale()+self.center.double()

    def grid_points(self, anatomical_xyz):
        """Inverse of points(), retaining FP64 address arithmetic."""
        if (anatomical_xyz.shape[-1:]!=(3,) or not anatomical_xyz.is_floating_point()
                or anatomical_xyz.device!=self.center.device
                or not bool(torch.isfinite(anatomical_xyz).all())):
            raise ValueError("OBSERVATION_ANATOMICAL_QUERY_DOMAIN")
        return (anatomical_xyz.double()-self.center.double())/self.scale()

    def plane_tokens(self, tokens):
        # Existing plane addresses are TESSA half-grid UV plus XY/XZ/YZ.
        # Transform only the represented axes; never fabricate a third one.
        from models.iris.vnext.coordinate_contract_v1 import TRIPLANE_AXES_V1
        uv,ids=tokens[...,-5:-3],tokens[...,-3:]
        if (not bool(((ids==0)|(ids==1)).all()) or not bool((ids.sum(-1)==1).all())):
            raise ValueError("OBSERVATION_ANATOMICAL_PLANE_ADDRESS")
        offsets=torch.stack(tuple(self.center[list(a)] for a in TRIPLANE_AXES_V1))
        uv_a=2.*uv.double()*self.scale()+ids.double()@offsets.double()
        return torch.cat((tokens[...,:-5].double(),uv_a,ids.double()),-1)

    def as_adapter(self):
        return CanonicalGridAdapterV1(self.center.detach().double().clone(),float(self.scale().detach()),1.)

    def supervision_loss(self,target):
        if not isinstance(target,CanonicalGridAdapterV1) or target.center.device!=self.center.device:
            raise ValueError("OBSERVATION_ANATOMICAL_TARGET_DOMAIN")
        # Target is loss-only; independent grid alignment, not arbitrary bbox.
        return (F.smooth_l1_loss(self.center.double(),target.center.detach())+
                F.smooth_l1_loss(self.log_scale.double(),self.log_scale.new_tensor(
                    math.log(1./target.factor)).double()))


class ObservationAnatomicalFrameHeadV1(nn.Module):
    """Translation and scale estimate; orientation assumed by canonical view convention."""
    def __init__(self,width):
        super().__init__()
        self.query=nn.Parameter(torch.randn(4,width)*.02)
        self.read=nn.MultiheadAttention(width,1,batch_first=True)
        self.head=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4))
        self.frame_token=nn.Linear(4,width)
        self.aligned_type=nn.Parameter(torch.zeros(width))
        with torch.no_grad():
            self.head[-1].weight.mul_(.01)
            self.head[-1].bias.zero_()

    def forward(self,base):
        q=self.query[None]
        from .material_component_bank_v1 import axis_full_bank_attention_v1
        y=self.head((q+axis_full_bank_attention_v1(self.read,q,base)).mean(1))[0].float()
        frame=ObservationAnatomicalFrameV1(y[:3],y[3])
        frame.scale()
        return frame,self.frame_token(y.to(self.frame_token.weight))[None,None]
