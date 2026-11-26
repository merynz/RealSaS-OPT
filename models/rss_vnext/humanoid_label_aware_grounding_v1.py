from __future__ import annotations

"""BUSTED humanoid label-aware mesh/body grounding for AUXILIARY AXIS.

Cleanroom TailorRig-inspired reciprocal mesh-body attention followed by
category-specific queries into both *predicted* geometry and *predicted*
template-aligned body features. No second scene carrier, joint program,
source label leak, inferred socket or physics material is introduced.

The global field remains the exact TESSA final M* H. Role/appearance classes
do not share this anatomical category classifier.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from .surface_conditioning_measure_v1 import measure_attention_bias_v1
from .hierarchical_skeleton_encoder_v1 import HierarchicalSkeletonEncoderV1


@dataclass(frozen=True)
class HumanoidGroundedAuxiliaryCategoriesV1:
    category_tokens: Tensor  # [B,K,H]; model only, anatomy-specific
    body_tokens: Tensor      # [B,J,H]; same immutable BODY template ordinal
    authority: str = "PREDICTED_CATEGORY_MESH_BODY_GROUNDING_NOT_SOURCE_TRUTH"


class HumanoidLabelAwareAuxiliaryGrounderV1(nn.Module):
    def __init__(self, *, hidden_width: int, heads: int = 4, hierarchical: bool = False) -> None:
        super().__init__()
        if hidden_width<1 or heads<1 or hidden_width%heads:
            raise ValueError("HUMANOID_AUX_GROUND_DIM_INVALID")
        self.hidden_width=hidden_width
        self.skeleton_context = HierarchicalSkeletonEncoderV1(hidden_width,include_groups=False) if hierarchical else None
        self.mesh_norm=nn.LayerNorm(hidden_width)
        self.body_norm=nn.LayerNorm(hidden_width)
        self.label_norm=nn.LayerNorm(hidden_width)
        self.body_asks_mesh=nn.MultiheadAttention(
            hidden_width,heads,batch_first=True,dropout=0.,
        )
        self.mesh_asks_body=nn.MultiheadAttention(
            hidden_width,heads,batch_first=True,dropout=0.,
        )
        self.label_asks_mesh=nn.MultiheadAttention(
            hidden_width,heads,batch_first=True,dropout=0.,
        )
        self.label_asks_body=nn.MultiheadAttention(
            hidden_width,heads,batch_first=True,dropout=0.,
        )
        self.fusion=nn.Sequential(
            nn.LayerNorm(3*hidden_width),
            nn.Linear(3*hidden_width,hidden_width),nn.GELU(),
            nn.Linear(hidden_width,hidden_width),
        )
        # Start with the already source-conditionable category representation
        # and learn reciprocal correction, rather than replacing it randomly.
        nn.init.zeros_(self.fusion[-1].weight)
        nn.init.zeros_(self.fusion[-1].bias)

    def forward(
        self, *, mesh_h: Tensor, aligned_body_h: Tensor,
        predicted_category_h: Tensor,
        category_mass: Tensor,
        category_control_mask: Tensor,
        vertex_mass: Tensor | None = None,
        body_parents: tuple[int, ...] | None = None,
    ) -> HumanoidGroundedAuxiliaryCategoriesV1:
        if (
            not all(isinstance(x,Tensor) and x.ndim==3 for x in (
                mesh_h,aligned_body_h,predicted_category_h,
            ))
            or mesh_h.shape[0]!=aligned_body_h.shape[0]
            or mesh_h.shape[0]!=predicted_category_h.shape[0]
            or mesh_h.shape[2]!=self.hidden_width
            or aligned_body_h.shape[2]!=self.hidden_width
            or predicted_category_h.shape[2]!=self.hidden_width
            or min(mesh_h.shape[1],aligned_body_h.shape[1],
                   predicted_category_h.shape[1])<1
            or category_mass.shape!=predicted_category_h.shape[:2]
            or category_control_mask.shape!=(predicted_category_h.shape[1],)
            or category_control_mask.dtype!=torch.bool
            or any(t.device!=mesh_h.device for t in (
                aligned_body_h,predicted_category_h,category_mass,
                category_control_mask,
            ))
            or not all(bool(torch.isfinite(t).all()) for t in (
                mesh_h,aligned_body_h,predicted_category_h,category_mass,
            ))
            or bool((category_mass<0).any())
            or bool((category_mass>1.00001).any())
        ):
            raise ValueError("HUMANOID_AUX_GROUND_PREDICTION_DOMAIN_INVALID")
        v=self.mesh_norm(mesh_h)
        b=self.body_norm(aligned_body_h)
        b_context,_=self.body_asks_mesh(b,v,v,need_weights=False,
            attn_mask=measure_attention_bias_v1(vertex_mass,b,v,self.body_asks_mesh.num_heads))
        # Unlike source GT, this comes from the same model's M* representation.
        v_context,_=self.mesh_asks_body(v,b,b,need_weights=False)
        aligned_mesh=v+v_context
        aligned_body=b+b_context
        if self.skeleton_context is not None:
            if body_parents is None:
                raise ValueError("RSS_VNEXT_AUX_BODY_GRAPH_REQUIRED")
            aligned_body=self.skeleton_context(aligned_body,body_parents)
        query=self.label_norm(predicted_category_h)
        mesh_c,_=self.label_asks_mesh(
            query,aligned_mesh,aligned_mesh,need_weights=False,
            attn_mask=measure_attention_bias_v1(vertex_mass,query,aligned_mesh,self.label_asks_mesh.num_heads),
        )
        body_c,_=self.label_asks_body(
            query,aligned_body,aligned_body,need_weights=False,
        )
        updated=predicted_category_h+self.fusion(
            torch.cat((predicted_category_h,mesh_c,body_c),dim=-1)
        )
        # The classifier's category_context was ALREADY weighted by the
        # predicted class mass. Multiplying that mass a second time would
        # suppress rare but valid auxiliary surfaces (small wings/collars).
        # Preserve the model's own posterior, apply only the artist's
        # explicit requested-category selection here.
        updated=updated*(
            category_control_mask.to(updated.dtype)[None,:,None]
        )
        return HumanoidGroundedAuxiliaryCategoriesV1(
            category_tokens=updated,
            body_tokens=aligned_body,
        )


__all__=[
    "HumanoidGroundedAuxiliaryCategoriesV1",
    "HumanoidLabelAwareAuxiliaryGrounderV1",
]
