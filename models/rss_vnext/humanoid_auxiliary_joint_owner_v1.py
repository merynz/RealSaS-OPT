from __future__ import annotations

"""Humanoid auxiliary joint -> semantic category correspondence.

BUSTED auxiliary mechanics requirement: identify a requested semantic family *and* produce
its joint/chain structure. AXIS emits all joints; this head predicts which
category each AUXILIARY joint belongs to using the same AXIS latent and
MODEL-PREDICTED final-M* category context. It does not invent joints or
assign authoritative host/attachment constraints. Unknown truth is MASKED.

The frozen category order is the semantic field's checkpoint-bound ABI.
"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class HumanoidAuxiliaryJointOwnershipV1:
    category_logits: Tensor  # [B,J,K+1]; final index = UNKNOWN prediction
    authority: str = "NEURAL_AUXILIARY_JOINT_SEMANTIC_PROPOSAL_NOT_ATTACHMENT_TRUTH"


class HumanoidAuxiliaryJointOwnerHeadV1(nn.Module):
    def __init__(self, *, joint_width: int, category_width: int,
                 auxiliary_category_mask: tuple[bool,...]):
        super().__init__()
        category_count=len(auxiliary_category_mask)
        if (min(joint_width,category_width,category_count)<1 or category_count>64
            or not all(type(x) is bool for x in auxiliary_category_mask)
            or not any(auxiliary_category_mask)):
            raise ValueError("HUMANOID_AUX_OWNER_CONFIG_INVALID")
        self.joint_width=joint_width
        self.category_width=category_width
        self.category_count=category_count
        self.register_buffer("auxiliary_category_mask",torch.tensor(
            auxiliary_category_mask,dtype=torch.bool
        ),persistent=False)
        self.joint_query=nn.Sequential(
            nn.LayerNorm(joint_width),
            nn.Linear(joint_width,category_width),
        )
        self.category_key=nn.Sequential(
            nn.LayerNorm(category_width),
            nn.Linear(category_width,category_width),
        )
        self.category_bias=nn.Parameter(torch.zeros(category_count))
        self.unknown_head=nn.Sequential(
            nn.LayerNorm(joint_width),nn.Linear(joint_width,1),
        )

    def forward(
        self, *, joint_hidden: Tensor, predicted_category_context: Tensor,
    ) -> HumanoidAuxiliaryJointOwnershipV1:
        if (
            not isinstance(joint_hidden,Tensor)
            or not isinstance(predicted_category_context,Tensor)
            or joint_hidden.ndim!=3
            or predicted_category_context.ndim!=3
            or joint_hidden.shape[:1]!=predicted_category_context.shape[:1]
            or joint_hidden.shape[-1]!=self.joint_width
            or predicted_category_context.shape[1:]!=(
                self.category_count,self.category_width
            )
            or joint_hidden.shape[1]<1
            or joint_hidden.device!=predicted_category_context.device
            or not bool(torch.isfinite(joint_hidden).all())
            or not bool(torch.isfinite(predicted_category_context).all())
        ):
            raise ValueError("HUMANOID_AUX_OWNER_INPUT_DOMAIN_INVALID")
        q=self.joint_query(joint_hidden)
        k=self.category_key(predicted_category_context)
        score=torch.bmm(q,k.transpose(1,2))/(self.category_width**0.5)
        score=score+self.category_bias[None,None,:]
        # BODY is a different stage of rigging, not an auxiliary owner.
        score=score.masked_fill(
            ~self.auxiliary_category_mask[None,None,:],-1.e4,
        )
        unknown=self.unknown_head(joint_hidden)
        return HumanoidAuxiliaryJointOwnershipV1(
            category_logits=torch.cat((score,unknown),dim=-1)
        )

    def qualified_joint_label_loss(
        self, prediction: HumanoidAuxiliaryJointOwnershipV1,
        *,
        source_auxiliary_joint_category_ids: Tensor,
        source_auxiliary_joint_mask: Tensor,
    ) -> Tensor:
        logits=prediction.category_logits
        labels=source_auxiliary_joint_category_ids
        mask=source_auxiliary_joint_mask
        if (
            not isinstance(labels,Tensor) or not isinstance(mask,Tensor)
            or labels.shape!=logits.shape[:2]
            or mask.shape!=labels.shape
            or labels.dtype!=torch.long or mask.dtype!=torch.bool
            or labels.device!=logits.device or mask.device!=logits.device
            or not bool(mask.any())
        ):
            raise ValueError("HUMANOID_AUX_OWNER_SOURCE_MASK_INVALID")
        known=labels[mask]
        if (bool(((known<0)|(known>=self.category_count)).any())
            or not bool(self.auxiliary_category_mask[known].all())):
            raise ValueError("HUMANOID_AUX_OWNER_SOURCE_CATEGORY_UNKNOWN")
        return F.cross_entropy(logits[mask],known)


__all__=[
    "HumanoidAuxiliaryJointOwnershipV1",
    "HumanoidAuxiliaryJointOwnerHeadV1",
]
