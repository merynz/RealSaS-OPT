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
from collections.abc import Mapping

import torch
from torch import Tensor, nn
import torch.nn.functional as F


JOINT_FUNCTION_SCHEMA_V1="BUSTED.NativeJointFunctions.IndependentPredicates.v1"
JOINT_FUNCTIONS_V1=("twist","correction","muscle")
# Positive predicates require independent authored function evidence. A
# geometrical rotation response, a node name, or a zero weight is not such
# evidence. A reviewed negative requires explicit completeness for that
# predicate, not missing source information.
FUNCTION_POSITIVE_EVIDENCE_V1={
    "twist":"AUTHORED_AXIAL_ROTATION_DISTRIBUTION",
    "correction":"AUTHORED_POSE_DEPENDENT_CORRECTION",
    "muscle":"AUTHORED_POSE_DEPENDENT_MUSCLE_DEFORMATION",
}

def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


@dataclass(frozen=True)
class NativeJointFunctionTargetsV1:
    present: Tensor # [1,J,3] bool; unknown stored False, masked
    known: Tensor   # [1,J,3] bool; each predicate reviewed independently
    reviewed_function_evidence_sha256: str

    def receipt_fields(self,teacher,sequence,*,manifest):
        from models.axis.rig_program_model_v6 import RigTokenKindV6
        from .training_engine import axis_teacher_sequence_sha256_v6
        from .native_face_layer_truth_v1 import tensor_sha256_v1
        n=int((sequence.attention_mask[0].bool() &
               (sequence.kind_ids[0]==int(RigTokenKindV6.JOINT))).sum())
        p,k=self.present,self.known
        seqhash=axis_teacher_sequence_sha256_v6(sequence)
        if (sequence.kind_ids.shape[0]!=1 or n!=teacher.native_skin.shape[1]
            or seqhash!=teacher.axis_teacher_sequence_sha256
            or not _sha(manifest) or not _sha(self.reviewed_function_evidence_sha256)
            or p.shape!=(1,n,len(JOINT_FUNCTIONS_V1)) or k.shape!=p.shape
            or p.dtype!=torch.bool or k.dtype!=torch.bool
            or p.device!=teacher.native_skin.device or k.device!=p.device
            or p.device!=sequence.kind_ids.device
            or not bool(k.any()) or bool((p&~k).any())):
            raise ValueError("NATIVE_JOINT_FUNCTION_TARGET_DOMAIN")
        return dict(schema=JOINT_FUNCTION_SCHEMA_V1,
            dataset_manifest_sha256=manifest,source_qualification_key=teacher.source_qualification_key,
            source_asset_sha256=teacher.source_face_witness.source_asset_sha256,
            source_teacher_sha256=teacher.receipt_sha256(),
            native_skin_joint_order_sha256=teacher.native_skin_joint_order_sha256,
            axis_teacher_sequence_sha256=seqhash,
            functions=list(JOINT_FUNCTIONS_V1),present_sha256=tensor_sha256_v1(p),
            known_sha256=tensor_sha256_v1(k),
            reviewed_function_evidence_sha256=self.reviewed_function_evidence_sha256,
            authored_function_evidence_independently_reviewed=True,
            unknown_is_not_negative=True,source_teacher_is_loss_only=True,
            rights_source_qualified=True)

    def admit(self,teacher,sequence,*,manifest,registry):
        fields=self.receipt_fields(teacher,sequence,manifest=manifest)
        row=registry.get(teacher.source_qualification_key+":native_joint_functions")
        if (not isinstance(row,Mapping) or any(
            (row.get(k) is not v if type(v) is bool else row.get(k)!=v)
            for k,v in fields.items())):
            raise ValueError("NATIVE_JOINT_FUNCTION_SOURCE_RECEIPT_HOLD")
        return self


def masked_joint_function_loss_v1(logits,present,known):
    if (not isinstance(logits,Tensor) or logits.ndim!=3
        or logits.shape[-1]!=len(JOINT_FUNCTIONS_V1)
        or present.shape!=logits.shape or known.shape!=logits.shape
        or present.dtype!=torch.bool or known.dtype!=torch.bool
        or present.device!=logits.device or known.device!=logits.device
        or not bool(known.any()) or bool((present&~known).any())
        or not bool(torch.isfinite(logits).all())):
        raise ValueError("NATIVE_JOINT_FUNCTION_LOSS_DOMAIN")
    # Equal observed predicate weight; independent sigmoid, never softmax.
    # Unknown cells have exactly zero gradient, including BODY-path joints.
    terms=[]
    for i in range(len(JOINT_FUNCTIONS_V1)):
        m=known[...,i]
        if bool(m.any()):
            terms.append(F.binary_cross_entropy_with_logits(
                logits[...,i][m].float(),present[...,i][m].float()))
    return torch.stack(terms).mean()


@dataclass(frozen=True)
class HumanoidAuxiliaryJointOwnershipV1:
    category_logits: Tensor  # [B,J,K+1]; final index = UNKNOWN prediction
    authority: str = "NEURAL_AUXILIARY_JOINT_SEMANTIC_PROPOSAL_NOT_ATTACHMENT_TRUTH"
    function_logits: Tensor | None = None # independent, non-authoritative predicates
    morphology_logits: Tensor | None = None # all BODY/AUX categories; not AUX ownership


class HumanoidAuxiliaryJointOwnerHeadV1(nn.Module):
    def __init__(self, *, joint_width: int, category_width: int,
                 auxiliary_category_mask: tuple[bool,...], function_enabled: bool=False):
        super().__init__()
        category_count=len(auxiliary_category_mask)
        if (min(joint_width,category_width,category_count)<1 or category_count>64
            or not all(type(x) is bool for x in auxiliary_category_mask)
            or not any(auxiliary_category_mask)):
            raise ValueError("HUMANOID_AUX_OWNER_CONFIG_INVALID")
        if type(function_enabled) is not bool:
            raise ValueError("HUMANOID_AUX_FUNCTION_CONFIG_INVALID")
        self.function_head=(nn.Sequential(nn.LayerNorm(joint_width),
            nn.Linear(joint_width,len(JOINT_FUNCTIONS_V1))) if function_enabled else None)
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
        unknown=self.unknown_head(joint_hidden)
        # The same category query can classify a digit or toe outside A19
        # as anatomical BODY. Keep the AUX-only ownership interface masked.
        morphology=torch.cat((score,unknown),dim=-1) if self.function_head is not None else None
        score=score.masked_fill(
            ~self.auxiliary_category_mask[None,None,:],-1.e4,
        )
        return HumanoidAuxiliaryJointOwnershipV1(
            category_logits=torch.cat((score,unknown),dim=-1),
            function_logits=None if self.function_head is None else self.function_head(joint_hidden),
            morphology_logits=morphology,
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
    "NativeJointFunctionTargetsV1","masked_joint_function_loss_v1",
    "JOINT_FUNCTION_SCHEMA_V1","JOINT_FUNCTIONS_V1","FUNCTION_POSITIVE_EVIDENCE_V1",
]
