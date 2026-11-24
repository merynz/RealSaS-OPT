from __future__ import annotations

"""Source-qualified auxiliary category -> causal PART/CHAIN supervision.

The AXIS chain graph and its source-approved joint class labels are different
truth families. Category logits without a matching causal mechanical PART
are insufficient for an editable humanoid auxiliary. This loss couples them
on the exact M* AXIS joint order. It does not infer an attachment socket,
physical material, cloth pin, or independent source classification.
"""

from dataclasses import dataclass
import torch
from torch import Tensor
import torch.nn.functional as F

from .axis_mechanical_part_graph_v1 import AXISMechanicalPartGraphV1


@dataclass(frozen=True)
class HumanoidPartCategoryLossV1:
    loss: Tensor
    qualified_part_count: int
    qualified_joint_count: int
    authority: str = "SOURCE_NATIVE_PART_AND_AUX_JOINT_CATEGORY_LOSS_ONLY"


def qualified_humanoid_part_category_loss_v1(
    *, category_logits: Tensor, source_joint_category_ids: Tensor,
    source_joint_category_mask: Tensor, part_graph: AXISMechanicalPartGraphV1,
    body_joint_count: int | None, category_count: int,
    body_role_joint_mask: Tensor | None = None,
) -> HumanoidPartCategoryLossV1:
    if (
        not isinstance(category_logits,Tensor)
        or category_logits.ndim!=3 or category_logits.shape[0]!=1
        or category_logits.shape[2]!=category_count+1
        or source_joint_category_ids.shape!=category_logits.shape[:2]
        or source_joint_category_mask.shape!=source_joint_category_ids.shape
        or source_joint_category_ids.dtype!=torch.long
        or source_joint_category_mask.dtype!=torch.bool
        or category_logits.device!=source_joint_category_ids.device
        or category_logits.device!=source_joint_category_mask.device
        or not isinstance(part_graph,AXISMechanicalPartGraphV1)
        or part_graph.joint_group_ids.shape!=(category_logits.shape[1],)
        or part_graph.joint_group_ids.device!=category_logits.device
        or (
            (body_role_joint_mask is None and (
                type(body_joint_count) is not int
                or not 1<=body_joint_count<category_logits.shape[1]
            ))
            or (body_role_joint_mask is not None and (
                body_joint_count is not None
                or not isinstance(body_role_joint_mask,Tensor)
                or body_role_joint_mask.shape!=category_logits.shape[:2]
                or body_role_joint_mask.dtype!=torch.bool
                or body_role_joint_mask.device!=category_logits.device
            ))
        )
        or type(category_count) is not int or category_count<2
    ):
        raise ValueError("BUSTED_HUMANOID_PART_CATEGORY_INPUT_DRIFT")
    if not bool(torch.isfinite(category_logits).all()):
        raise ValueError("BUSTED_HUMANOID_PART_CATEGORY_LOGITS_NONFINITE")
    groups=part_graph.joint_group_ids
    positions=torch.arange(groups.shape[0],device=groups.device)
    # V2 uses explicit BODY role addresses, not the reference template
    # size as a prefix of the deform rig. A non-role joint can be a body
    # helper; only the independent positive AUX mask asserts its category.
    # Legacy locked-prefix callers retain their existing address contract.
    if body_role_joint_mask is None:
        qualified=source_joint_category_mask[0] & (positions>=body_joint_count)
    else:
        if bool((source_joint_category_mask & body_role_joint_mask).any()):
            raise ValueError("BUSTED_HUMANOID_PART_BODY_AUX_SOURCE_CONFLICT")
        qualified=source_joint_category_mask[0]
    if not bool(qualified.any()):
        raise ValueError("BUSTED_HUMANOID_PART_CATEGORY_SOURCE_EMPTY")
    if bool((groups[qualified]<0).any()):
        raise ValueError("BUSTED_HUMANOID_PART_CATEGORY_UNOWNED_AUX_JOINT")
    # joint_group_ids also contains separate UNKNOWN_CHAIN groups for
    # MIRA. These are not declared PART identities for semantic supervision.
    # Resolve actual causal part membership, including ambiguous shared roots.
    if len(part_graph.part_by_chain)!=len(part_graph.chain_paths):
        raise ValueError("BUSTED_HUMANOID_PART_CHAIN_ADDRESS_DRIFT")
    membership=[set() for _ in range(category_logits.shape[1])]
    for ordinal,(part,path) in enumerate(zip(
        part_graph.part_by_chain,part_graph.chain_paths,
    )):
        if (type(part) is not int or part < -1
            or part>=part_graph.declared_part_count
            or not path
            or any(type(j) is not int or not 0<=j<len(membership) for j in path)):
            raise ValueError("BUSTED_HUMANOID_PART_CHAIN_ADDRESS_DRIFT")
        tag=("PART",part) if part>=0 else ("UNKNOWN_CHAIN",ordinal)
        for j in path:
            membership[j].add(tag)
    actual_part=torch.tensor([
        next(iter(m))[1] if len(m)==1 and next(iter(m))[0]=="PART" else -1
        for m in membership
    ],device=groups.device,dtype=torch.long)
    if bool((actual_part[qualified]<0).any()):
        raise ValueError("BUSTED_HUMANOID_PART_UNDECLARED_AUX_JOINT")
    terms=[]
    counted=0
    for group in torch.unique(actual_part[qualified]).tolist():
        local=qualified & (actual_part==group)
        targets=source_joint_category_ids[0,local]
        if bool(((targets<0)|(targets>=category_count)).any()):
            raise ValueError("BUSTED_HUMANOID_PART_CATEGORY_SOURCE_INDEX")
        if int(torch.unique(targets).numel())!=1:
            raise ValueError("BUSTED_HUMANOID_PART_MULTI_CATEGORY_SOURCE_CONFLICT")
        # All members of a mechanical PART should explain the SAME
        # independently reviewed class; not just classify each joint alone.
        # Keep the graph address fixed; gradients reach the joint owner head,
        # shared mesh category context and preceding causal AXIS state.
        group_logits=category_logits[0,local].mean(dim=0,keepdim=True)
        terms.append(F.cross_entropy(group_logits,targets[:1]))
        counted+=int(local.sum().item())
    if not terms:
        raise ValueError("BUSTED_HUMANOID_PART_CATEGORY_NO_NATIVE_PART")
    return HumanoidPartCategoryLossV1(
        loss=torch.stack(terms).mean(),
        qualified_part_count=len(terms),
        qualified_joint_count=counted,
    )


__all__=[
    "HumanoidPartCategoryLossV1",
    "qualified_humanoid_part_category_loss_v1",
]
