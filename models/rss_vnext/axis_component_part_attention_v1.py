from __future__ import annotations

"""Causal AXIS CHAIN attention over actual M* component/category memory.

Native skin influence is a loss target, never an input or a hard ownership
label. Reuse AXIS's actual scene projection and cross attention; no second
decoder or new weights. The conditional distribution is over source-supported
component keys only. Unqualified components are not negative examples.
"""
import torch
from torch import Tensor

from models.axis.rig_program_model_v6 import AXISSequenceV6,RigTokenKindV6


def qualified_axis_component_part_attention_loss_v1(
    *,axis,memory:Tensor,causal_hidden:Tensor,sequence:AXISSequenceV6,
    component_key_ids:Tensor,source_component_ids:Tensor,
    source_component_part_mass:Tensor,
)->Tensor:
    if (
        memory.ndim!=3 or memory.shape[0]!=1
        or causal_hidden.shape[:2]!=sequence.kind_ids.shape
        or causal_hidden.ndim!=3 or causal_hidden.shape[0]!=1
        or component_key_ids.ndim!=1 or not component_key_ids.numel()
        or component_key_ids.numel()>=memory.shape[1]
        or source_component_ids.ndim!=1 or not source_component_ids.numel()
        or source_component_part_mass.ndim!=2
        or source_component_part_mass.shape[0]!=source_component_ids.numel()
        or source_component_part_mass.shape[1]<2
        or component_key_ids.dtype!=torch.long or source_component_ids.dtype!=torch.long
        or any(t.device!=memory.device for t in (
            causal_hidden,sequence.kind_ids,component_key_ids,
            source_component_ids,source_component_part_mass,
        ))
        or torch.unique(source_component_ids).numel()!=source_component_ids.numel()
        or not bool(torch.isin(source_component_ids,component_key_ids).all())
        or not bool(torch.isfinite(source_component_part_mass).all())
        or bool((source_component_part_mass<0).any())
    ):
        raise ValueError("RSS_VNEXT_AXIS_COMPONENT_ATTENTION_DOMAIN")
    chain_pos=torch.where(
        sequence.attention_mask[0].bool()
        & (sequence.kind_ids[0]==int(RigTokenKindV6.CHAIN))
    )[0]
    if not chain_pos.numel() or bool((chain_pos==0).any()):
        raise ValueError("RSS_VNEXT_AXIS_COMPONENT_ATTENTION_NO_CAUSAL_CHAIN")
    part_ids=sequence.pointer_c[0,chain_pos]
    count=source_component_part_mass.shape[1]-1
    if bool(((part_ids< -1)|(part_ids>=count)).any()):
        raise ValueError("RSS_VNEXT_AXIS_COMPONENT_ATTENTION_PART_ADDRESS")
    # The source mask selects a loss-only conditional view of the exact
    # component keys. Neither memory nor generation uses the source mask.
    known=torch.isin(component_key_ids,source_component_ids)
    key_ids=component_key_ids[known]
    tail=memory[:,-component_key_ids.numel():][:,known]
    # Query at k-1: the CHAIN at k (its endpoint and PART pointer) has
    # not yet been consumed. Use the same projected key/query attention
    # as the real token logits, conditioned on this supported key subset.
    queries=causal_hidden[:,chain_pos-1]
    keys=axis.scene_projection(tail.to(dtype=queries.dtype))
    # Disable attention dropout for this probability measure without
    # changing the module's training state or generation forward.
    # The shipping AXIS config has dropout=0. Reject any other policy.
    if axis.scene_cross_attention.dropout!=0.:
        raise ValueError("RSS_VNEXT_AXIS_COMPONENT_ATTENTION_DROPOUT")
    _,attention=axis.scene_cross_attention(
        queries,keys,keys,need_weights=True,average_attn_weights=True,
    )
    attention=attention[0].float()
    compact=(key_ids[:,None]==source_component_ids[None,:]).to(attention.dtype)
    by_component=attention@compact
    targets=source_component_part_mass.detach().float()[:,:count]
    terms=[]
    for part in range(count):
        member=part_ids==part
        target=targets[:,part]
        if not bool(member.any()):
            raise ValueError("RSS_VNEXT_AXIS_COMPONENT_ATTENTION_MISSING_PART")
        if not bool((target.sum()>1.e-8)):
            continue
        target=target/target.sum()
        student=by_component[member].mean(0)
        terms.append(-(target*student.clamp_min(1.e-8).log()).sum())
    if not terms:
        # No source-supported PART influence; no invented negatives.
        return by_component.sum()*0.
    return torch.stack(terms).mean()
