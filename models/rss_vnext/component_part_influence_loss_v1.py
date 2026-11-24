from __future__ import annotations

"""Native-skin component x declared-PART deform influence, not ownership.

The caller has already admitted native M* skin and the independent mechanical
PART/CHAIN receipt. The final M* component IDs and triangle areas define
where to aggregate; they do not label the source anatomy or host socket.
Only source-qualified vertices contribute. The residual bucket is actual
non-uniquely-declared-PART skin mass, not an UNKNOWN semantic label.
"""
from dataclasses import dataclass

import torch
from torch import Tensor
import torch.nn.functional as F

from .axis_mechanical_part_graph_v1 import (
    AXISMechanicalPartGraphV1, declared_joint_part_ids_v1,
)


@dataclass(frozen=True)
class ComponentPartInfluenceLossV1:
    loss: Tensor
    component_ids: Tensor
    source_mass: Tensor
    predicted_mass: Tensor
    qualified_area_fraction: Tensor
    authority: str = "SOURCE_NATIVE_SKIN_INFLUENCE_NOT_COMPONENT_OWNERSHIP"


def component_part_influence_loss_v1(
    *,predicted_skin:Tensor,source_skin:Tensor,vertex_xyz:Tensor,
    faces:Tensor,component_ids:Tensor,qualified_vertex_mask:Tensor,
    part_graph:AXISMechanicalPartGraphV1,
)->ComponentPartInfluenceLossV1:
    if (
        predicted_skin.ndim!=3 or predicted_skin.shape[0]!=1
        or source_skin.shape!=predicted_skin.shape
        or vertex_xyz.shape!=(predicted_skin.shape[1],3)
        or faces.ndim!=2 or faces.shape[1]!=3 or not faces.numel()
        or faces.dtype!=torch.long
        or component_ids.shape!=(predicted_skin.shape[1],)
        or component_ids.dtype!=torch.long
        or qualified_vertex_mask.shape!=predicted_skin.shape[:2]
        or qualified_vertex_mask.dtype!=torch.bool
        or not isinstance(part_graph,AXISMechanicalPartGraphV1)
        or part_graph.joint_group_ids.shape!=(predicted_skin.shape[2],)
        or any(x.device!=predicted_skin.device for x in (
            source_skin,vertex_xyz,faces,component_ids,qualified_vertex_mask,
            part_graph.joint_group_ids,
        ))
        or not all(bool(torch.isfinite(x).all()) for x in (
            predicted_skin,source_skin,vertex_xyz,
        ))
        or bool((faces<0).any()) or bool((faces>=len(vertex_xyz)).any())
        or bool((component_ids<0).any())
        or bool((predicted_skin< -1.e-7).any())
        or bool((source_skin< -1.e-7).any())
    ):
        raise ValueError("RSS_VNEXT_COMPONENT_PART_INFLUENCE_DOMAIN")
    if not bool((component_ids[faces]==component_ids[faces[:,0]][:,None]).all()):
        raise ValueError("RSS_VNEXT_COMPONENT_PART_CROSS_COMPONENT_FACE")
    if not bool(qualified_vertex_mask.any()):
        raise ValueError("RSS_VNEXT_COMPONENT_PART_NO_SOURCE_SUPPORT")
    for w in (source_skin,predicted_skin):
        if not bool(torch.allclose(
            w.sum(-1)[qualified_vertex_mask],
            torch.ones_like(w[...,0])[qualified_vertex_mask],rtol=0.,atol=1.e-4,
        )):
            raise ValueError("RSS_VNEXT_COMPONENT_PART_SKIN_SIMPLEX")
    part=declared_joint_part_ids_v1(part_graph)
    if part_graph.declared_part_count<1 or not bool((part>=0).any()):
        raise ValueError("RSS_VNEXT_COMPONENT_PART_NO_DECLARED_PART")
    # No gradient incentive to distort M* triangle areas or source truth.
    with torch.no_grad():
        tri=vertex_xyz.detach().float()[faces]
        area=.5*torch.linalg.vector_norm(
            torch.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0],dim=-1),dim=-1,
        )
        if not bool(torch.isfinite(area).all()) or bool((area<=0).any()):
            raise ValueError("RSS_VNEXT_COMPONENT_PART_DEGENERATE_FACE")
        va=area.new_zeros(len(vertex_xyz)).index_add_(
            0,faces.reshape(-1),area.repeat_interleave(3)/3.,
        )
    # Add residual column for shared roots/unclaimed/unknown-chain joints.
    group=torch.where(part>=0,part,part_graph.declared_part_count)
    width=part_graph.declared_part_count+1
    components=[]
    src=[]
    pred=[]
    fraction=[]
    for cid in torch.unique(component_ids,sorted=True):
        own=component_ids==cid
        full_area=va[own].sum()
        index=torch.where(own & qualified_vertex_mask[0] & (va>0))[0]
        if not index.numel():
            continue
        mass=va[index]
        mass=mass/mass.sum()
        def aggregate(w):
            # Aggregate in FP32 (or FP64 for double tests), without building
            # a second V x PART probability matrix.
            local=w[0].index_select(0,index)
            dtype=torch.float64 if local.dtype==torch.float64 else torch.float32
            per_joint=(local.to(dtype)*mass.to(dtype)[:,None]).sum(dim=0)
            return per_joint.new_zeros(width).scatter_add(0,group,per_joint)
        src.append(aggregate(source_skin.detach()))
        pred.append(aggregate(predicted_skin))
        components.append(cid)
        fraction.append(va[index].sum()/full_area)
    if not pred:
        raise ValueError("RSS_VNEXT_COMPONENT_PART_NO_AREA_SUPPORT")
    target=torch.stack(src)
    student=torch.stack(pred)
    # Equal weight per observed component, not per vertex or joint count.
    # Total variation-like L1 across group mass (including residual).
    loss=F.l1_loss(student,target,reduction="none").sum(dim=-1).mean()
    return ComponentPartInfluenceLossV1(
        loss,torch.stack(components),target,student,torch.stack(fraction),
    )
