from __future__ import annotations

"""Source-free component-conditioned quadrature for the native mechanics arm.

This is neither a mesh nor a new carrier. Every point, component hypothesis,
feature and attention weight is derived from the model's image-conditioned
state. Slot IDs are exchangeable prediction addresses, never source IDs.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from .surface_conditioning_measure_v1 import measure_attention_bias_v1

POLICY = "COMPONENT_SOFT_QUADRATURE_PREMESH_V1"


@dataclass(frozen=True)
class PreMeshControlContextV1:
    memory: Tensor
    points: Tensor
    features: Tensor
    mass: Tensor
    slot_ids: Tensor
    body_alignment: object | None
    category_context: Tensor | None


def build_pre_mesh_control_context_v1(
    model, state, *, requested_auxiliary_labels: tuple[str, ...] | None = None,
) -> PreMeshControlContextV1:
    """Use soft, bounded field support, never an extraction-success threshold.

    The existing alignment, auxiliary, and AXIS attention weights are reused.
    Quadrature mass is not a physical surface area or certified occupancy.
    The fixed positive background prevents an unlearned distance field from
    starving the mechanical readout. No native teacher may enter this API.
    """
    planes = state.scene_triplanes
    slots = state.region_slot_features
    if (planes.shape[0] != 1 or slots.ndim != 3 or slots.shape[0] != 1
        or not 1 <= slots.shape[1] <= 256):
        raise ValueError("RSS_VNEXT_PREMESH_SUPPORT_DOMAIN")
    count = slots.shape[1]
    # Bound Q*R without dropping a predicted slot; deterministic cubic grid.
    side = min(8, int((16384 / count) ** (1 / 3)))
    side = max(2, side)
    while side**3 * count > 16384:
        side -= 1
    xyz = model._make_query_grid(side).to(planes)
    h = model.iris.query(planes, xyz)["H"]
    slots = slots.to(h)
    distance = model.component_udf.query_all(h, slots).float()
    kind = model.component_udf.topology_kind_logits(slots).float().softmax(-1)
    if (not bool(torch.isfinite(distance).all()) or not bool(torch.isfinite(kind).all())
        or bool((distance < 0).any())):
        raise ValueError("RSS_VNEXT_PREMESH_FIELD_NONFINITE")
    q = xyz.shape[1]
    # Slot-specific normalized sampling; no argmax, no hard distance gate.
    proximity = torch.exp(-distance / .20)
    existence = .05 + .95 * (kind[..., 0] + kind[..., 1])
    local = .05 / q + .95 * (-distance / .20).softmax(dim=1)
    mass = (local * existence[:, None, :]).transpose(1, 2).reshape(1, -1)
    mass = mass / mass.sum(-1, keepdim=True)
    # Keep the predicted slot feature distinct even at coincident positions.
    # Distance also remains a live differentiable feature (attention mass
    # itself is detached by the existing quadrature attention helper).
    features = (h[:, None, :, :] + slots[:, :, None, :] *
                (1.0 + proximity.transpose(1, 2)[..., None]).to(h.dtype)
                ).reshape(1, count*q, h.shape[-1])
    points = xyz.to(h).repeat(1, count, 1)
    slot_ids = torch.arange(count, device=h.device).repeat_interleave(q)
    structural = model._structural_memory(state, None)
    base = torch.cat((state.local_features, state.region_relation_tokens), dim=1)
    # Existing geometry position projection keeps spatial addresses explicit.
    context = torch.cat((base, features + model.fc_surface_position(points)), dim=1)
    attention_mass = torch.cat((
        mass.new_ones((1, base.shape[1])),
        mass * state.local_features.shape[1],
    ), dim=1)
    alignment = None
    category = None
    component_tokens = None
    if model.humanoid_body_aligner is not None:
        alignment = model.humanoid_body_aligner(
            vertex_xyz=points, vertex_features=features, vertex_mass=mass,
        )
        body = alignment.body_joint_tokens + model.body_aligned_xyz_to_control(
            alignment.aligned_joint_xyz)
        context = torch.cat((context, body), dim=1)
    if model.humanoid_semantic_auxiliary is not None:
        semantic = model.humanoid_semantic_auxiliary(
            features, requested_auxiliary_labels=requested_auxiliary_labels,
            vertex_mass=mass,
        )
        category = semantic.category_context
        if model.humanoid_label_aware_grounding is not None:
            if alignment is None or semantic.category_control_mask is None:
                raise RuntimeError("RSS_VNEXT_PREMESH_AUX_ALIGNMENT_REQUIRED")
            grounded = model.humanoid_label_aware_grounding(
                mesh_h=features, aligned_body_h=alignment.body_joint_tokens,
                predicted_category_h=category, category_mass=semantic.category_mass,
                category_control_mask=semantic.category_control_mask,
                vertex_mass=mass, body_parents=alignment.parents,
            )
            category = grounded.category_tokens
        context = torch.cat((context, category), dim=1)
        if model.cfg.axis_body_role_policy == "ROLE_ADDRESSED_DYNAMIC_GRAPH_V2":
            component_tokens, component_ids, _ = (
                model.humanoid_semantic_auxiliary.component_auxiliary_context_v1(
                    semantic, features, slot_ids, vertex_mass=mass))
            component_tokens = component_tokens * existence[0, component_ids][None, :, None].to(h)
            context = torch.cat((context, component_tokens), dim=1)
    tail = context.shape[1] - attention_mass.shape[1]
    attention_mass = torch.cat((attention_mass, mass.new_ones((1, tail))), dim=1)
    fused, _ = model.control_cross(
        structural, context, context, need_weights=False,
        attn_mask=measure_attention_bias_v1(
            attention_mass, structural, context, model.control_cross.num_heads),
    )
    memory = model.control_norm(structural + fused)
    if component_tokens is not None:
        memory = torch.cat((memory, component_tokens), dim=1)
    if not bool(torch.isfinite(memory).all()):
        raise RuntimeError("RSS_VNEXT_PREMESH_MEMORY_NONFINITE")
    return PreMeshControlContextV1(memory, points, features, mass, slot_ids,
                                  alignment, category)
