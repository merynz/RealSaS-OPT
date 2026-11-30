from __future__ import annotations

"""Source-native 3D confidence supervision for the EXISTING causal AXIS joints.

AniGen-inspired Voronoi confidence: ambiguous nearest-joint assignments near
equidistant boundaries are not treated as hard targets. This module does not
create a second skeleton decoder, infer an authoring rig or align unrelated
coordinate systems. It supervises AXIS's existing coordinate logits in a
source-verified common 3D normalization frame and source-native joint order.

The per-joint normalized query mass prevents a large torso surface from
erasing the contribution of small, densely jointed auxiliary branches.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F


@dataclass(frozen=True)
class SourceSpatialJointConfidenceResultV1:
    loss: Tensor
    eligible_sample_count: int
    ambiguous_sample_count: int
    covered_joint_count: int
    authority: str = "SOURCE_NATIVE_AXIS_SPATIAL_FIELD_LOSS_ONLY"


def source_spatial_joint_confidence_loss_v1(
    *,
    predicted_joint_coordinate_logits: Tensor,  # [J,3,B]
    source_joint_coordinate_bins: Tensor,        # [J,3] exact AXIS teacher
    source_parent_joint_indices: Tensor,         # [J] native causal order
    source_surface_xyz: Tensor,                  # [M,3] SAME normalized frame
    source_surface_valid_mask: Tensor,           # [M] source-qualified
    coord_min: float, coord_max: float,
    source_frame_independently_qualified: bool,
    max_query_points: int = 4096,
    confidence_threshold: float = .05,
    coordinate_config=None,
) -> SourceSpatialJointConfidenceResultV1:
    """Differentiable expected-coordinate joint & parent offset supervision.

    q_j is decoded from source AXIS bins, not nearest student joints.
    For a qualified source query x, label is nearest source joint:
       confidence(x) = clip(1 - d1(x)/(d2(x)+eps), 0, 1).
    The loss supervises predicted (q_j - x) and parent (q_parent(j) - x);
    mathematically these are coordinate residuals weighted by verified
    source surface coverage. Equivalent to weighted R^3 joint consistency,
    not a claimed reproduction of AniGen's learned skeleton latent decoder.
    """
    logits = predicted_joint_coordinate_logits
    true = source_joint_coordinate_bins
    par = source_parent_joint_indices
    xyz = source_surface_xyz
    eligible = source_surface_valid_mask
    if (
        source_frame_independently_qualified is not True
        or not isinstance(logits, Tensor)
        or logits.ndim != 3 or logits.shape[1] != 3
        or logits.shape[0] < 1 or logits.shape[2] < 2
        or true.shape != logits.shape[:2] or true.dtype != torch.long
        or par.shape != (logits.shape[0],) or par.dtype != torch.long
        or xyz.ndim != 2 or xyz.shape[-1] != 3
        or eligible.shape != (xyz.shape[0],)
        or eligible.dtype != torch.bool or not bool(eligible.any())
        or any(t.device != logits.device for t in (true,par,xyz,eligible))
        or any(not bool(torch.isfinite(t).all()) for t in (logits,xyz))
        or not float("-inf") < coord_min < coord_max < float("inf")
        or type(max_query_points) is not int
        or not 16 <= max_query_points <= 32768
        or not 0 <= confidence_threshold < 1
        or bool((true < 0).any())
        or bool((true >= logits.shape[-1]).any())
        or bool((par < -1).any())
        or bool((par >= logits.shape[0]).any())
    ):
        raise ValueError("RSS_VNEXT_SOURCE_SPATIAL_JOINT_FIELD_NOT_QUALIFIED")
    j = logits.shape[0]
    if any(int(par[i]) >= i for i in range(j)):
        raise ValueError("RSS_VNEXT_SOURCE_SPATIAL_JOINT_NONCAUSAL_PARENT")
    allow_forest=getattr(coordinate_config,"root_policy","SINGLE_ROOT_V6")=="NATIVE_FOREST_V1"
    if not allow_forest and int((par == -1).sum()) != 1:
        raise ValueError("RSS_VNEXT_SOURCE_SPATIAL_JOINT_SINGLE_ROOT_REQUIRED")
    if coordinate_config is not None:
        if (coordinate_config.coord_min,coordinate_config.coord_max,coordinate_config.coord_bins)!=(
                coord_min,coord_max,logits.shape[-1]):
            raise ValueError("RSS_VNEXT_SOURCE_SPATIAL_JOINT_GRID_DRIFT")
        coords=coordinate_config.coordinate_grid(device=logits.device,dtype=torch.float32)
    else:
        coords=torch.linspace(float(coord_min),float(coord_max),logits.shape[-1],
                              device=logits.device,dtype=logits.dtype)
    source_joint_xyz = coords[true]                          # [J,3]
    predicted_joint_xyz = (
        torch.softmax(logits.float(), dim=-1)
        * coords.float().view(1,1,-1)
    ).sum(-1).to(logits.dtype)
    # If the source asset uses a different normalization/center, the caller
    # must NOT set source_frame_independently_qualified. The range check
    # catches obvious datum mismatches, but cannot grant authority itself.
    # Tail pivot extent is not the canonical surface normalization range.
    extent=1. if getattr(coordinate_config,"coordinate_policy","LINEAR_V6")=="CORE_TAIL_V1" else max(abs(coord_min),abs(coord_max))
    if bool((xyz[eligible].abs() > extent * 1.25).any()):
        raise ValueError("RSS_VNEXT_SOURCE_SPATIAL_JOINT_FRAME_DRIFT")
    pos = xyz[eligible].detach()
    if len(pos) > max_query_points:
        sample_ids = torch.linspace(
            0, len(pos) - 1, max_query_points,
            device=pos.device,
        ).round().long()
        pos = pos.index_select(0, sample_ids)
    dists = torch.cdist(pos.float(), source_joint_xyz.detach().float())
    if j > 1:
        ds, js = dists.topk(2, largest=False, dim=-1)
        nearest, d1, d2 = js[:,0], ds[:,0], ds[:,1]
        confidence = (1. - d1 / (d2 + 1.e-8)).clamp(0., 1.)
    else:
        nearest = torch.zeros(len(pos), device=pos.device, dtype=torch.long)
        confidence = torch.ones(len(pos), device=pos.device)
    stable = confidence > confidence_threshold
    if not bool(stable.any()):
        raise ValueError("RSS_VNEXT_SOURCE_SPATIAL_JOINT_ALL_AMBIGUOUS")
    nearest = nearest[stable]
    confidence = confidence[stable]
    # Normalize per source-covered joint, not per volume of the body mesh.
    # Weak, small wing segments therefore receive nonzero training priority.
    joint_weight = torch.zeros(j, device=pos.device).scatter_add_(
        0, nearest, confidence,
    )
    active_joint_count = int((joint_weight > 1.e-8).sum().item())
    weights = confidence / joint_weight[nearest].clamp_min(1.e-8)
    delta = (
        predicted_joint_xyz[nearest] - source_joint_xyz[nearest]
    ).abs().mean(-1)
    parent = par[nearest]
    has_parent = parent >= 0
    if bool(has_parent.any()):
        pred_parent = predicted_joint_xyz[parent[has_parent]]
        gt_parent = source_joint_xyz[parent[has_parent]]
        delta = delta.clone()
        delta[has_parent] = (
            delta[has_parent]
            + (pred_parent - gt_parent).abs().mean(-1)
        )
    loss = (weights.to(delta.dtype) * F.smooth_l1_loss(
        delta, torch.zeros_like(delta), reduction="none",
    )).sum() / active_joint_count
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("RSS_VNEXT_SOURCE_SPATIAL_JOINT_LOSS_NONFINITE")
    return SourceSpatialJointConfidenceResultV1(
        loss=loss, eligible_sample_count=int(stable.sum()),
        ambiguous_sample_count=int((~stable).sum()),
        covered_joint_count=active_joint_count,
    )


__all__ = [
    "SourceSpatialJointConfidenceResultV1",
    "source_spatial_joint_confidence_loss_v1",
]
