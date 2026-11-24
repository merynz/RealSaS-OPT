from __future__ import annotations

"""Shared per-surface skin distribution loss measure.

Joint channels form one distribution, not independent samples. Sum channel
errors per vertex, then integrate over qualified surface measure. Geometry
and labels cannot receive gradients through the quadrature or targets.
"""
import torch
from torch import Tensor
import torch.nn.functional as F

SCHEMA = "RSSvNext.SkinSurfaceDistributionMeasure.v1"


def surface_distribution_reduce_v1(values: Tensor, mass: Tensor,
                                   mask: Tensor | None = None) -> Tensor:
    if (values.ndim != 2 or mass.shape != values.shape
        or values.device != mass.device or not values.is_floating_point()
        or not mass.is_floating_point()
        or not bool(torch.isfinite(values).all())
        or not bool(torch.isfinite(mass).all()) or bool((mass < 0).any())):
        raise ValueError("RSS_VNEXT_SKIN_LOSS_SURFACE_MEASURE")
    m = mass.detach().to(values.dtype)
    if mask is not None:
        if (mask.dtype != torch.bool or mask.device != values.device
            or mask.shape not in (values.shape, values.shape[1:])):
            raise ValueError("RSS_VNEXT_SKIN_LOSS_SURFACE_MASK")
        m = m * mask
    denom = m.sum()
    if not bool(torch.isfinite(denom)) or not bool(denom > 0):
        raise ValueError("RSS_VNEXT_SKIN_LOSS_NO_QUALIFIED_AREA")
    return (values * m).sum() / denom


def surface_skin_smooth_l1_v1(pred: Tensor, target: Tensor, mass: Tensor,
                             mask: Tensor | None = None) -> Tensor:
    if (pred.ndim != 3 or pred.shape != target.shape
        or pred.device != target.device or not pred.is_floating_point()
        or not target.is_floating_point()):
        raise ValueError("RSS_VNEXT_SKIN_LOSS_DISTRIBUTION_DOMAIN")
    dtype = torch.float64 if pred.dtype == torch.float64 else torch.float32
    per_vertex = F.smooth_l1_loss(
        pred.to(dtype), target.detach().to(dtype), reduction="none",
    ).sum(-1)
    return surface_distribution_reduce_v1(per_vertex, mass, mask)
