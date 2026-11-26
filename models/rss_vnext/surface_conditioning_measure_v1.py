from __future__ import annotations

"""Detached physical surface quadrature for AXIS conditioning, not truth.

Vertex and face token families retain separate total attention budgets.
The log-mass correction changes sampling measure, not geometry authority.
"""
import torch
from torch import Tensor
from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1

LEGACY = "TOKEN_COUNT_V1"
MEASURE = "SURFACE_MEASURE_V1"


def surface_conditioning_masses_v1(xyz: Tensor, faces: Tensor) -> tuple[Tensor, Tensor]:
    vertex = tessa_vertex_surface_mass_v1(xyz, faces)
    with torch.no_grad():
        tri = xyz.detach().float()[0, faces]
        area = .5 * torch.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], dim=-1).norm(dim=-1)
        if not bool(torch.isfinite(area).all()) or not bool(area.sum() > 0):
            raise ValueError("RSS_VNEXT_CONDITIONING_FACE_MEASURE")
        face = (area / area.sum())[None]
    return vertex, face


def normalized_measure_v1(mass: Tensor, *, batch: int, keys: int, device) -> Tensor:
    if (mass.shape != (batch, keys) or mass.device != device
            or not mass.is_floating_point() or not bool(torch.isfinite(mass).all())
            or bool((mass < 0).any()) or not bool((mass.sum(-1) > 0).all())):
        raise ValueError("RSS_VNEXT_CONDITIONING_MEASURE_DOMAIN")
    m = mass.detach().float()
    return m / m.sum(-1, keepdim=True)


def measure_attention_bias_v1(mass: Tensor | None, query: Tensor, key: Tensor, heads: int) -> Tensor | None:
    """Add log quadrature mass to attention scores; zero mass is masked.

    Do not normalize mixed-family mass here: their relative budgets matter.
    Batch-one uses a broadcastable 2D mask instead of duplicating heads.
    """
    if mass is None:
        return None
    b, q, _ = query.shape
    k = key.shape[1]
    normalized_measure_v1(mass, batch=b, keys=k, device=query.device)
    with torch.no_grad():
        logm = mass.detach().float().log().to(query.dtype)
        if b == 1:
            return logm[0].expand(q, k)
        return logm[:, None, None, :].expand(b, heads, q, k).reshape(b * heads, q, k)
