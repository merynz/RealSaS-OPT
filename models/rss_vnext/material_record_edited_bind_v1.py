from __future__ import annotations

"""Canonical edit -> bind bridge; all addresses belong to one prediction."""
import torch
from torch import Tensor
from .material_record_edit_v1 import MaterialEditSurfaceV1
from .material_record_pose_v1 import canonical_to_bind_v1, bind_to_canonical_v1


def edited_bind_vertices_v1(surface: MaterialEditSurfaceV1, skin_a: Tensor,
        matrices: Tensor, *, min_singular_value: float, chunk: int = 2048) -> Tensor:
    """Invert the provisional skin only for retained/split rows.

    ADD rows have an existing decoded bind coordinate. They must not acquire
    a new bind identity from inverse LBS on an approximate skin estimate.
    The subsequent mechanical rerun must measure its own canonical residual.
    """
    if type(surface) is not MaterialEditSurfaceV1:
        raise ValueError('MATERIAL_EDIT_BIND_SURFACE_DOMAIN')
    a, lineage, b = surface.bank.xyz, surface.vertex_lineage, surface.generated_bind_xyz
    if (lineage.shape != (len(a), 3) or lineage.dtype != torch.long
            or lineage.device != a.device or bool(((lineage[:, 0] < 0) | (lineage[:, 0] > 2)).any())
            or skin_a.ndim != 2 or skin_a.shape[0] != len(a)
            or skin_a.device != a.device or matrices.device != a.device
            or not bool(torch.isfinite(a).all() and torch.isfinite(skin_a).all() and torch.isfinite(matrices).all())
            or bool((skin_a < 0).any()) or bool(((skin_a.sum(-1)-1).abs() > 1e-4).any())):
        raise ValueError('MATERIAL_EDIT_BIND_ADDRESS_DOMAIN')
    new = lineage[:, 0] == 2
    if (b.shape != (int(new.sum()), 3) or b.device != a.device
            or not b.is_floating_point() or not bool(torch.isfinite(b).all())
            or not bool((~new).any())):
        raise ValueError('MATERIAL_EDIT_BIND_ADDED_ADDRESS_DOMAIN')
    # The existing edit executor appends added slots in the same order as b.
    # Do not allow interleaved or duplicated generated addresses.
    old_count = int((~new).sum())
    if bool(new[:old_count].any()) or len(torch.unique(lineage[new, 1:], dim=0)) != len(b):
        raise ValueError('MATERIAL_EDIT_BIND_ADDED_ADDRESS_DOMAIN')
    old = canonical_to_bind_v1(a[~new], skin_a[~new], matrices,
        min_singular_value=min_singular_value, chunk=chunk)
    return torch.cat((old, b.to(old)), dim=0)


def edited_canonical_cycle_v1(bind: Tensor, skin: Tensor, matrices: Tensor,
        target_a: Tensor, vertex_mass: Tensor):
    """Area-weighted within-candidate pose residual, NOT source supervision."""
    posed = bind_to_canonical_v1(bind, skin, matrices)
    if (target_a.shape != posed.shape or target_a.device != posed.device
            or vertex_mass.shape != (len(bind),) or vertex_mass.device != posed.device
            or not vertex_mass.is_floating_point()
            or not bool(torch.isfinite(target_a).all() and torch.isfinite(vertex_mass).all())
            or bool((vertex_mass < 0).any()) or not bool(vertex_mass.sum() > 0)):
        raise ValueError('MATERIAL_EDIT_CYCLE_DOMAIN')
    m = vertex_mass.detach().to(posed)
    residual = (posed - target_a.to(posed)).square().sum(-1)
    return posed, (m * residual).sum() / m.sum()
