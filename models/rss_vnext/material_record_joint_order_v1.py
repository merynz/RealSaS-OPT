from __future__ import annotations

"""Causal AXIS joint addresses are a permutation of generated latent rows."""
import torch
from torch import Tensor


def emitted_articulation_rows_v1(articulation_h: Tensor, material_order: tuple[int, ...]) -> Tensor:
    """Align latent features to emitted pivot/skin columns, never source IDs."""
    if (articulation_h.ndim != 3 or articulation_h.shape[0] != 1
            or not articulation_h.shape[1] or not articulation_h.shape[2]
            or not articulation_h.is_floating_point() or not bool(torch.isfinite(articulation_h).all())
            or type(material_order) is not tuple or len(material_order) != articulation_h.shape[1]
            or any(type(i) is not int for i in material_order)
            or sorted(material_order) != list(range(articulation_h.shape[1]))):
        raise ValueError('MATERIAL_RECORD_EMITTED_JOINT_ORDER_DOMAIN')
    ids = torch.tensor(material_order, device=articulation_h.device, dtype=torch.long)
    return articulation_h.index_select(1, ids)
