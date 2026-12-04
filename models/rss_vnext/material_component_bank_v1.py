from __future__ import annotations

"""Lossless component/category bank reduction and full-bank AXIS attention.

Chunking changes execution, never key support or the softmax denominator.
No learned parameters or source semantic labels enter these operators.
"""
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

PAIR_BUDGET = 1 << 20  # query-key pairs per chunk, excluding head multiplicity


def component_area_pool_v1(h: Tensor, logits: Tensor, measure: Tensor,
        ids: Tensor, categories: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Return [C,A,H] pooled features, [C,A] masses and sorted component IDs.

    Per-category reduction avoids [V,A,H] expansion. Zero-area components
    remain present with zero mass; no component or category is selected away.
    """
    components, inverse = torch.unique(ids, sorted=True, return_inverse=True)
    c = len(components)
    with torch.autocast(device_type=h.device.type, enabled=False):
        dtype = torch.float64 if h.dtype == torch.float64 else torch.float32
        x = h.to(dtype)
        m = measure.to(dtype)
        tiny = torch.finfo(dtype).tiny
        local = m / m.new_zeros(c).index_add(0, inverse, m)[inverse].clamp_min(tiny)
        p = logits.to(dtype).softmax(-1).index_select(1, categories) * local[:, None]
        def reduce_one(x, w):
            mass = w.new_zeros(c).index_add(0, inverse, w)
            pooled = x.new_zeros(c, x.shape[-1]).index_add(0, inverse, w[:, None] * x)
            return pooled / mass.clamp_min(tiny)[:, None], mass
        rows = [checkpoint(reduce_one, x, w, use_reentrant=False)
                if torch.is_grad_enabled() and (x.requires_grad or w.requires_grad)
                else reduce_one(x, w) for w in p.unbind(1)]
        pooled = torch.stack([r[0] for r in rows], dim=1).to(h.dtype)
        masses = torch.stack([r[1] for r in rows], dim=1).to(h.dtype)
    return pooled, masses, components


def axis_full_bank_attention_v1(attention: nn.MultiheadAttention, query: Tensor, keys: Tensor,
        *, component_key_ids: Tensor | None = None, max_pairs: int = PAIR_BUDGET):
    """Exact-support query chunks; optional reduction of full-bank weights.

    Component mode returns (sorted component IDs, [Q,C] average-head mass).
    Other scene keys remain in the softmax denominator. Training chunks are
    checkpointed to bound retained attention activations, not total FLOPs.
    """
    if (type(max_pairs) is not int or max_pairs < 1 or query.ndim != 3
            or keys.ndim != 3 or query.shape[0] != keys.shape[0]
            or not len(query[0]) or not len(keys[0])):
        raise ValueError("AXIS_FULL_BANK_ATTENTION_DOMAIN")
    chunk = max(1, max_pairs // (keys.shape[0] * keys.shape[1]))
    if component_key_ids is None:
        def block(q, k):
            return attention(q, k, k, need_weights=False)[0]
    else:
        if (query.shape[0] != 1 or component_key_ids.ndim != 1
                or component_key_ids.dtype != torch.long or not len(component_key_ids)
                or len(component_key_ids) > keys.shape[1] or component_key_ids.device != keys.device
                or attention.dropout != 0.):
            raise ValueError("AXIS_FULL_BANK_COMPONENT_DOMAIN")
        components, inverse = torch.unique(component_key_ids, sorted=True, return_inverse=True)
        def block(q, k):
            _, weights = attention(q, k, k, need_weights=True, average_attn_weights=True)
            tail = weights[0, :, -len(inverse):].float()
            return tail.new_zeros(len(tail), len(components)).index_add(1, inverse, tail)
    split = query.split(chunk, dim=1)
    if len(split) == 1:
        result = block(query, keys)
    else:
        result = torch.cat([checkpoint(block, q, keys, use_reentrant=False)
                            if attention.training and torch.is_grad_enabled() else block(q, keys)
                            for q in split], dim=1 if component_key_ids is None else 0)
    return result if component_key_ids is None else (components, result)
