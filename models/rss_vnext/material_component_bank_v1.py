from __future__ import annotations

"""Lossless component/category bank reduction and full-bank AXIS attention.

Chunking changes execution, never key support or the softmax denominator.
No learned parameters or source semantic labels enter these operators.
"""
import torch
from torch import Tensor, nn
import torch.nn.functional as F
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


def project_full_bank_kv_v1(attention,keys):
    """Existing packed MHA parameters; local forward-only K/V reuse.

    Not a persistent cache: differentiable when called during training.
    Only the actual homogeneous, unmasked, batch-first record attention ABI
    is supported. Never silently change a custom attention operator.
    """
    if (type(attention) is not nn.MultiheadAttention or not attention.batch_first
            or not attention._qkv_same_embed_dim or attention.bias_k is not None
            or attention.bias_v is not None or attention.add_zero_attn or attention.dropout!=0.
            or keys.ndim!=3 or not keys.shape[0] or not keys.shape[1]
            or keys.shape[-1]!=attention.embed_dim):
        raise ValueError("MATERIAL_PROJECTED_ATTENTION_DOMAIN")
    w=attention.embed_dim
    bias=None if attention.in_proj_bias is None else attention.in_proj_bias[w:]
    # Contiguous projection output. Split the head dimensions without
    # materializing another key/value bank for each query chunk.
    kv=F.linear(keys,attention.in_proj_weight[w:],bias)
    k,v=kv.split(w,dim=-1)
    def heads(x):
        return x.reshape(x.shape[0],x.shape[1],attention.num_heads,w//attention.num_heads).transpose(1,2)
    return heads(k),heads(v)


def read_projected_full_bank_v1(attention,query,projected,*,max_query_chunk=256,max_pairs=PAIR_BUDGET):
    k,v=projected;w=attention.embed_dim
    if (type(max_query_chunk) is not int or max_query_chunk<1
            or type(max_pairs) is not int or max_pairs<1 or query.ndim!=3
            or not query.shape[1] or query.shape[-1]!=w
            or k.ndim!=4 or k.shape!=v.shape or k.shape[0]!=query.shape[0]
            or k.shape[1]!=attention.num_heads or k.shape[-1]!=w//attention.num_heads
            or k.device!=query.device or v.device!=query.device):
        raise ValueError("MATERIAL_PROJECTED_ATTENTION_READ_DOMAIN")
    if k.shape[0]*k.shape[2]>max_pairs:
        raise ValueError("MATERIAL_PROJECTED_ATTENTION_KEY_BUDGET_HOLD")
    chunk=min(max_query_chunk,max_pairs//(k.shape[0]*k.shape[2]))
    bias=None if attention.in_proj_bias is None else attention.in_proj_bias[:w]
    def block(x,k,v):
        q=F.linear(x,attention.in_proj_weight[:w],bias)
        q=q.reshape(x.shape[0],x.shape[1],attention.num_heads,w//attention.num_heads).transpose(1,2)
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False)
        return attention.out_proj(y.transpose(1,2).reshape(x.shape[0],x.shape[1],w))
    parts=query.split(chunk,dim=1)
    # Recompute only query/attention/output work on backward, not the
    # shared K/V projections. Retain gradient paths to memory and weights.
    return torch.cat([checkpoint(block,q,k,v,use_reentrant=False)
        if attention.training and torch.is_grad_enabled() else block(q,k,v)
        for q in parts],dim=1)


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
        # Preserve custom/legacy MHA behavior outside the supported ABI.
        if (type(attention) is nn.MultiheadAttention and attention.batch_first
                and attention._qkv_same_embed_dim and attention.bias_k is None
                and attention.bias_v is None and not attention.add_zero_attn
                and attention.dropout==0. and keys.shape[0]*keys.shape[1]<=max_pairs):
            return read_projected_full_bank_v1(attention,query,
                project_full_bank_kv_v1(attention,keys),max_query_chunk=chunk,max_pairs=max_pairs)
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
