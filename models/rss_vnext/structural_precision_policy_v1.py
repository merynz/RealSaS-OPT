from __future__ import annotations

"""Explicit E training-only precision scope.

Only spatial query attention and pair MLP opt into CUDA BF16. Parameter
storage, geometry, causal token selection, geodesic, probability arithmetic,
loss reductions and optimizer remain in their existing FP32 domains. No
global autocast or silent hardware fallback. The decoder captures the scope
in its checkpointed chunk closure, including backward recomputation.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

FP32="FP32"
BF16_SPATIAL="CUDA_BF16_SPATIAL_ATTENTION_PAIR_V1"
MODES=frozenset((FP32,BF16_SPATIAL))
_active=ContextVar("rss_structural_precision_v1",default=FP32)

def validate_structural_precision_v1(mode,model):
    if type(mode) is not str or mode not in MODES:
        raise ValueError("RSS_VNEXT_STRUCTURAL_PRECISION_MODE")
    if mode==FP32:
        return
    if model.cfg.skin_decoder_mode!="POINT_QUERY_CROSS_ATTENTION":
        raise ValueError("RSS_VNEXT_STRUCTURAL_PRECISION_SPATIAL_REQUIRED")
    parameters=tuple(model.mira.spatial_decoder.parameters())
    devices={p.device for p in parameters}
    if (not parameters or len(devices)!=1
        or any(p.dtype!=torch.float32 or not p.is_cuda for p in parameters)):
        raise ValueError("RSS_VNEXT_STRUCTURAL_BF16_CUDA_FP32_PARAMETERS_REQUIRED")
    device=next(iter(devices))
    with torch.cuda.device(device):
        if not torch.cuda.is_bf16_supported(including_emulation=False):
            raise ValueError("RSS_VNEXT_STRUCTURAL_BF16_NATIVE_SUPPORT_REQUIRED")

@contextmanager
def structural_precision_scope_v1(mode):
    if type(mode) is not str or mode not in MODES:
        raise ValueError("RSS_VNEXT_STRUCTURAL_PRECISION_MODE")
    token=_active.set(mode)
    try:
        yield
    finally:
        _active.reset(token)

def spatial_bf16_active_v1():
    return _active.get()==BF16_SPATIAL
