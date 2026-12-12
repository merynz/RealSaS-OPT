"""Astra-derived, opt-in native execution policies. No model state changes.
Keep the scope active through forward AND backward. Baseline remains default.
"""
from contextlib import contextmanager
from contextvars import ContextVar

_NATIVE_MODE = ContextVar("busted_native_execution_v1", default="baseline")

def native_execution_mode_v1():
    return _NATIVE_MODE.get()

@contextmanager
def native_execution_v1(mode):
    if not isinstance(mode, str) or mode not in ("baseline", "reuse", "compact"):
        raise ValueError("NATIVE_EXECUTION_MODE_V1")
    token = _NATIVE_MODE.set(mode)
    try:
        yield
    finally:
        _NATIVE_MODE.reset(token)

def native_gradients_finite_v1(gradients):
    import torch
    groups = {}
    for g in gradients.values():
        groups.setdefault(g.device, []).append(torch.isfinite(g).all())
    return all(bool(torch.stack(items).all()) for items in groups.values())

def native_gradient_norms_v1(gradients):
    import torch
    groups = {}
    for name, g in gradients.items():
        dtype = torch.float64 if g.dtype == torch.float64 else torch.float32
        norm = torch.linalg.vector_norm(g.detach(), dtype=dtype)
        groups.setdefault((g.device, dtype), {})[name] = norm
    values = {}
    for group in groups.values():
        rows = torch.stack(list(group.values())).cpu().tolist()
        values.update(zip(group, rows, strict=True))
    return {name: values[name] for name in gradients}
