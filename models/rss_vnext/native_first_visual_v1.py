from __future__ import annotations

"""Loss accounting for source-qualified visual supervision before extraction."""

import math
import torch
from torch import Tensor


def add_native_visual_losses_v1(*,native_total,semantic,rgb,ray,rgb_weight,ray_weight):
    """Semantic is already weighted by the shared semantic objective.

    An absent sparse family stays absent. Invalid supplied losses or disabled
    supplied targets cannot be silently converted into zeros.
    """
    if any(type(w) not in (int,float) or not math.isfinite(w) or w<0
           for w in (rgb_weight,ray_weight)):
        raise ValueError("RSS_VNEXT_NATIVE_VISUAL_WEIGHT_DOMAIN")
    def scalar(v):
        return isinstance(v,Tensor) and v.ndim==0 and bool(torch.isfinite(v.detach()))
    if not scalar(native_total):
        raise ValueError("RSS_VNEXT_NATIVE_VISUAL_NATIVE_DOMAIN")
    total=native_total
    for name,value,weight in (("SEMANTIC",semantic,1.),("RGB",rgb,rgb_weight),("RAY",ray,ray_weight)):
        if value is None:
            continue
        if weight<=0 or not scalar(value):
            raise ValueError("RSS_VNEXT_NATIVE_VISUAL_LOSS_DOMAIN:"+name)
        total=total+weight*value
    if not scalar(total):
        raise ValueError("RSS_VNEXT_NATIVE_VISUAL_TOTAL_NONFINITE")
    return total


def native_visual_gradient_norms_v1(*,named_parameters,tasks):
    """Every admitted objective must reach each specified trainable head.

    Read-only autograd probes retain the actual update graph. Missing
    targets produce no metric; a true finite zero at convergence is reported
    as zero rather than conflated with a detached or disconnected loss.
    """
    output={}
    for task,(loss,prefixes) in tasks.items():
        if loss is None:
            continue
        if not isinstance(loss,Tensor) or loss.ndim!=0 or not loss.requires_grad:
            raise RuntimeError("RSS_VNEXT_NATIVE_VISUAL_DETACHED_OBJECTIVE:"+task)
        owned=[(name,p) for name,p in named_parameters if p.requires_grad
               and any(name.startswith(prefix) for prefix in prefixes)]
        if not owned:
            raise RuntimeError("RSS_VNEXT_NATIVE_VISUAL_MISSING_OWNER:"+task)
        gradients=torch.autograd.grad(loss,[p for _,p in owned],allow_unused=True,retain_graph=True)
        for prefix in prefixes:
            selected=[g for (name,_),g in zip(owned,gradients) if name.startswith(prefix) and g is not None]
            if not selected or any(not bool(torch.isfinite(g).all()) for g in selected):
                raise RuntimeError("RSS_VNEXT_NATIVE_VISUAL_GRADIENT_DISCONNECTED:"+task+":"+prefix)
            norm=sum(float(g.detach().float().norm().item())**2 for g in selected)**.5
            if not math.isfinite(norm):
                raise RuntimeError("RSS_VNEXT_NATIVE_VISUAL_GRADIENT_NONFINITE:"+task)
            output[task+":"+prefix]=norm
    return output
