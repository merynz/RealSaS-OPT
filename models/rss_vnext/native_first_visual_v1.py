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
