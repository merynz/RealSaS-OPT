"""Nested render membership independent of physical SLR."""
import torch

def retained_render_mass_v8(logits,level):
    if (not isinstance(logits,torch.Tensor) or logits.ndim<1 or logits.shape[-1]!=3
            or not logits.is_floating_point() or not bool(torch.isfinite(logits).all())
            or type(level) is not int or not 0<=level<=2):
        raise ValueError("V8_RENDER_MEMBERSHIP_DOMAIN")
    if level==0:return torch.ones_like(logits[...,0],dtype=torch.float32)
    return logits.float().softmax(-1)[...,level:].sum(-1).clamp(0.,1.)
