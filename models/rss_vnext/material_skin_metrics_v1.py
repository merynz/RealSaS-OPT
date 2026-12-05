"""Skin probability distribution errors on the same native vertex addresses.

TV is invariant to unused palette columns. MAE is retained for historical
reports, not as V8 canonical admission authority.
"""
import math
import torch


def stationary_skin_limit_v1(row,*,canonical):
    key=("max_admitted_source_codec_weight_tv" if canonical
         else "max_admitted_source_codec_weight_mae")
    value=row.get(key)
    if type(value) not in (float,int) or not math.isfinite(value) or not 0<=value<=1:
        raise ValueError("MATERIAL_STATIONARY_FSQ_THRESHOLD:"+key)
    return float(value)


def surface_skin_metrics_v1(predicted,target,mass):
    if (predicted.shape!=target.shape or predicted.ndim!=3 or predicted.shape[-1]<1
            or mass.shape!=predicted.shape[:2] or predicted.device!=target.device
            or predicted.device!=mass.device):
        raise ValueError("MATERIAL_SKIN_METRIC_DOMAIN")
    p,t,m=predicted.double(),target.double(),mass.double()
    if any(not bool(torch.isfinite(x).all()) or bool((x<0).any()) for x in (p,t,m)):
        raise ValueError("MATERIAL_SKIN_METRIC_NUMERIC_DOMAIN")
    if any(not torch.allclose(x,torch.ones_like(x),atol=1e-4,rtol=0.)
           for x in (p.sum(-1),t.sum(-1),m.sum(-1))):
        raise ValueError("MATERIAL_SKIN_METRIC_NORMALIZATION")
    l1=(p-t).abs().sum(-1)
    # Mean over actor batch, surface mass normalized within each actor.
    tv=(m*l1*.5).sum(-1).mean()
    mae=(m*l1/p.shape[-1]).sum(-1).mean()
    return dict(tv=tv,mae=mae,vertex_tv=l1*.5)
