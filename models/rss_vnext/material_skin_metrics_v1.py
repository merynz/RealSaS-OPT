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


def surface_skin_metrics_v1(predicted,target,mass,*,vertex_chunk=1024):
    if (predicted.shape!=target.shape or predicted.ndim!=3 or min(predicted.shape)<1
            or mass.shape!=predicted.shape[:2] or predicted.device!=target.device
            or predicted.device!=mass.device or type(vertex_chunk) is not int or vertex_chunk<1):
        raise ValueError("MATERIAL_SKIN_METRIC_DOMAIN")
    m=mass.double()
    if not bool(torch.isfinite(m).all()) or bool((m<0).any()):
        raise ValueError("MATERIAL_SKIN_METRIC_NUMERIC_DOMAIN")
    if not torch.allclose(m.sum(-1),torch.ones_like(m.sum(-1)),atol=1e-4,rtol=0.):
        raise ValueError("MATERIAL_SKIN_METRIC_NORMALIZATION")
    rows=[]
    # Stationary replay uses no_grad; bound FP64 temporary storage by chunk*J.
    for start in range(0,predicted.shape[1],vertex_chunk):
        p=predicted[:,start:start+vertex_chunk].double()
        t=target[:,start:start+vertex_chunk].double()
        if any(not bool(torch.isfinite(x).all()) or bool((x<0).any()) for x in (p,t)):
            raise ValueError("MATERIAL_SKIN_METRIC_NUMERIC_DOMAIN")
        if any(not torch.allclose(x,torch.ones_like(x),atol=1e-4,rtol=0.)
               for x in (p.sum(-1),t.sum(-1))):
            raise ValueError("MATERIAL_SKIN_METRIC_NORMALIZATION")
        rows.append((p-t).abs().sum(-1))
    l1=torch.cat(rows,dim=1)
    return dict(tv=(m*l1*.5).sum(-1).mean(),
                mae=(m*l1/predicted.shape[-1]).sum(-1).mean(),vertex_tv=l1*.5)
