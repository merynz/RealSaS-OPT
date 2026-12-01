from __future__ import annotations

"""Same-subject, same-camera RGB/normal attention for the native MV-Adapter path.

The native MV/ref processor is retained. This is a zero-initialized additional
residual, not a replacement of pretrained attention or a twelve-camera group.
"""

import torch
from torch import Tensor, nn
import torch.nn.functional as F

VIEWS = 6


class StageBCrossDomainAttentionV1(nn.Module):
    def __init__(self, dim: int, inner_dim: int):
        super().__init__()
        self.to_q_cd=nn.Linear(dim,inner_dim,bias=False)
        self.to_k_cd=nn.Linear(dim,inner_dim,bias=False)
        self.to_v_cd=nn.Linear(dim,inner_dim,bias=False)
        self.to_out_cd=nn.Linear(inner_dim,dim)
        nn.init.zeros_(self.to_out_cd.weight)
        nn.init.zeros_(self.to_out_cd.bias)

    def forward(self, hidden:Tensor, *, heads:int)->Tensor:
        if (hidden.ndim!=3 or hidden.shape[0]<12 or hidden.shape[0]%12
            or hidden.shape[-1]!=self.to_q_cd.in_features
            or type(heads) is not int or heads<1
            or self.to_q_cd.out_features%heads):
            raise ValueError("RSS_VNEXT_STAGE_B_CD_LAYOUT")
        b=hidden.shape[0]//12
        t=hidden.shape[1]
        d=self.to_q_cd.out_features//heads
        def split(x):
            # [B,M,V,T,H,D] -> [B,V,H,M*T,D]. Queries and keys
            # from different subjects or cameras NEVER share a group.
            return x.reshape(b,2,VIEWS,t,heads,d).permute(0,2,4,1,3,5).reshape(b*VIEWS,heads,2*t,d)
        q=split(self.to_q_cd(hidden))
        k=split(self.to_k_cd(hidden))
        v=split(self.to_v_cd(hidden))
        y=F.scaled_dot_product_attention(q,k,v,dropout_p=0.,is_causal=False)
        y=y.reshape(b,VIEWS,heads,2,t,d).permute(0,3,1,4,2,5).reshape(b*12,t,heads*d)
        return self.to_out_cd(y)


class StageBNativeCrossDomainProcessorV1(nn.Module):
    """Explicit processor ABI: source cache write bypasses CD, including recompute."""
    def __init__(self,native:nn.Module):
        super().__init__()
        q=getattr(native,"to_q_mv",None)
        if not isinstance(q,nn.Linear) or not getattr(native,"use_mv",False):
            raise ValueError("RSS_VNEXT_STAGE_B_CD_NATIVE_MV_REQUIRED")
        self.native=native
        self.cross_domain=StageBCrossDomainAttentionV1(q.in_features,q.out_features).to(device=q.weight.device,dtype=q.weight.dtype)

    def __call__(self,attn,hidden_states,encoder_hidden_states=None,attention_mask=None,
                 temb=None,mv_scale=1.,ref_hidden_states=None,ref_scale=1.,
                 cache_hidden_states=None,use_mv=True,use_ref=True,num_views=None,
                 *args,**kwargs):
        # Explicit arguments are necessary: Diffusers filters processor kwargs
        # against inspect.signature(processor.__call__). No mutable hook state.
        active=bool(use_mv) and cache_hidden_states is None
        if active and (num_views!=VIEWS or encoder_hidden_states is not None
                       or attention_mask is not None or hidden_states.ndim!=3
                       or getattr(attn,"spatial_norm",None) is not None
                       or getattr(attn,"group_norm",None) is not None):
            raise ValueError("RSS_VNEXT_STAGE_B_CD_SELF_ATTENTION_ABI")
        base=self.native(attn,hidden_states,encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,temb=temb,mv_scale=mv_scale,
            ref_hidden_states=ref_hidden_states,ref_scale=ref_scale,
            cache_hidden_states=cache_hidden_states,use_mv=use_mv,use_ref=use_ref,
            num_views=num_views,*args,**kwargs)
        if not active:
            return base
        delta=self.cross_domain(hidden_states,heads=attn.heads)
        if delta.shape!=base.shape:
            raise RuntimeError("RSS_VNEXT_STAGE_B_CD_NATIVE_SHAPE_DRIFT")
        return base+delta/attn.rescale_output_factor


def installed_stage_b_cd_layers_v1(unet)->tuple[str,...]:
    return tuple(sorted(k for k,p in getattr(unet,"attn_processors",{}).items()
                        if isinstance(p,StageBNativeCrossDomainProcessorV1)))


def install_stage_b_cd_layers_v1(unet,layers:tuple[str,...])->None:
    if type(layers) is not tuple or not layers or layers!=tuple(sorted(set(layers))):
        raise ValueError("RSS_VNEXT_STAGE_B_CD_LAYER_POLICY")
    current=installed_stage_b_cd_layers_v1(unet)
    if current:
        if current!=layers:
            raise ValueError("RSS_VNEXT_STAGE_B_CD_INSTALLED_LAYER_DRIFT")
        return
    processors=dict(getattr(unet,"attn_processors",{}))
    for k in layers:
        native=processors.get(k)
        if (not k.endswith(".attn1.processor") or not isinstance(native,nn.Module)
            or type(native).__name__ not in ("DecoupledMVRowSelfAttnProcessor2_0",
                                             "DecoupledMVRowColSelfAttnProcessor2_0")):
            raise ValueError("RSS_VNEXT_STAGE_B_CD_UNSUPPORTED_NATIVE_LAYER:"+k)
        processors[k]=StageBNativeCrossDomainProcessorV1(native)
    unet.set_attn_processor(processors)
    if installed_stage_b_cd_layers_v1(unet)!=layers:
        raise RuntimeError("RSS_VNEXT_STAGE_B_CD_INSTALL_FAILED")
