"""V65/R2 learned record refinement, integrated native TESSA owner.
The historical codec remains reproducible; V66 selects this ABI explicitly
before optimizer construction. No teacher count or source XYZ in decoding.
"""
from dataclasses import replace
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from .material_record_codec_v1 import MaterialRecordCodecV1
from .material_hybrid_pair_pointer_v1 import MaterialHybridPairPointerV1

REVISION="NATIVE_TESSA_V66_MLP4_LOCAL_BALANCED_HYBRID256"
GEOMETRY_LR=1e-3
LOCAL_WEIGHT=2.0

class NativeRecordSlotRefinementV66(nn.Module):
    """The exact MLP arm of V65 and successful R2; preserve checkpoint keys."""
    def __init__(self,w):
        super().__init__()
        self.norm=nn.LayerNorm(w)
        self.norm2=nn.LayerNorm(w)
        self.mix=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))
        self.ff=nn.Sequential(nn.Linear(w,2*w),nn.GELU(),nn.Linear(2*w,w))

    def forward(self,h):
        h=h+self.mix(self.norm(h))
        return h+self.ff(self.norm2(h))

class NativeRefinedMaterialRecordCodecV66(nn.Module):
    """Same codec, four live residual refinement blocks, same material address."""
    revision=REVISION
    def __init__(self,base):
        super().__init__()
        if type(base) is not MaterialRecordCodecV1:
            raise TypeError("V66_BASE_CODEC_ABI")
        self.base=base
        self.policy=base.policy
        self.width=base.width
        self.code_width=base.code_width
        self.blocks=nn.ModuleList(NativeRecordSlotRefinementV66(self.width) for _ in range(4))
        self.delta=nn.Linear(self.width,3)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)
        self.blocks.to(base.slots)
        self.delta.to(base.slots)

    def encode(self,*args,**kwargs):
        return self.base.encode(*args,**kwargs)
    def project(self,*args,**kwargs):
        return self.base.project(*args,**kwargs)
    def open(self,z):
        return self.open_from_hidden(z,self.project(z))
    def open_from_hidden(self,z,h,**kwargs):
        out=self.base.open_from_hidden(z,h,**kwargs)
        def block(x,f):
            initial=f
            for layer in self.blocks:
                f=layer(f)
            return x+self.policy.cell_spacing*self.delta(f-initial),f
        parts=[checkpoint(block,x,f,use_reentrant=False)
            if self.training and torch.is_grad_enabled() else block(x,f)
            for x,f in zip(out.xyz.split(32),out.features.split(32))]
        return replace(out,xyz=torch.cat([x for x,_ in parts]),features=torch.cat([f for _,f in parts]))

    def native_loss(self,opened,vertices,targets):
        # Source arrays are used only here. R2 exact balanced CE and local
        # normalized SmoothL1, not a generated/native correspondence.
        terms=self.base.native_loss(opened,vertices,targets)
        y=targets.counts-1
        ce=F.cross_entropy(opened.count_logits.float(),y,reduction="none")
        freq=torch.bincount(y,minlength=opened.count_logits.shape[-1]).clamp_min(1)
        w=1/freq[y].float()
        terms["count"]=.5*ce.mean()+.5*(ce*w).sum()/w.sum()
        x=opened.realize(targets.counts).xyz.float()
        t=vertices[targets.raw_vertex_ids].detach().float()
        r=targets.handles(torch.arange(len(t),device=t.device))[:,0]
        def center(q):
            return q-(q.new_zeros(len(targets.counts),3).index_add(0,r,q)/targets.counts[:,None])[r]
        scale=(t.new_zeros(len(targets.counts)).index_add(0,r,center(t).square().sum(-1))/targets.counts).sqrt().clamp_min(self.policy.cell_spacing*.05)
        local=center(x-t)/scale[r,None]
        terms["record_local_geometry"]=F.smooth_l1_loss(local,torch.zeros_like(local))
        return terms

def activate_native_tessa_v66(model,*,component_balanced=False):
    """Install on the actual model before stage configuration/optimizer.
    Explicit migration boundary; never load an old full checkpoint strictly
    into the new ABI, or reinterpret historical factory receipts.
    """
    if not (model.cfg.material_native_local_trs_readout and model.cfg.material_native_only_graph):
        raise ValueError("V66_NATIVE_GRAPH_REQUIRED")
    d=model.tessa.material_domain
    if type(d.record_codec) is not MaterialRecordCodecV1:
        raise ValueError("V66_CODEC_ALREADY_MIGRATED_OR_UNKNOWN")
    from .material_record_codec_v1 import MaterialOrientedPointerV1
    if type(d.record_pointer) is MaterialOrientedPointerV1:
        d.record_pointer=MaterialHybridPairPointerV1.from_base(d.record_pointer,
            component_balanced=component_balanced).to(d.record_codec.slots)
    elif (type(d.record_pointer) is not MaterialHybridPairPointerV1
            or d.record_pointer.component_balanced!=component_balanced):
        raise ValueError("V66_POINTER_ABI")
    d.record_codec=NativeRefinedMaterialRecordCodecV66(d.record_codec)
    return d

def make_busted_native_capacity_model_v66(*,vision_encoder,native_graph_readout_policy="CAUSAL_JOINT_V1",
        native_dual_skin=False):
    """Selected next native model entry; old V8 builder remains historical."""
    from .native_capacity_profile_v8 import make_busted_native_capacity_config_v8
    from .unified_character_model import RSSvNextUnifiedCharacterModel
    model=RSSvNextUnifiedCharacterModel(make_busted_native_capacity_config_v8(
        native_graph_readout_policy=native_graph_readout_policy,
        native_dual_skin=native_dual_skin),vision_encoder=vision_encoder)
    activate_native_tessa_v66(model,component_balanced=native_dual_skin)
    return model
