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

# Source migration of the retained V143/V152 architecture, not its actor-fit
# parameter values. A distinct revision prevents an old V134 pilot manifest
# from admitting this changed parameter topology.
ADDRESS_ANCHORED_REVISION = "NATIVE_TESSA_AXIS_V181_ADDRESS_ANCHORED_V1"
RESIDUAL_READOUT_REVISION = "NATIVE_TESSA_V66_V143_SURFACE_V152_COUNT_V1"


class NativeSurfaceResidualV143(nn.Module):
    """Same source-free bind-position readout used in the retained V149 base."""
    def __init__(self, linear):
        super().__init__()
        if type(linear) is not nn.Linear or linear.out_features != 3:
            raise ValueError("NATIVE_V143_SURFACE_READOUT_ABI")
        self.weight, self.bias = linear.weight, linear.bias
        d, h = linear.in_features, 512
        self.residual = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, h), nn.GELU(),
            nn.Linear(h, h), nn.GELU(), nn.Linear(h, 3),
        ).to(linear.weight)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        return F.linear(x, self.weight, self.bias) + self.residual(x)


class SharedCountResidualV152(nn.Module):
    """Same per-record count head; no source count enters forward."""
    def __init__(self, linear):
        super().__init__()
        if type(linear) is not nn.Linear:
            raise ValueError("NATIVE_V152_COUNT_READOUT_ABI")
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight, self.bias = linear.weight, linear.bias
        self.residual = nn.Sequential(
            nn.LayerNorm(self.in_features), nn.Linear(self.in_features, 256),
            nn.GELU(), nn.Linear(256, self.out_features),
        ).to(linear.weight)
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(self, h):
        return F.linear(h, self.weight, self.bias) + self.residual(h)


def activate_native_residual_readouts_v1(model):
    """Explicit pre-optimizer source migration in the existing native owners.

    This does not load a diagnostic overlay, change source targets, or
    qualify this revision for the V134 plan. Both forward paths are the
    existing owner's decoder; no alternate execution path is introduced.
    """
    from .material_bind_relation_v1 import MaterialBindRelationHeadV1
    if not (model.cfg.material_native_local_trs_readout and
            model.cfg.material_native_only_graph):
        raise ValueError("NATIVE_RESIDUAL_READOUT_GRAPH_REQUIRED")
    d = model.tessa.material_domain
    codec, bind = d.record_codec, d.record_bind_relation
    if (type(codec) is not NativeRefinedMaterialRecordCodecV66 or
            codec.revision != REVISION or
            type(codec.base.count_head) is not nn.Linear or
            type(bind) is not MaterialBindRelationHeadV1 or
            type(bind.surface) is not nn.Linear):
        raise ValueError("NATIVE_RESIDUAL_READOUT_ABI")
    # Construct both before changing either owner; retain weight parameter
    # identities and old key paths while adding only zero-init residual keys.
    surface = NativeSurfaceResidualV143(bind.surface)
    count = SharedCountResidualV152(codec.base.count_head)
    surface.train(bind.surface.training)
    count.train(codec.base.count_head.training)
    bind.surface = surface
    codec.base.count_head = count
    codec.revision = RESIDUAL_READOUT_REVISION
    return d


def make_busted_native_capacity_model_v66(*,vision_encoder,native_graph_readout_policy="CAUSAL_JOINT_V1",
        native_dual_skin=False,native_residual_readouts=False,native_addressed_codec=False):
    """Selected next native model entry; old V8 builder remains historical."""
    if (type(native_addressed_codec) is not bool or
            (native_addressed_codec and not native_residual_readouts) or
            type(native_residual_readouts) is not bool or
            (native_residual_readouts and (not native_dual_skin or
             native_graph_readout_policy != "FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1"))):
        raise ValueError("NATIVE_RESIDUAL_READOUT_SELECTION")
    from .native_capacity_profile_v8 import make_busted_native_capacity_config_v8
    from .unified_character_model import RSSvNextUnifiedCharacterModel
    model=RSSvNextUnifiedCharacterModel(make_busted_native_capacity_config_v8(
        native_graph_readout_policy=native_graph_readout_policy,
        native_dual_skin=native_dual_skin),vision_encoder=vision_encoder)
    activate_native_tessa_v66(model,component_balanced=native_dual_skin)
    if native_residual_readouts:
        activate_native_residual_readouts_v1(model)
    if native_addressed_codec:
        from .experts.axis.native_latent_readout_v181 import activate_native_latent_readout_v181
        activate_native_latent_readout_v181(model)
        model.tessa.material_domain.record_codec.revision=ADDRESS_ANCHORED_REVISION
    return model
