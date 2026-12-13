"""Persistent staged native TESSA learning policy, based on V65/R2.

The codec/pointer are the actual V66 owners. Geometry first, then a frozen
decoded bank for pointer training. This is a capacity-fit objective, not a
production registry admission or a substitute for coupled learning.
"""
from dataclasses import dataclass
import math
import torch
from .material_record_refinement_v66 import (
    NativeRefinedMaterialRecordCodecV66, GEOMETRY_LR, LOCAL_WEIGHT,
)
from .material_hybrid_pair_pointer_v1 import MaterialHybridPairPointerV1

@dataclass(frozen=True)
class NativeTessaLearningPolicyV66:
    revision: str = "V66_GEOMETRY_FIRST_R2_RETAINED"
    geometry_fresh_lr: float = GEOMETRY_LR
    geometry_continuation_lr: float = 3e-4
    pointer_continuation_lr: float = 1e-3
    pointer_floor_ratio: float = .1
    geometry_steps: int = 384
    pointer_steps: int = 384
    clip: float = 1.
    weight_decay: float = .01

    def validate(self):
        if self.revision!="V66_GEOMETRY_FIRST_R2_RETAINED" or any(
            not math.isfinite(x) or x<=0 for x in (
                self.geometry_fresh_lr,self.geometry_continuation_lr,
                self.pointer_continuation_lr,self.pointer_floor_ratio,self.clip,
                self.weight_decay)) or not 0<self.pointer_floor_ratio<=1:
            raise ValueError("V66_LEARNING_POLICY")
        if any(type(x) is not int or x<1 for x in (self.geometry_steps,self.pointer_steps)):
            raise ValueError("V66_LEARNING_STEP_BUDGET")

def geometry_objective_v66(codec,vertices,features,targets):
    if type(codec) is not NativeRefinedMaterialRecordCodecV66:
        raise ValueError("V66_GEOMETRY_OWNER")
    opened=codec.open(codec.encode(vertices.detach(),features.detach(),targets))
    terms=codec.native_loss(opened,vertices,targets)
    loss=100*terms["position"]+terms["count"]+LOCAL_WEIGHT*terms["record_local_geometry"]
    return opened,loss,terms

def pointer_objective_v66(pointer,realized,targets,*,bank):
    if type(pointer) is not MaterialHybridPairPointerV1:
        raise ValueError("V66_POINTER_OWNER")
    if any(t.requires_grad for t in (realized.xyz,realized.features,realized.record_features)):
        raise ValueError("V66_POINTER_BANK_MUST_BE_FROZEN")
    terms=pointer.native_loss(realized,targets,bank=bank)
    return sum(terms.values()),terms

def make_optimizer_v66(module,*,lr,policy):
    policy.validate()
    if type(module) not in (NativeRefinedMaterialRecordCodecV66,MaterialHybridPairPointerV1):
        raise ValueError("V66_OPTIMIZER_OWNER")
    return torch.optim.AdamW(module.parameters(),lr=lr,betas=(.9,.999),eps=1e-8,
        weight_decay=policy.weight_decay,foreach=False,fused=False)

def pointer_rate_v66(policy,step):
    if not 0<=step<policy.pointer_steps:
        raise ValueError("V66_POINTER_STEP")
    r=policy.pointer_floor_ratio
    return policy.pointer_continuation_lr*(r+(1-r)*(1+math.cos(math.pi*step/policy.pointer_steps))/2)

def optimizer_step_v66(module,optimizer,loss,*,policy,measure=False):
    if loss.ndim!=0 or not bool(torch.isfinite(loss)):
        raise ValueError("V66_NONFINITE_LOSS")
    pp=list(module.parameters())
    optimizer.zero_grad(set_to_none=True);loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(pp,policy.clip,error_if_nonfinite=True)
    old=[p.detach().clone() for p in pp] if measure else None
    optimizer.step()
    if not all(bool(torch.isfinite(p).all()) for p in pp):
        raise ValueError("V66_NONFINITE_UPDATE")
    report={"preclip_gradient_norm":float(norm)}
    if old is not None:
        with torch.no_grad():
            d=sum(float((p-q).double().square().sum()) for p,q in zip(pp,old))
            b=sum(float(q.double().square().sum()) for q in old)
        report["relative_parameter_update"]=math.sqrt(d/max(b,1e-30))
    return report
