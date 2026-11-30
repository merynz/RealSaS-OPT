"""Opt-in Stage C/E base-color phase policy, no admission issuance.

Keep the shared carrier and existing objectives intact. Freeze this policy
before optimizer construction; do not activate a head in a live optimizer.
"""
from __future__ import annotations
from collections.abc import Mapping
from hashlib import sha256
import json
import math
from types import MappingProxyType
import torch
from .surface_base_color_supervision_v1 import (
    SCHEMA,BaseColorBindingV1,NativeBaseColorTargetV1,
    SurfaceBaseColorProjectionV1,assert_base_color_optimizer_owner_v1,
    surface_base_color_loss_v1,
)

PREFIX="graphics_base_color."

def need(ok,reason):
    if not ok:raise ValueError("RSS_BASE_COLOR_PHASE_"+reason)

def sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)

class BaseColorPhaseV1:
    def __init__(self,*,stage,manifest_sha256,weight=0.,registry=None):
        need(stage in ("C_SLRM","E_STRUCTURAL") and sha(manifest_sha256),"IDENTITY")
        need(type(weight) in (float,int) and math.isfinite(weight) and weight>=0,"WEIGHT")
        snapshot={str(k):dict(v) for k,v in (registry or {}).items()}
        need(bool(snapshot)==(weight>0),"REGISTRY_POLICY")
        for key,row in snapshot.items():
            need(bool(key) and row.get("schema")==SCHEMA
                 and row.get("admission_status")=="QUALIFIED_NATIVE_BASE_COLOR"
                 and row.get("stage")==stage and row.get("dataset_manifest_sha256")==manifest_sha256
                 and row.get("teacher_role")=="LOSS_ONLY"
                 and all(sha(row.get(k)) for k in ("source_asset_sha256","native_receipt_sha256",
                     "frame_qualification_sha256","address_qualification_sha256","rights_qualification_sha256",
                     "observation_binding_sha256","generation_checkpoint_sha256")),"REGISTRY_ROW")
        self.stage=stage;self.manifest_sha256=manifest_sha256;self.weight=float(weight)
        self.registry=MappingProxyType({k:MappingProxyType(v) for k,v in snapshot.items()})
        self.policy_sha256=sha256(json.dumps(dict(stage=stage,manifest_sha256=manifest_sha256,
            weight=self.weight,registry=snapshot),sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

    @property
    def enabled(self):return self.weight>0

    def assert_optimizer(self,model,optimizer):
        head=getattr(model,"graphics_base_color",None)
        if self.enabled:
            need(getattr(model.cfg,"surface_base_color_enabled",False) is True,"CONFIG_REQUIRED")
            assert_base_color_optimizer_owner_v1(head,optimizer)
            need(any(p.requires_grad for p in model.iris.parameters()),"SHARED_H_OWNER")
        elif head is not None:
            owned={id(p) for group in optimizer.param_groups for p in group["params"]}
            need(not any(p.requires_grad or id(p) in owned for p in head.parameters()),"DISABLED_OWNER")

    def loss(self,*,model,scene_triplanes,target,binding,admission_key,
             source_asset_sha256,scope,native_receipt_sha256,
             observation_binding_sha256,generation_checkpoint_sha256):
        if not self.enabled:
            need(target is None and binding is None and not admission_key,"UNEXPECTED_TARGET")
            return None,0
        # Optional per-asset coverage: no teacher is not a zero-color label.
        if target is None:
            need(binding is None and not admission_key,"MISSING_TARGET")
            return None,0
        need(type(target) is NativeBaseColorTargetV1 and type(binding) is BaseColorBindingV1,"TARGET_TYPE")
        expected=dict(stage=self.stage,dataset_manifest_sha256=self.manifest_sha256,
            source_asset_sha256=source_asset_sha256,scope=scope,native_receipt_sha256=native_receipt_sha256,
            observation_binding_sha256=observation_binding_sha256,generation_checkpoint_sha256=generation_checkpoint_sha256)
        need(type(scope) is str and bool(scope) and all(sha(v) for k,v in expected.items() if k.endswith("_sha256"))
             and all(binding.fields().get(k)==v for k,v in expected.items()),"LIVE_BATCH_IDENTITY")
        loss,count=surface_base_color_loss_v1(iris=model.iris,scene_triplanes=scene_triplanes,
            projection=model.graphics_base_color,target=target,binding=binding,
            admission_key=admission_key,receipt_registry=self.registry,weight=self.weight)
        need(loss is not None and count>0,"EMPTY_ADMITTED_TARGET")
        return loss,count

    def assert_backward(self,model,active):
        head=getattr(model,"graphics_base_color",None)
        if head is None:
            need(not active,"HEAD_MISSING");return
        grads=[p.grad for p in head.parameters()]
        if active:
            need(self.enabled and all(g is not None and not g.is_sparse and bool(torch.isfinite(g).all()) for g in grads),"GRADIENT_MISSING_OR_NONFINITE")
        else:
            need(all(g is None for g in grads),"UNEXPECTED_GRADIENT")
