"""V8 live IRIS input/recompute seam, not an alternate H or trainer.

Static observation evidence is externally reviewed once; H is a current
model output and cannot be admitted as immutable source evidence. This
module does not mint a stationary target receipt or training admission.
"""
from dataclasses import dataclass
from collections.abc import Mapping
import torch
from .material_record_condition_v1 import tensor_pin_v1
from .native_material_training_v1 import frozen_material_stage_state_sha256_v1

SCHEMA="RSSvNext.LiveIRISConditionSource.v8.1"
IRIS_OWNERS=("iris.",)
FLOW_OWNERS=("tessa.material_domain.flow.",)


def _pin(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


@dataclass(frozen=True)
class LiveIRISConditionV8:
    original_rgba:torch.Tensor
    generated_rgba:torch.Tensor
    generated_cameras:torch.Tensor
    generated_normals:torch.Tensor
    generation_checkpoint_sha256:str
    source_binding_sha256:str

    def fields(self,*,manifest,source_key,asset):
        x=self.original_rgba;y=self.generated_rgba;c=self.generated_cameras;n=self.generated_normals
        if (not all(_pin(v) for v in (manifest,asset,self.generation_checkpoint_sha256,self.source_binding_sha256))
                or type(source_key) is not str or not source_key.strip()
                or not all(isinstance(v,torch.Tensor) for v in (x,y,c,n))
                or x.ndim!=5 or x.shape[:3]!=(1,1,4)
                or y.ndim!=5 or y.shape[:3]!=(1,6,4)
                or c.shape!=(1,6,13) or n.shape!=(1,6,3,*y.shape[-2:])
                or any(v.requires_grad or not v.is_floating_point() or v.device!=x.device
                       or not bool(torch.isfinite(v).all()) for v in (x,y,c,n))
                or not all(bool(((v>=0)&(v<=1)).all()) for v in (x,y))
                or not bool(((n>=-1.0001)&(n<=1.0001)).all())):
            raise ValueError("MATERIAL_LIVE_IRIS_INPUT_DOMAIN")
        return dict(schema=SCHEMA,dataset_manifest_sha256=manifest,source_qualification_key=source_key,
            source_asset_sha256=asset,generation_checkpoint_sha256=self.generation_checkpoint_sha256,
            source_binding_sha256=self.source_binding_sha256,
            original_rgba_sha256=tensor_pin_v1(x),generated_rgba_sha256=tensor_pin_v1(y),
            generated_cameras_sha256=tensor_pin_v1(c),generated_normals_sha256=tensor_pin_v1(n),
            independent_original_and_generated_condition_review=True,
            generated_conditions_are_prior_not_source_truth=True)


def live_iris_native_target_digest_v8(model,*,stationary_token_target=False):
    return frozen_material_stage_state_sha256_v1(model,stationary_token_target=stationary_token_target,
        native_target_only=True)


def require_live_iris_source_v8(condition,*,manifest,source_key,asset,registry):
    if type(condition) is not LiveIRISConditionV8 or not isinstance(registry,Mapping):
        raise ValueError("MATERIAL_LIVE_IRIS_SOURCE_DOMAIN")
    expected=condition.fields(manifest=manifest,source_key=source_key,asset=asset)
    if registry.get(source_key+":live_iris_condition")!=expected:
        raise ValueError("MATERIAL_LIVE_IRIS_SOURCE_HOLD")
    return expected


def encode_live_iris_condition_v8(model,condition,*,manifest,source_key,asset,registry):
    if (type(condition) is not LiveIRISConditionV8 or not isinstance(registry,Mapping)
            or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or not torch.is_grad_enabled() or model.training
            or not model.iris.training or not model.tessa.material_domain.flow.training):
        raise ValueError("MATERIAL_LIVE_IRIS_MODE")
    owners=tuple(n for n,p in model.named_parameters() if p.requires_grad)
    if (any(not n.startswith(IRIS_OWNERS+FLOW_OWNERS) for n in owners)
            or not all(any(n.startswith(k) for n in owners) for k in IRIS_OWNERS+FLOW_OWNERS)):
        raise ValueError("MATERIAL_LIVE_IRIS_OWNERS")
    require_live_iris_source_v8(condition,manifest=manifest,source_key=source_key,asset=asset,registry=registry)
    return _encode_condition_v8(model,condition,live=True)


@torch.no_grad()
def encode_frozen_iris_condition_v8(model,condition,*,manifest,source_key,asset,registry):
    """Recompute the current loaded checkpoint's H, never consume cached H."""
    if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or any(m.training for m in model.modules())
            or any(p.requires_grad for p in model.parameters())):
        raise ValueError("MATERIAL_FROZEN_IRIS_EVAL_MODE")
    require_live_iris_source_v8(condition,manifest=manifest,source_key=source_key,asset=asset,registry=registry)
    return _encode_condition_v8(model,condition,live=False)


def _encode_condition_v8(model,condition,*,live):
    # Same product encoder for training and evaluation; no native input.
    state=model.encode_generated_multiview(condition.original_rgba,None,
        generated_rgba=condition.generated_rgba,generated_cameras=condition.generated_cameras,
        generated_normals=condition.generated_normals,generation_checkpoint_sha256=condition.generation_checkpoint_sha256,
        source_binding_sha256=condition.source_binding_sha256)
    if (state.observed_rgba is not condition.original_rgba or state.camera_features is not None
        or state.generated_view_count!=6 or state.observed_image_tokens.requires_grad
        or state.query_xyz.requires_grad or state.local_features.requires_grad!=live
        or state.scene_triplanes.requires_grad!=live):
        raise ValueError("MATERIAL_LIVE_IRIS_GRAPH_HOLD")
    return state
