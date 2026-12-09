"""Explicit full actor framing, independent of anatomical scale."""
from collections.abc import Mapping

LEGACY_INPUT_POLICY = "STDGEN_HEIGHT_FIT_WHITE_SQUARE_BILINEAR_CENTER_CROP_V1"
SQUARE_INPUT_POLICY = "BUSTED_FULL_ACTOR_SQUARE_FIT_V8"

def reference_hw_v8(resolution, policy=LEGACY_INPUT_POLICY):
    if type(resolution) is not int or resolution not in (512,768,1024):
        raise ValueError("NATIVE_STAGE_B_REFERENCE_RESOLUTION")
    if policy==LEGACY_INPUT_POLICY:
        return resolution,resolution*9//16
    if policy==SQUARE_INPUT_POLICY:
        return resolution,resolution
    raise ValueError("FACTORY_REFERENCE_FRAMING_POLICY")

def require_reference_framing_v8(policy):
    reference_hw_v8(1024,policy)
    return policy

def stage_b_registry_framing_v8(registry,*,manifest,stage):
    policies={r.get("canonical_input_policy",LEGACY_INPUT_POLICY) for r in registry.values()
        if isinstance(r,Mapping) and r.get("dataset_manifest_sha256")==manifest
        and r.get("stage")==stage and r.get("split") in ("TRAIN","VAL","UNSEEN_TEST")}
    if len(policies)!=1:
        raise ValueError("NATIVE_B_FRAMING_REGISTRY_MIXED_OR_EMPTY")
    return require_reference_framing_v8(next(iter(policies)))

def required_stage_b_levels_v8(registry,*,manifest,stage,authority,policy):
    require_reference_framing_v8(policy)
    if policy==LEGACY_INPUT_POLICY:
        return (0,1,2)
    levels={r.get("semantic_level") for r in registry.values() if isinstance(r,Mapping)
        and r.get("dataset_manifest_sha256")==manifest and r.get("stage")==stage
        and r.get("split")=="TRAIN" and r.get("admission_status")==authority}
    if 0 not in levels or any(type(v) is not int or not 0<=v<3 for v in levels):
        raise ValueError("NATIVE_B_FULL_ACTOR_COVERAGE_REQUIRED")
    return tuple(sorted(levels))

def reference_framing_fields_v8(policy):
    return {"canonical_input_policy":policy} if require_reference_framing_v8(policy)!=LEGACY_INPUT_POLICY else {}

def require_checkpoint_framing_v8(fields,expected):
    policy=require_reference_framing_v8(expected)
    if fields.get("canonical_input_policy",LEGACY_INPUT_POLICY)!=policy:
        raise ValueError("FACTORY_REFERENCE_CHECKPOINT_FRAMING_DRIFT")
    return policy

def require_square_target_v8(tensor,policy):
    require_reference_framing_v8(policy)
    if policy==SQUARE_INPUT_POLICY and tuple(tensor.shape[-2:])!=reference_hw_v8(tensor.shape[-2],policy):
        raise ValueError("FACTORY_REFERENCE_SQUARE_TARGET_REQUIRED")

