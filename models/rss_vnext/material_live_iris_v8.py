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
from .realsas_camera_basis_policy_v1 import (
    LEGACY_CAMERA_BASIS_V1,NATIVE_CAMERA_BASIS_V1,camera_basis_for_reference_pose_v1,
    require_conditioning_camera_basis_v1)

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
    execution_sha256:str|None=None
    camera_basis_policy:str=LEGACY_CAMERA_BASIS_V1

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
        result=dict(schema=SCHEMA,dataset_manifest_sha256=manifest,source_qualification_key=source_key,
            source_asset_sha256=asset,generation_checkpoint_sha256=self.generation_checkpoint_sha256,
            source_binding_sha256=self.source_binding_sha256,
            original_rgba_sha256=tensor_pin_v1(x),generated_rgba_sha256=tensor_pin_v1(y),
            generated_cameras_sha256=tensor_pin_v1(c),generated_normals_sha256=tensor_pin_v1(n),
            independent_original_and_generated_condition_review=True,
            generated_conditions_are_prior_not_source_truth=True)
        if self.camera_basis_policy==NATIVE_CAMERA_BASIS_V1:
            require_conditioning_camera_basis_v1(c,policy=self.camera_basis_policy)
            result["generated_camera_basis_policy"]=self.camera_basis_policy
        elif self.camera_basis_policy!=LEGACY_CAMERA_BASIS_V1:
            raise ValueError("MATERIAL_LIVE_IRIS_CAMERA_POLICY")
        if self.execution_sha256 is not None:
            if not _pin(self.execution_sha256):raise ValueError("MATERIAL_LIVE_IRIS_EXECUTION_PIN")
            result["execution_sha256"]=self.execution_sha256
        return result


EXECUTION_SCHEMA="BUSTED.RawConditionExecution.v8.1"


def require_raw_condition_execution_v8(condition,*,manifest,source_key,asset,registry):
    """Verify a separately reviewed actual generation execution; no self-admission."""
    from .factory_reference_layer_bank_v1 import digest_json
    from .realsas_scene_conditioning_v1 import native_single_generation_binding_v1
    if type(condition) is not LiveIRISConditionV8 or not _pin(condition.execution_sha256):
        raise ValueError("MATERIAL_LIVE_IRIS_EXECUTION_REQUIRED")
    pin=condition.execution_sha256;key="factory_raw_condition_execution:"+pin
    fields=condition.fields(manifest=manifest,source_key=source_key,asset=asset)
    fields.pop("execution_sha256")
    body=registry.get(key)
    if (not isinstance(body,Mapping) or body.get("schema")!=EXECUTION_SCHEMA
            or digest_json(dict(body))!=pin or body.get("condition_fields")!=fields
            or body.get("optimizer_executed") is not False
            or body.get("training_admission") is not False
            or body.get("native_target_conditioning_used") is not False
            or body.get("original_observation_count")!=1
            or body.get("condition_level")!=0
            or not all(_pin(body.get(k)) for k in (
                "stage_a_checkpoint_sha256","stage_b_checkpoint_sha256","canonical_pose_program_sha256",
                "source_a_receipt_sha256","camera_review_sha256","reference_gate_report_sha256",
                "predicted_canonical_rgba_sha256","stage_b_conditioning_rgb_sha256"))):
        raise ValueError("MATERIAL_LIVE_IRIS_EXECUTION_DRIFT")
    from .reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY
    if condition.camera_basis_policy!=camera_basis_for_reference_pose_v1(
            body.get("reference_pose_policy",LEGACY_REFERENCE_POLICY)):
        raise ValueError("MATERIAL_RAW_CONDITION_CAMERA_POLICY_DRIFT")
    if condition.generation_checkpoint_sha256!=native_single_generation_binding_v1(
            stage_a_checkpoint_sha256=body["stage_a_checkpoint_sha256"],
            stage_b_checkpoint_sha256=body["stage_b_checkpoint_sha256"],
            source_binding_sha256=condition.source_binding_sha256,
            pose_program_sha256=body["canonical_pose_program_sha256"],
            reference_pose_policy=body.get("reference_pose_policy",LEGACY_REFERENCE_POLICY)):
        raise ValueError("MATERIAL_LIVE_IRIS_EXECUTION_GENERATION_DRIFT")
    if registry.get(key+":review")!=dict(schema=EXECUTION_SCHEMA,execution_sha256=pin,
            dataset_manifest_sha256=manifest,source_qualification_key=source_key,source_asset_sha256=asset,
            independent_exact_generation_execution_review=True,
            original_source_and_virtual_camera_frame_reviewed=True):
        raise ValueError("MATERIAL_LIVE_IRIS_EXECUTION_REVIEW_HOLD")
    return dict(body)


def live_iris_native_target_digest_v8(model,*,stationary_token_target=False):
    return frozen_material_stage_state_sha256_v1(model,stationary_token_target=stationary_token_target,
        native_target_only=True)


def require_live_iris_source_v8(condition,*,manifest,source_key,asset,registry):
    if type(condition) is not LiveIRISConditionV8 or not isinstance(registry,Mapping):
        raise ValueError("MATERIAL_LIVE_IRIS_SOURCE_DOMAIN")
    expected=condition.fields(manifest=manifest,source_key=source_key,asset=asset)
    if registry.get(source_key+":live_iris_condition")!=expected:
        raise ValueError("MATERIAL_LIVE_IRIS_SOURCE_HOLD")
    if condition.execution_sha256 is not None:
        require_raw_condition_execution_v8(condition,manifest=manifest,source_key=source_key,asset=asset,registry=registry)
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
        source_binding_sha256=condition.source_binding_sha256,
        **({"conditioning_camera_policy":condition.camera_basis_policy}
           if condition.camera_basis_policy!=LEGACY_CAMERA_BASIS_V1 else {}))
    if (state.observed_rgba is not condition.original_rgba or state.camera_features is not None
        or state.generated_view_count!=6 or state.observed_image_tokens.requires_grad
        or state.query_xyz.requires_grad or state.local_features.requires_grad!=live
        or state.scene_triplanes.requires_grad!=live):
        raise ValueError("MATERIAL_LIVE_IRIS_GRAPH_HOLD")
    return state


FROZEN_DOWNSTREAM_POLICY_V8="RECOMPUTE_FROZEN_IRIS_FROM_REVIEWED_RAW_V8"
LIVE_FLOW_SCHEMA_V8="RSSvNext.ImageConditionedCanonicalRecordLiveFlowSource.v8.1"


def _require_downstream_encoder_frozen_v8(model):
    from .native_material_training_v1 import OBSERVATION_POSE_OWNERS,EDIT_OWNERS
    # Only downstream owners may be training. Do not temporarily toggle
    # modules, mutate requires_grad, or allow FLOW or IRIS to learn here.
    prefixes=OBSERVATION_POSE_OWNERS+EDIT_OWNERS
    if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
            or any(m.training and not any((n+".").startswith(k) for k in prefixes)
                   for n,m in model.named_modules())
            or any(p.requires_grad and not n.startswith(prefixes) for n,p in model.named_parameters())):
        raise ValueError("MATERIAL_DOWNSTREAM_FROZEN_IRIS_MODE")


@torch.no_grad()
def downstream_material_flow_condition_v8(model,teacher,state,manifest,*,sequence,canonical,
        canonical_axis,observation_grid_target,proposal,registry,live_condition=None):
    """Resolve the consumed carrier; keep historic FLOW source authority.

    Live FLOW source rows remain unchanged. The downstream receipt binds
    freshly encoded H and the frozen parent through separate evidence.
    Neither cached state nor a replacement v5 FLOW row is accepted for the
    raw-condition profile. Ordinary frozen FLOW rows retain their ABI.
    """
    from .native_material_training_v1 import material_flow_fields_v1
    from .training_engine import content_fields_sha256
    key=teacher.source_qualification_key
    row=registry.get(key+":material_flow")
    if not isinstance(row,Mapping):
        raise ValueError("MATERIAL_DOWNSTREAM_FLOW_PARENT_HOLD")
    kwargs=dict(proposal=proposal,sequence=sequence,canonical=canonical,
        canonical_axis=canonical_axis,observation_grid_target=observation_grid_target,registry=registry)
    is_live=row.get("schema")==LIVE_FLOW_SCHEMA_V8
    if is_live:
        if state is not None or live_condition is None:
            raise ValueError("MATERIAL_DOWNSTREAM_RAW_CONDITION_REQUIRED")
        _require_downstream_encoder_frozen_v8(model)
        historical=material_flow_fields_v1(model,teacher,None,manifest,live_condition=live_condition,**kwargs)
        if any(row.get(k)!=v for k,v in historical.items()):
            raise ValueError("MATERIAL_DOWNSTREAM_FLOW_PARENT_HOLD")
        state=_encode_condition_v8(model,live_condition,live=False)
        frozen=material_flow_fields_v1(model,teacher,state,manifest,**kwargs)
        frozen.update(schema="RSSvNext.FrozenDownstreamMaterialCondition.v8.1",
            condition_execution_policy=FROZEN_DOWNSTREAM_POLICY_V8,
            historical_live_flow_source_sha256=content_fields_sha256(historical),
            live_condition_source_sha256=historical["live_condition_source_sha256"])
        return state,frozen
    if live_condition is not None or state is None:
        raise ValueError("MATERIAL_DOWNSTREAM_FROZEN_CONDITION_REQUIRED")
    # A native-only stationary receipt is also valid for a frozen FLOW;
    # never infer historical live training from the stationary schema.
    fields=material_flow_fields_v1(model,teacher,state,manifest,**kwargs)
    if any(row.get(k)!=v for k,v in fields.items()):
        raise ValueError("MATERIAL_DOWNSTREAM_FLOW_PARENT_HOLD")
    return state,fields


def downstream_condition_evidence_v8(fields):
    if fields.get("condition_execution_policy")!=FROZEN_DOWNSTREAM_POLICY_V8:
        return {}
    return dict(condition_execution_policy=FROZEN_DOWNSTREAM_POLICY_V8,
        historical_live_flow_source_sha256=fields["historical_live_flow_source_sha256"],
        evaluated_H_sha256=fields["condition_H_sha256"],
        evaluated_triplanes_sha256=fields["condition_triplanes_sha256"])


def require_raw_condition_proposal_join_v8(condition,proposal,*,manifest,source_key,asset,registry):
    """The two generated priors must share the EXACT predicted A image."""
    from .factory_reference_layer_bank_v1 import digest_json
    from .material_record_condition_v1 import MaterialShapeProposalV1
    body=require_raw_condition_execution_v8(condition,manifest=manifest,source_key=source_key,asset=asset,registry=registry)
    if type(proposal) is not MaterialShapeProposalV1:
        raise ValueError("MATERIAL_RAW_PROPOSAL_DOMAIN")
    proposal.validate()
    evidence=registry.get(source_key+":record_proposal_execution")
    execution=evidence.get("execution_fields") if isinstance(evidence,Mapping) else None
    if (not isinstance(execution,Mapping)
            or execution.get("canonical_rgba_sha256")!=body["predicted_canonical_rgba_sha256"]
            or execution.get("canonical_generator_sha256")!=body["stage_a_checkpoint_sha256"]
            or execution.get("proposal_binding")!=proposal.binding_fields()
            or execution.get("upstream_execution_qualified") is not False
            or proposal.source_rgba_sha256!=tensor_pin_v1(condition.original_rgba[:,0])):
        raise ValueError("MATERIAL_RAW_PROPOSAL_CANONICAL_JOIN_HOLD")
    expected=dict(schema="BUSTED.RawConditionProposalExecution.v8.1",
        dataset_manifest_sha256=manifest,source_qualification_key=source_key,source_asset_sha256=asset,
        raw_condition_execution_sha256=condition.execution_sha256,
        execution_fields=dict(execution),execution_sha256=digest_json(dict(execution)),
        independent_exact_trellis_execution_review=True,generated_proposal_is_not_source_truth=True)
    if evidence!=expected:
        raise ValueError("MATERIAL_RAW_PROPOSAL_EXECUTION_REVIEW_HOLD")
    return digest_json(expected)


def require_h_raw_condition_v8(batch,source_row,*,manifest,asset,family,pose,registry,evaluation_only):
    """Join the independently reviewed H ray target to the same raw A/B prior.

    Ray target key need not be the raw actor key. All removal levels consume
    the same full actor condition; target membership never changes B input.
    """
    if not isinstance(source_row,Mapping) or type(evaluation_only) is not bool:
        raise ValueError("MATERIAL_H_RAW_CONDITION_DOMAIN")
    key=source_row.get("raw_condition_source_key")
    pin=source_row.get("raw_condition_execution_sha256")
    if type(key) is not str or not key.strip() or not _pin(pin):
        raise ValueError("MATERIAL_H_RAW_CONDITION_REQUIRED")
    from .reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY,require_checkpoint_reference_policy_v8
    camera_policy=camera_basis_for_reference_pose_v1(source_row.get("reference_pose_policy",LEGACY_REFERENCE_POLICY))
    condition=LiveIRISConditionV8(batch.original_source_rgba,batch.conditioning_rgba,
        batch.conditioning_cameras,batch.conditioning_normals,batch.generating_checkpoint_sha256,
        batch.source_binding_sha256,pin,camera_basis_policy=camera_policy)
    body=require_raw_condition_execution_v8(condition,manifest=manifest,source_key=key,asset=asset,registry=registry)
    require_checkpoint_reference_policy_v8(body,source_row.get("reference_pose_policy",LEGACY_REFERENCE_POLICY))
    if (body.get("canonical_pose_program_sha256")!=pose
            or body.get("source_family_id")!=family
            or body.get("split")!=("heldout" if evaluation_only else "fit")
            or any(body.get(k)!=source_row.get(k) for k in ("stage_a_checkpoint_sha256","stage_b_checkpoint_sha256"))):
        raise ValueError("MATERIAL_H_RAW_CONDITION_ANCESTRY_HOLD")
    # Also replay B's native level-0 view permutation, normal conversion
    # and constant transport alpha, not merely its transported image hash.
    from .realsas_scene_conditioning_v1 import native_stage_b_to_shared_conditioning_v1
    if batch.native_stage_b_bank.camera_basis_policy!=camera_policy:
        raise ValueError("MATERIAL_H_RAW_CONDITION_CAMERA_POLICY_DRIFT")
    expected=native_stage_b_to_shared_conditioning_v1(batch.native_stage_b_bank)
    if any(not torch.equal(a,b) for a,b in zip(expected,
            (condition.generated_rgba,condition.generated_cameras,condition.generated_normals))):
        raise ValueError("MATERIAL_H_RAW_CONDITION_TRANSPORT_DRIFT")
    return pin
