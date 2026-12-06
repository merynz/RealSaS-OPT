"""Checkpoint-bound execution of the four existing E05 evaluators.

A dedicated model is loaded from the exact saved session. The evaluation
plan pins all requested actor identities and input policies before training.
An independently reviewed family split is still required; this checks the
executed native session, not pretraining data leakage in frozen IRIS/A/B.
No optimizer, registry writer, admission, or automatic handoff.
"""
from collections.abc import Mapping
from dataclasses import dataclass,asdict
from pathlib import Path
import torch
from models.rss_vnext.training_engine import architecture_digest,source_surface_tensor_sha256
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.native_material_training_v1 import (
    NATIVE_STAGE,TOKEN_STAGE,FLOW_STAGE,OBSERVATION_POSE_STAGE,record_proposal_binding_fields_v1)
from .native_factory_training_session_v8 import SCHEMA as SESSION_SCHEMA,_pin,_digest,_file_sha,_finite
from .native_factory_phase_transition_v8 import NativePhaseGatePolicyV8,METRICS,evaluate_native_phase_gate_v8
from .native_factory_actor_v1 import bind_factory_native_reconstruction_v1
from .native_factory_native_evaluator_v8 import evaluate_native_reconstruction_v8
from .native_factory_token_evaluator_v8 import evaluate_native_token_transfer_v8
from .native_factory_flow_evaluator_v8 import evaluate_native_flow_generation_v8
from .native_factory_observation_evaluator_v8 import evaluate_native_observation_generation_v8

SCHEMA="BUSTED.NativePhaseExecution.v8.1"


def evaluator_implementation_sha256_v8():
    # Narrow direct implementation pin; the external release review still
    # verifies the full transitive model/dependency revision and environment.
    root=Path(__file__).resolve().parent
    files=("native_factory_phase_execution_v8.py","native_factory_phase_transition_v8.py",
           "native_factory_native_evaluator_v8.py","native_factory_token_evaluator_v8.py",
           "native_factory_flow_evaluator_v8.py","native_factory_observation_evaluator_v8.py",
           "native_factory_live_h_retention_v8.py","native_factory_reference_evaluator_v8.py")
    return _digest({n:_file_sha(root/n) for n in files})


@dataclass(frozen=True)
class NativePhaseEvaluationPlanV8:
    gate: NativePhaseGatePolicyV8
    manifest_sha256: str
    # (actor id, source key, raw asset SHA, Factory candidate SHA, input SHA)
    actors: tuple[tuple[str,str,str,str,str],...]
    live_iris: bool=False
    retention_plan_sha256: str|None=None
    frozen_iris_from_raw: bool=False

    def fields(self):
        if type(self.gate) is not NativePhaseGatePolicyV8 or not _pin(self.manifest_sha256):
            raise ValueError("NATIVE_PHASE_EXECUTION_PLAN_DOMAIN")
        gf=self.gate.fields()
        expected={r[0] for r in self.gate.actors}
        if type(self.actors) is not tuple or len(self.actors)!=len(expected):
            raise ValueError("NATIVE_PHASE_EXECUTION_PLAN_ACTORS")
        seen=set();keys=set();assets=set()
        for r in self.actors:
            if (type(r) is not tuple or len(r)!=5 or r[0] not in expected
                    or r[0] in seen or type(r[1]) is not str or not r[1].strip()
                    or r[1] in keys or r[2] in assets or not all(_pin(v) for v in r[2:])):
                raise ValueError("NATIVE_PHASE_EXECUTION_PLAN_ACTORS")
            seen.add(r[0]);keys.add(r[1]);assets.add(r[2])
        if (type(self.live_iris) is not bool or (self.live_iris and self.gate.source_stage!=FLOW_STAGE)
                or type(self.frozen_iris_from_raw) is not bool
                or (self.frozen_iris_from_raw and (self.live_iris or self.gate.source_stage!=OBSERVATION_POSE_STAGE))):
            raise ValueError("NATIVE_PHASE_EXECUTION_LIVE_IRIS_PLAN")
        result=dict(schema=SCHEMA,manifest_sha256=self.manifest_sha256,
            gate_policy_sha256=self.gate.digest(),actors=sorted(self.actors))
        if self.live_iris:
            if not _pin(self.retention_plan_sha256):raise ValueError("NATIVE_PHASE_LIVE_H_RETENTION_PLAN_REQUIRED")
            result.update(condition_execution_policy="FRESH_IRIS_PER_FORWARD_V8",
                retention_plan_sha256=self.retention_plan_sha256)
        elif self.retention_plan_sha256 is not None:
            raise ValueError("NATIVE_PHASE_FOREIGN_RETENTION_PLAN")
        if self.frozen_iris_from_raw:
            from models.rss_vnext.material_live_iris_v8 import FROZEN_DOWNSTREAM_POLICY_V8
            result["condition_execution_policy"]=FROZEN_DOWNSTREAM_POLICY_V8
        return result

    def digest(self):return _digest(self.fields())


def evaluation_input_fields_v8(stage,inputs,*,live_iris=False,frozen_iris_from_raw=False,manifest=None,source_key=None,asset=None):
    """Bind non-checkpoint-dependent evaluation inputs before training.
    State/proposal are frozen upstream bytes, not regenerated to pick a
    favorable evaluation. Native teacher and canonical bytes are bound
    separately by the exact Factory candidate and external receipts.
    """
    if (not isinstance(inputs,Mapping) or type(live_iris) is not bool
            or (live_iris and stage!=FLOW_STAGE)
            or type(frozen_iris_from_raw) is not bool
            or (frozen_iris_from_raw and (live_iris or stage!=OBSERVATION_POSE_STAGE))):
        raise ValueError("NATIVE_PHASE_EXECUTION_INPUTS")
    if stage in (NATIVE_STAGE,TOKEN_STAGE):
        if set(inputs)!={"max_replay_faces","max_steps_per_owner","probe_seed"}:
            raise ValueError("NATIVE_PHASE_EXECUTION_INPUTS")
        if any(type(v) is not int or v<(0 if k=="probe_seed" else 1) for k,v in inputs.items()):
            raise ValueError("NATIVE_PHASE_EXECUTION_INPUTS")
        return dict(inputs)
    common={"live_condition" if live_iris or frozen_iris_from_raw else "state","proposal","observation_grid_target","policy"}
    extra=({"source_poses","source_mask","probes","aux_min_probability"} if stage==FLOW_STAGE
           else {"targets","selected_roles","role_evidence_sha256"} if stage==OBSERVATION_POSE_STAGE else set())
    if not extra or set(inputs)!=common|extra:
        raise ValueError("NATIVE_PHASE_EXECUTION_INPUTS")
    fields=dict(policy=inputs["policy"].binding_fields(),
        observation_grid_target_sha256=inputs["observation_grid_target"].sha256())
    if live_iris or frozen_iris_from_raw:
        from models.rss_vnext.material_live_iris_v8 import LiveIRISConditionV8,FROZEN_DOWNSTREAM_POLICY_V8
        from models.rss_vnext.native_material_training_v1 import record_proposal_source_fields_v1
        raw=inputs["live_condition"]
        if type(raw) is not LiveIRISConditionV8:
            raise ValueError("NATIVE_PHASE_EXECUTION_LIVE_CONDITION_DOMAIN")
        fields.update(condition_execution_policy=("FRESH_IRIS_PER_FORWARD_V8" if live_iris else FROZEN_DOWNSTREAM_POLICY_V8),
            live_condition=raw.fields(manifest=manifest,source_key=source_key,asset=asset),
            proposal=record_proposal_source_fields_v1(raw.original_rgba,inputs["proposal"]))
    else:
        state=inputs["state"]
        # Frozen profile pins every carrier actually consumed.
        fields.update(proposal=record_proposal_binding_fields_v1(state,inputs["proposal"]),
            state={n:source_surface_tensor_sha256(getattr(state,n)) for n in (
                "observed_rgba","observed_image_tokens","local_features","query_xyz","scene_triplanes")},
            camera_sha256=None if state.camera_features is None else source_surface_tensor_sha256(state.camera_features),
            generated_view_count=state.generated_view_count,
            scene_conditioning_authority=state.scene_conditioning_authority,
            generating_checkpoint_sha256=state.generating_checkpoint_sha256)
    if stage==FLOW_STAGE:
        fields.update(source_poses_sha256=tensor_sha256_v1(inputs["source_poses"]),
            source_mask_sha256=tensor_sha256_v1(inputs["source_mask"]),
            probes=[dict(kind=type(p).__name__,**asdict(p)) for p in inputs["probes"]],
            aux_min_probability=inputs["aux_min_probability"])
    else:
        fields.update(targets=inputs["targets"].binding_fields(),
            selected_roles=list(inputs["selected_roles"]),role_evidence_sha256=inputs["role_evidence_sha256"])
    return fields


def _check_split(plan,identity,cursor):
    if (identity.get("phase_evaluation_plan_sha256")!=plan.digest()
            or identity.get("phase_gate_policy_sha256")!=plan.gate.digest()
            or identity.get("condition_execution_policy")!=plan.fields().get("condition_execution_policy")
            or identity.get("retention_plan_sha256")!=plan.retention_plan_sha256):
        raise ValueError("NATIVE_PHASE_EXECUTION_PLAN_CHECKPOINT_DRIFT")
    rows=identity.get("training_source_addresses")
    if type(rows) is not tuple or len(rows)!=identity["steps"]:
        raise ValueError("NATIVE_PHASE_EXECUTION_TRAINING_ADDRESS_HOLD")
    splits={a:(family,split) for a,family,split,_ in plan.gate.actors}
    held=[r for r in plan.actors if splits[r[0]][1]=="heldout"]
    held_keys={r[1] for r in held};held_assets={r[2] for r in held}
    held_families={splits[r[0]][0] for r in held}
    if any(k in held_keys or asset in held_assets or family in held_families for k,asset,family in rows):
        raise ValueError("NATIVE_PHASE_EXECUTION_TRAINING_SPLIT_LEAKAGE")
    # Fit means actually consumed by the executed prefix, not merely
    # listed somewhere in the unused remainder of the schedule.
    fit={(r[1],r[2],splits[r[0]][0]) for r in plan.actors if splits[r[0]][1]=="fit"}
    if not fit<=set(rows[:cursor]):
        raise ValueError("NATIVE_PHASE_EXECUTION_FIT_PREFIX_HOLD")


def _check_checkpoint(model,path,expected_sha256,plan):
    if not _pin(expected_sha256) or _file_sha(path)!=expected_sha256:
        raise ValueError("NATIVE_PHASE_EXECUTION_CHECKPOINT_SHA")
    payload=torch.load(path,map_location="cpu",weights_only=True)
    ident=payload.get("identity") if isinstance(payload,dict) else None
    if (not isinstance(ident,dict) or ident.get("schema")!=SESSION_SCHEMA
            or ident.get("stage")!=plan.gate.source_stage
            or ident.get("manifest_sha256")!=plan.manifest_sha256
            or ident.get("architecture_sha256")!=architecture_digest(model.cfg)):
        raise ValueError("NATIVE_PHASE_EXECUTION_CHECKPOINT_IDENTITY")
    cursor=payload.get("cursor");steps=ident.get("steps");group=ident.get("actors_per_step",1)
    if (type(cursor) is not int or type(steps) is not int or not 1<=cursor<=steps
            or type(group) is not int or group<1 or (cursor!=steps and cursor%group)
            or payload.get("optimizer_steps")!=(cursor+group-1)//group):
        raise ValueError("NATIVE_PHASE_EXECUTION_CHECKPOINT_CLOCK")
    _check_split(plan,ident,cursor)
    state=payload.get("model");current=model.state_dict()
    if (type(state) is not dict or set(state)!=set(current)
            or any(not isinstance(v,torch.Tensor) or v.shape!=current[k].shape
                or v.dtype!=current[k].dtype or not _finite(v) for k,v in state.items())):
        raise ValueError("NATIVE_PHASE_EXECUTION_MODEL_ABI")
    model.load_state_dict(state,strict=True)
    if _file_sha(path)!=expected_sha256:
        raise ValueError("NATIVE_PHASE_EXECUTION_CHECKPOINT_DRIFT")
    return ident,cursor


def _model_versions(model):
    # Detect ordinary in-place changes between invocations; full tensor
    # digest before/after the run additionally covers storage mutations.
    return tuple((n,id(t),t._version) for n,t in (*model.named_parameters(),*model.named_buffers()))


def _model_sha(model):
    return _digest({n:source_surface_tensor_sha256(t) for n,t in model.state_dict().items()})


@torch.no_grad()
def execute_native_phase_evaluation_v8(*,model,checkpoint_path,checkpoint_sha256,plan,actors,review_registry):
    """Caller supplies a dedicated evaluation model, NOT the live trainer.
    Each actor invocation is streamed; missing invocations remain unmeasured.
    Unexpected exceptions abort the run, never silently become PASS.
    """
    if (type(plan) is not NativePhaseEvaluationPlanV8
            or plan.gate.evaluator_sha256!=evaluator_implementation_sha256_v8()
            or any(m.training for m in model.modules())
            or any(p.requires_grad for p in model.parameters())):
        raise ValueError("NATIVE_PHASE_EXECUTION_FROZEN_MODEL_OR_EVALUATOR")
    fields=plan.fields();pin=plan.digest()
    expected={r[0]:r for r in plan.actors}
    split={a:(family,s) for a,family,s,_ in plan.gate.actors}
    if review_registry.get("native_phase_execution_plan:"+pin)!=dict(
            schema=SCHEMA,plan_sha256=pin,dataset_manifest_sha256=plan.manifest_sha256,
            independent_split_and_inputs_review=True):
        raise ValueError("NATIVE_PHASE_EXECUTION_PLAN_REVIEW_HOLD")
    identity,cursor=_check_checkpoint(model,checkpoint_path,checkpoint_sha256,plan)
    state_sha=_model_sha(model);versions=_model_versions(model)
    evaluators={NATIVE_STAGE:evaluate_native_reconstruction_v8,TOKEN_STAGE:evaluate_native_token_transfer_v8,
        FLOW_STAGE:evaluate_native_flow_generation_v8,OBSERVATION_POSE_STAGE:evaluate_native_observation_generation_v8}
    stage=plan.gate.source_stage
    details={};rows=[]
    for invocation in actors:
        if (not isinstance(invocation,Mapping) or set(invocation)!={"actor_id","candidate","registry","inputs"}):
            raise ValueError("NATIVE_PHASE_EXECUTION_ACTOR_FIELDS")
        a=invocation["actor_id"]
        if a not in expected or a in details:
            raise ValueError("NATIVE_PHASE_EXECUTION_ACTOR_ADDRESS")
        _,key,asset,candidate_sha,input_sha=expected[a]
        family,s=split[a]
        candidate=invocation["candidate"];registry=invocation["registry"];inputs=invocation["inputs"]
        if (candidate.get("candidate_sha256")!=candidate_sha
                or candidate["identity"].get("source_qualification_key")!=key
                or candidate["identity"].get("source_asset_sha256")!=asset
                or _digest(evaluation_input_fields_v8(stage,inputs,live_iris=plan.live_iris,
                    frozen_iris_from_raw=plan.frozen_iris_from_raw,manifest=plan.manifest_sha256,source_key=key,asset=asset))!=input_sha):
            raise ValueError("NATIVE_PHASE_EXECUTION_ACTOR_INPUT_DRIFT")
        if registry.get(key+":phase_source_split")!=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",
                dataset_manifest_sha256=plan.manifest_sha256,source_qualification_key=key,
                source_asset_sha256=asset,source_family_id=family,split=s,independent_source_family_review=True):
            raise ValueError("NATIVE_PHASE_EXECUTION_SOURCE_SPLIT_HOLD")
        # Match independently reviewed F00 VAL source purpose to the
        # predeclared phase family. UNSEEN_TEST is never phase selection.
        ident=candidate["identity"]
        if s=="heldout":
            if (ident.get("raw_source_split")!="VAL"
                    or ident.get("raw_source_use")!="PHASE_EVALUATION_ONLY"
                    or ident.get("raw_source_family_key")!=family
                    or not _pin(ident.get("raw_source_candidate_sha256"))):
                raise ValueError("NATIVE_PHASE_EXECUTION_HELDOUT_VAL_SOURCE_REQUIRED")
        elif "raw_source_split" in ident and (ident["raw_source_split"]!="TRAIN"
                or ident.get("raw_source_family_key")!=family):
            raise ValueError("NATIVE_PHASE_EXECUTION_FIT_SOURCE_DRIFT")
        # Existing Factory candidate/teacher binder, with explicit frozen
        # evaluation purpose, not an alternate numeric teacher.
        base=bind_factory_native_reconstruction_v1(model=model,candidate=candidate,
            manifest=plan.manifest_sha256,registry=registry,evaluation=True)
        base={k:base[k] for k in ("teacher","sequence","manifest","registry","canonical","canonical_axis")}
        if _model_versions(model)!=versions:raise ValueError("NATIVE_PHASE_EXECUTION_MODEL_MUTATION")
        if plan.live_iris or plan.frozen_iris_from_raw:
            from models.rss_vnext.material_live_iris_v8 import require_raw_condition_execution_v8
            require_raw_condition_execution_v8(inputs["live_condition"],manifest=plan.manifest_sha256,
                source_key=key,asset=asset,registry=registry)
        result=evaluators[stage](model=model,**base,**inputs)
        if (_model_versions(model)!=versions or any(m.training for m in model.modules())
                or result.get("training_admission") is not False
                or result.get("source_qualification_key")!=key
                or ((plan.live_iris or plan.frozen_iris_from_raw) and (
                    result.get("condition_execution_policy")!=fields["condition_execution_policy"]
                    or not all(_pin(result.get(k)) for k in ("evaluated_H_sha256","evaluated_triplanes_sha256"))))
                or set(result.get("measurements",{}))!=set(METRICS[stage])):
            raise ValueError("NATIVE_PHASE_EXECUTION_MEASUREMENT_DOMAIN")
        detail=dict(actor_id=a,source_key=key,source_family_id=family,split=s,
            candidate_sha256=candidate_sha,input_sha256=input_sha,checkpoint_sha256=checkpoint_sha256,
            evaluation=result)
        details[a]=detail
        rows.append(dict(actor_id=a,measurements=result["measurements"],evidence_sha256=_digest(detail)))
        del base,invocation,candidate,registry,inputs
    if _model_sha(model)!=state_sha or _file_sha(checkpoint_path)!=checkpoint_sha256:
        raise ValueError("NATIVE_PHASE_EXECUTION_MODEL_OR_FILE_MUTATION")
    rows.sort(key=lambda r:r["actor_id"])
    gate=evaluate_native_phase_gate_v8(plan.gate,source_checkpoint_sha256=checkpoint_sha256,
        manifest_sha256=plan.manifest_sha256,rows=rows)
    report=dict(schema=SCHEMA,plan_sha256=pin,source_checkpoint_sha256=checkpoint_sha256,
        checkpoint_identity_sha256=_digest(identity),source_actor_cursor=cursor,
        loaded_model_sha256=state_sha,evaluator_sha256=plan.gate.evaluator_sha256,
        measurement_rows_sha256=_digest(rows),missing_actor_ids=sorted(set(expected)-set(details)),
        phase_gate_report_sha256=_digest(gate),training_admission=False,
        optimizer_step_performed=False,external_evaluation_review_required=True)
    if "condition_execution_policy" in fields:report["condition_execution_policy"]=fields["condition_execution_policy"]
    return dict(report=report,rows=rows,actor_details=details,phase_gate=gate)


def verify_phase_execution_v8(execution,*,policy,identity,rows,checkpoint_sha256,registry):
    """Consumer in weights-only handoff. External execution review pins
    this exact report in addition to existing independent phase gate review.
    """
    if not isinstance(execution,Mapping) or not isinstance(execution.get("report"),dict):
        raise ValueError("NATIVE_PHASE_EXECUTION_REQUIRED")
    report=execution["report"];pin=_digest(report)
    if (report.get("schema")!=SCHEMA or report.get("plan_sha256")!=identity.get("phase_evaluation_plan_sha256")
        or report.get("source_checkpoint_sha256")!=checkpoint_sha256
        or report.get("checkpoint_identity_sha256")!=_digest(identity)
        or report.get("evaluator_sha256")!=policy.evaluator_sha256
        or report.get("measurement_rows_sha256")!=_digest(sorted(rows,key=lambda r:r["actor_id"]))
        or report.get("training_admission") is not False
        or report.get("condition_execution_policy")!=identity.get("condition_execution_policy")):
        raise ValueError("NATIVE_PHASE_EXECUTION_REPORT_DRIFT")
    if registry.get("native_phase_execution:"+pin)!=dict(schema=SCHEMA,report_sha256=pin,
            independent_execution_and_release_review=True,source_checkpoint_sha256=checkpoint_sha256):
        raise ValueError("NATIVE_PHASE_EXECUTION_EXTERNAL_REVIEW_HOLD")
    return pin
