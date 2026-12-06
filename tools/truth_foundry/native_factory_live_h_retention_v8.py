"""Paired H retention on the exact pre-FLOW TOKEN and live FLOW checkpoints.

Use the existing reviewed V8 H ray renderer on identical VAL render rows.
No optimizer, native-to-image correspondence or new H representation.
A pre-fit plan fixes per-metric absolute and degradation limits and per-stratum
actor coverage. The actual native FLOW phase gate is still independently required.
"""
from collections.abc import Mapping
import math
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.training_engine import source_surface_tensor_sha256
from models.rss_vnext.native_material_training_v1 import FLOW_STAGE,TOKEN_STAGE
from models.rss_vnext.realsas_slrm_training_driver_v1 import RealSaSSLRMTrainerV1,V8_SHARED_H_PROFILE
from .native_factory_training_session_v8 import SCHEMA as SESSION_SCHEMA,_pin,_file_sha,_finite
from .native_factory_reference_evaluator_v8 import h_ray_metrics_v8,_heldout_source
from .native_factory_reference_gate_v8 import PROFILES,_metrics

PLAN="BUSTED.LiveHRetentionPlan.v8.1"
REPORT="BUSTED.LiveHRetentionReport.v8.1"
DIRECTIONS=PROFILES["H"][1]
PROFILE="FRESH_IRIS_PER_FORWARD_V8"


def _fraction(v,*,positive=False):
    return type(v) in (float,int) and math.isfinite(v) and 0<=v<=1 and (not positive or v>0)


def _name(v):return type(v) is str and bool(v.strip())


def _actor(r):return (r["source_asset_sha256"],r["source_family_id"])


def _plan(p,identity):
    if (not isinstance(p,Mapping) or p.get("schema")!=PLAN
        or identity.get("condition_execution_policy")!=PROFILE or identity.get("stage")!=FLOW_STAGE
        or not all(_pin(p.get(k)) for k in ("dataset_manifest_sha256","architecture_sha256",
            "baseline_checkpoint_sha256","evaluator_sha256"))
        or p["dataset_manifest_sha256"]!=identity.get("manifest_sha256")
        or p["architecture_sha256"]!=identity.get("architecture_sha256")
        or p["baseline_checkpoint_sha256"]!=identity.get("parent_checkpoint_sha256")
        or digest_json(p)!=identity.get("retention_plan_sha256")):
        raise ValueError("FACTORY_LIVE_H_RETENTION_PLAN_DRIFT")
    for k in ("thresholds","max_regression"):
        d=p.get(k)
        if (not isinstance(d,Mapping) or set(d)!=set(DIRECTIONS)
            or any(not _fraction(v,positive=k=="thresholds" and DIRECTIONS[n]=="min") for n,v in d.items())):
            raise ValueError("FACTORY_LIVE_H_RETENTION_METRIC_POLICY")
    rows=p.get("rows");by_pose={};actor_strata={};families={};keys=set()
    if type(rows) is not list or not rows:raise ValueError("FACTORY_LIVE_H_RETENTION_ROWS")
    for r in rows:
        if (not isinstance(r,Mapping) or not all(_pin(r.get(k)) for k in (
                "source_asset_sha256","canonical_pose_program_sha256","source_receipt_sha256"))
            or not all(_name(r.get(k)) for k in ("source_key","source_family_id","stratum"))
            or type(r.get("level")) is not int or r["level"] not in (0,1,2)
            or r["source_key"] in keys):
            raise ValueError("FACTORY_LIVE_H_RETENTION_ROWS")
        keys.add(r["source_key"])
        if (families.setdefault(r["source_asset_sha256"],r["source_family_id"])!=r["source_family_id"]
            or actor_strata.setdefault(_actor(r),r["stratum"])!=r["stratum"]):
            raise ValueError("FACTORY_LIVE_H_RETENTION_ACTOR_DRIFT")
        by_pose.setdefault((*_actor(r),r["canonical_pose_program_sha256"]),set()).add(r["level"])
    if any(0 not in levels for levels in by_pose.values()) or not any(levels&{1,2} for levels in by_pose.values()):
        raise ValueError("FACTORY_LIVE_H_RETENTION_LEVEL_COVERAGE")
    coverage=p.get("coverage")
    if (not isinstance(coverage,Mapping) or set(coverage)!=set(actor_strata.values())
        or any(not _fraction(v,positive=True) for v in coverage.values())):
        raise ValueError("FACTORY_LIVE_H_RETENTION_COVERAGE")
    return {r["source_key"]:r for r in rows},actor_strata


def _review_plan(p,identity,registry):
    rows,actors=_plan(p,identity);pin=digest_json(p)
    if registry.get("factory_live_h_retention_plan:"+pin)!=dict(schema=PLAN,plan_sha256=pin,
            independent_schedule_and_limits_review_before_fit=True,
            upstream_a_b_h_and_native_family_split_reviewed=True):
        raise ValueError("FACTORY_LIVE_H_RETENTION_PLAN_REVIEW_HOLD")
    return rows,actors


def live_h_retention_report_v8(*,plan,identity,checkpoint_sha256,baseline_model_sha256,
        candidate_model_sha256,measurements):
    rows,actor_strata=_plan(plan,identity)
    if not all(_pin(v) for v in (checkpoint_sha256,baseline_model_sha256,candidate_model_sha256)):
        raise ValueError("FACTORY_LIVE_H_RETENTION_CHECKPOINT_DOMAIN")
    if type(measurements) is not list:raise ValueError("FACTORY_LIVE_H_RETENTION_MEASUREMENTS")
    actual={}
    for m in measurements:
        if not isinstance(m,Mapping):raise ValueError("FACTORY_LIVE_H_RETENTION_MEASUREMENTS")
        key=m.get("source_key");row=rows.get(key)
        if (row is None or key in actual or m.get("source_receipt_sha256")!=row["source_receipt_sha256"]
            or any(type(m.get(k)) is not list or len(m[k])!=3 or not all(_pin(v) for v in m[k])
                for k in ("baseline_prediction_sha256","candidate_prediction_sha256"))):
            raise ValueError("FACTORY_LIVE_H_RETENTION_MEASUREMENT_DRIFT")
        actual[key]=m
    permissive={k:1. if d=="max" else 0. for k,d in DIRECTIONS.items()}
    actor_pass={a:True for a in actor_strata};details=[]
    for key,row in sorted(rows.items()):
        m=actual.get(key);degradation=None;ok=False
        if m is not None:
            base=m.get("baseline_metrics");candidate=m.get("candidate_metrics")
            if _metrics("H",base,permissive) and _metrics("H",candidate,permissive):
                degradation={k:(candidate[k]-base[k] if d=="max" else base[k]-candidate[k])
                    for k,d in DIRECTIONS.items()}
                ok=_metrics("H",candidate,plan["thresholds"]) and all(
                    v<=plan["max_regression"][k] for k,v in degradation.items())
        actor_pass[_actor(row)] &= bool(ok)
        details.append(dict(source_key=key,passed=bool(ok),degradation=degradation,
            measurement_sha256=None if m is None else digest_json(m)))
    strata={}
    for actor,stratum in actor_strata.items():
        group=strata.setdefault(stratum,dict(planned=0,passed=0))
        group["planned"]+=1;group["passed"]+=int(actor_pass[actor])
    passed=all(g["passed"]/g["planned"]>=plan["coverage"][s] for s,g in strata.items())
    return dict(schema=REPORT,plan_sha256=digest_json(plan),checkpoint_identity_sha256=digest_json(identity),
        baseline_checkpoint_sha256=plan["baseline_checkpoint_sha256"],candidate_checkpoint_sha256=checkpoint_sha256,
        baseline_model_sha256=baseline_model_sha256,candidate_model_sha256=candidate_model_sha256,
        rows=details,strata=strata,passed=passed,optimizer_executed=False,training_admission=False)


def _nonlive_sha(model):
    return digest_json({n:source_surface_tensor_sha256(v) for n,v in model.state_dict().items()
        if not n.startswith(("iris.","tessa.material_domain.flow."))})


def _fit_sets(identity):
    rows=identity.get("training_source_addresses")
    if (type(rows) is not tuple or len(rows)!=identity.get("steps")
        or any(type(r) is not tuple or len(r)!=3 or not _name(r[0]) or not _pin(r[1]) or not _name(r[2]) for r in rows)):
        raise ValueError("FACTORY_LIVE_H_RETENTION_TRAINING_ADDRESSES_HOLD")
    return {r[1] for r in rows},{r[2] for r in rows}


def _load_token_parent(model,path,identity):
    if _file_sha(path)!=identity["parent_checkpoint_sha256"]:
        raise ValueError("FACTORY_LIVE_H_RETENTION_PARENT_FILE")
    payload=torch.load(path,map_location="cpu",weights_only=True);ident=payload.get("identity",{})
    if (ident.get("schema")!=SESSION_SCHEMA or ident.get("stage")!=TOKEN_STAGE
        or any(ident.get(k)!=identity.get(k) for k in ("manifest_sha256","architecture_sha256"))):
        raise ValueError("FACTORY_LIVE_H_RETENTION_PARENT_IDENTITY")
    cursor=payload.get("cursor");steps=ident.get("steps");group=ident.get("actors_per_step",1)
    if (type(cursor) is not int or type(steps) is not int or not 1<=cursor<=steps
        or type(group) is not int or group<1 or (cursor!=steps and cursor%group)
        or payload.get("optimizer_steps")!=(cursor+group-1)//group):
        raise ValueError("FACTORY_LIVE_H_RETENTION_PARENT_CLOCK")
    state=payload.get("model");current=model.state_dict()
    if (type(state) is not dict or set(state)!=set(current)
        or any(not isinstance(v,torch.Tensor) or v.shape!=current[k].shape
               or v.dtype!=current[k].dtype or not _finite(v) for k,v in state.items())):
        raise ValueError("FACTORY_LIVE_H_RETENTION_PARENT_ABI")
    model.load_state_dict(state,strict=True)
    if _file_sha(path)!=identity["parent_checkpoint_sha256"]:
        raise ValueError("FACTORY_LIVE_H_RETENTION_PARENT_FILE")
    return ident


@torch.no_grad()
def evaluate_live_h_retention_v8(*,trainer,baseline_path,checkpoint_path,checkpoint_sha256,
        phase_plan,retention_plan,batches,review_registry):
    """Two streaming passes over identical receipt-pinned native VAL renders.
    batches is a callable returning a fresh iterator; no mutable cached H.
    Uses a dedicated evaluation trainer/model, leaves candidate weights loaded.
    """
    from .native_factory_phase_execution_v8 import (
        NativePhaseEvaluationPlanV8,_check_checkpoint,_model_sha,_model_versions,evaluator_implementation_sha256_v8)
    if (type(trainer) is not RealSaSSLRMTrainerV1 or trainer.input_profile!=V8_SHARED_H_PROFILE
        or type(phase_plan) is not NativePhaseEvaluationPlanV8 or not phase_plan.live_iris
        or phase_plan.gate.evaluator_sha256!=evaluator_implementation_sha256_v8()
        or trainer.manifest_sha256!=phase_plan.manifest_sha256 or not callable(batches)
        or any(m.training for m in trainer.model.modules())
        or any(p.requires_grad for p in trainer.model.parameters())):
        raise ValueError("FACTORY_LIVE_H_RETENTION_EVALUATOR_DOMAIN")
    model=trainer.model
    identity,_=_check_checkpoint(model,checkpoint_path,checkpoint_sha256,phase_plan)
    rows,_=_review_plan(retention_plan,identity,review_registry)
    if retention_plan["evaluator_sha256"]!=phase_plan.gate.evaluator_sha256:
        raise ValueError("FACTORY_LIVE_H_RETENTION_EVALUATOR_DRIFT")
    # Retention actors must be reviewed native phase VAL actors, with the
    # same stratum and asset/family identity (render source keys may differ).
    held={a:(family,stratum) for a,family,split,stratum in phase_plan.gate.actors if split=="heldout"}
    addresses={(asset,*held[a]) for a,key,asset,candidate,input_sha in phase_plan.actors if a in held}
    if any((r["source_asset_sha256"],r["source_family_id"],r["stratum"]) not in addresses for r in rows.values()):
        raise ValueError("FACTORY_LIVE_H_RETENTION_PHASE_ACTOR_DRIFT")
    current_nonlive=_nonlive_sha(model)
    parent=_load_token_parent(model,baseline_path,identity)
    if _nonlive_sha(model)!=current_nonlive:
        raise ValueError("FACTORY_LIVE_H_RETENTION_FROZEN_WEIGHT_DRIFT")
    a,f=_fit_sets(identity);pa,pf=_fit_sets(parent);assets=a|pa;families=f|pf
    if any(r["source_asset_sha256"] in assets or r["source_family_id"] in families for r in rows.values()):
        raise ValueError("FACTORY_LIVE_H_RETENTION_SPLIT_LEAKAGE")
    def measure():
        before=_model_sha(model);versions=_model_versions(model);out={};step=trainer.global_step
        for batch in batches():
            key=batch.admitted_3d_render_key;r=rows.get(key)
            if r is None or key in out or batch.native_render_level!=r["level"]:
                raise ValueError("FACTORY_LIVE_H_RETENTION_BATCH_DRIFT")
            sha=_heldout_source(key=key,asset=r["source_asset_sha256"],family=r["source_family_id"],
                pose=r["canonical_pose_program_sha256"],manifest=phase_plan.manifest_sha256,
                fit_assets=assets,fit_families=families,source_registry=trainer.trusted_source_3d_render_registry,
                review_registry=review_registry)
            if sha!=r["source_receipt_sha256"]:raise ValueError("FACTORY_LIVE_H_RETENTION_SOURCE_DRIFT")
            from models.rss_vnext.material_live_iris_v8 import require_h_raw_condition_v8
            require_h_raw_condition_v8(batch,trainer.trusted_source_3d_render_registry[key],
                manifest=phase_plan.manifest_sha256,asset=r["source_asset_sha256"],family=r["source_family_id"],
                pose=r["canonical_pose_program_sha256"],registry=review_registry,evaluation_only=True)
            pred=trainer.predict_heldout_v8(batch)
            out[key]=(h_ray_metrics_v8(pred,batch.source_3d_render_target),
                [tensor_sha256_v1(x) for x in (pred.rgb_white_composite,pred.alpha,pred.semantic_posterior)])
            if _model_versions(model)!=versions or trainer.global_step!=step:
                raise ValueError("FACTORY_LIVE_H_RETENTION_MODEL_MUTATION")
        if _model_sha(model)!=before:raise ValueError("FACTORY_LIVE_H_RETENTION_MODEL_MUTATION")
        return before,out
    base_sha,baseline=measure()
    current,_=_check_checkpoint(model,checkpoint_path,checkpoint_sha256,phase_plan)
    if current!=identity:raise ValueError("FACTORY_LIVE_H_RETENTION_CHECKPOINT_DRIFT")
    candidate_sha,candidate=measure()
    measurements=[dict(source_key=k,source_receipt_sha256=rows[k]["source_receipt_sha256"],
        baseline_metrics=baseline[k][0],candidate_metrics=candidate[k][0],
        baseline_prediction_sha256=baseline[k][1],candidate_prediction_sha256=candidate[k][1])
        for k in sorted(set(baseline)&set(candidate))]
    if _file_sha(baseline_path)!=identity["parent_checkpoint_sha256"] or _file_sha(checkpoint_path)!=checkpoint_sha256:
        raise ValueError("FACTORY_LIVE_H_RETENTION_CHECKPOINT_DRIFT")
    report=live_h_retention_report_v8(plan=retention_plan,identity=identity,checkpoint_sha256=checkpoint_sha256,
        baseline_model_sha256=base_sha,candidate_model_sha256=candidate_sha,measurements=measurements)
    return dict(plan=retention_plan,report=report,measurements=measurements)


def require_live_h_retention_v8(*,identity,checkpoint_sha256,phase_execution,registry):
    key="factory_live_h_retention:"+checkpoint_sha256
    evidence=registry.get(key)
    if not isinstance(evidence,Mapping) or not isinstance(evidence.get("report"),Mapping):
        raise ValueError("FACTORY_LIVE_H_RETENTION_EVIDENCE_HOLD")
    plan=evidence.get("plan");_review_plan(plan,identity,registry)
    claimed=evidence["report"]
    report=live_h_retention_report_v8(plan=plan,identity=identity,checkpoint_sha256=checkpoint_sha256,
        baseline_model_sha256=claimed.get("baseline_model_sha256"),candidate_model_sha256=claimed.get("candidate_model_sha256"),
        measurements=evidence.get("measurements"))
    execution=phase_execution.get("report",{}) if isinstance(phase_execution,Mapping) else {}
    if (report!=claimed or not report["passed"] or execution.get("loaded_model_sha256")!=report["candidate_model_sha256"]
        or execution.get("source_checkpoint_sha256")!=checkpoint_sha256
        or execution.get("evaluator_sha256")!=plan["evaluator_sha256"]
        or registry.get(key+":review")!=dict(schema=REPORT,report_sha256=digest_json(report),
            independent_exact_paired_checkpoint_execution_review=True)):
        raise ValueError("FACTORY_LIVE_H_RETENTION_DECISION_HOLD")
    return report
