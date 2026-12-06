"""Measured curriculum transition for the existing native V8 trainer.

Actor/family splits and thresholds are pinned BEFORE source training.
Metrics are supplied by an independently reviewed evaluation of the exact
source checkpoint. This is a decision/transport court, not the evaluator.
It cannot generate stationary FSQ, source, product, or release admission.
Failed and unmeasured actors remain in the denominators.
"""
from dataclasses import dataclass
import math
import torch
from models.rss_vnext.native_material_training_v1 import (
    NATIVE_STAGE,TOKEN_STAGE,FLOW_STAGE,OBSERVATION_POSE_STAGE,EDIT_STAGE,
)
from .native_factory_training_session_v8 import (
    NativeFactoryTrainingSessionV8,SCHEMA as SESSION_SCHEMA,_pin,_digest,_file_sha,_finite,
)

SCHEMA="BUSTED.NativeFactoryPhaseGate.v8.1"
NEXT={NATIVE_STAGE:TOKEN_STAGE,TOKEN_STAGE:FLOW_STAGE,
      FLOW_STAGE:OBSERVATION_POSE_STAGE,OBSERVATION_POSE_STAGE:EDIT_STAGE}
# These are evaluation contracts, not aliases for teacher-forced training loss.
# Binary metrics require an exact pass per qualifying actor. Error units and
# implementations are bound by evaluator_sha256 and the explicit metric names.
METRICS={
    NATIVE_STAGE:{"free_oriented_topology_exact":"binary",
        "free_position_rmse_anatomical":"max","hard_source_skin_tv":"max",
        "posed_surface_rmse_anatomical":"max"},
    TOKEN_STAGE:{"free_hard_skin_tv":"max","free_posed_surface_rmse_anatomical":"max",
        "emitted_fsq_payload_replay_exact":"binary"},
    FLOW_STAGE:{"generated_bootstrap_valid":"binary",
        "generated_surface_distance_anatomical":"max","qualified_part_recall":"fraction_min",
        "generated_behavior_distance":"max"},
    OBSERVATION_POSE_STAGE:{"generated_observation_replay_valid":"binary",
        "observation_surface_distance_anatomical":"max","observation_role_pivot_rmse_anatomical":"max"},
}


@dataclass(frozen=True)
class NativePhaseGatePolicyV8:
    source_stage: str
    evaluator_sha256: str
    # (actor_id, source_family_id, split, stratum), unique actor IDs.
    actors: tuple[tuple[str,str,str,str],...]
    # Canonical sorted metric -> threshold pairs. No implicit numeric policy.
    thresholds: tuple[tuple[str,float],...]
    # (split,stratum,min_actor_pass_fraction); all declared groups required.
    coverage: tuple[tuple[str,str,float],...]

    def fields(self):
        if self.source_stage not in NEXT or not _pin(self.evaluator_sha256):
            raise ValueError("NATIVE_PHASE_POLICY_STAGE")
        if type(self.actors) is not tuple or not self.actors:
            raise ValueError("NATIVE_PHASE_POLICY_ACTORS")
        families={};groups=set();actor_ids=set()
        for row in self.actors:
            if (type(row) is not tuple or len(row)!=4
                    or any(type(v) is not str or not v.strip() for v in row)):
                raise ValueError("NATIVE_PHASE_POLICY_ACTORS")
            actor,family,split,stratum=row
            if actor in actor_ids or split not in ("fit","heldout") or family in families and families[family]!=split:
                raise ValueError("NATIVE_PHASE_SPLIT_LEAKAGE_OR_DUPLICATE")
            actor_ids.add(actor);families[family]=split;groups.add((split,stratum))
        if set(families.values())!={"fit","heldout"}:
            raise ValueError("NATIVE_PHASE_HELDOUT_REQUIRED")
        metric_domain=METRICS[self.source_stage]
        if (type(self.thresholds) is not tuple or any(type(r) is not tuple or len(r)!=2 for r in self.thresholds)
                or len(self.thresholds)!=len(metric_domain) or set(k for k,v in self.thresholds)!=set(metric_domain)):
            raise ValueError("NATIVE_PHASE_METRIC_POLICY")
        for name,v in self.thresholds:
            kind=metric_domain[name]
            if (type(v) not in (int,float) or not math.isfinite(v) or v<0
                    or (kind=="binary" and v!=1) or (kind=="fraction_min" and not 0<v<=1)
                    or (name.endswith("_tv") and v>1)):
                raise ValueError("NATIVE_PHASE_METRIC_THRESHOLD")
        if (type(self.coverage) is not tuple or any(type(r) is not tuple or len(r)!=3 for r in self.coverage)
                or len(self.coverage)!=len(groups) or set((a,b) for a,b,v in self.coverage)!=groups
                or any(type(v) not in (float,int) or not math.isfinite(v) or not 0<v<=1 for a,b,v in self.coverage)):
            raise ValueError("NATIVE_PHASE_COVERAGE_POLICY")
        return dict(schema=SCHEMA,source_stage=self.source_stage,target_stage=NEXT[self.source_stage],
            evaluator_sha256=self.evaluator_sha256,actors=sorted(self.actors),
            thresholds=sorted(self.thresholds),coverage=sorted(self.coverage))

    def digest(self):return _digest(self.fields())


def evaluate_native_phase_gate_v8(policy,*,source_checkpoint_sha256,manifest_sha256,rows):
    if type(policy) is not NativePhaseGatePolicyV8 or not _pin(source_checkpoint_sha256) or not _pin(manifest_sha256):
        raise ValueError("NATIVE_PHASE_EVALUATION_DOMAIN")
    fields=policy.fields();expected={a:(f,s,g) for a,f,s,g in policy.actors}
    domain=METRICS[policy.source_stage];limits=dict(policy.thresholds)
    if type(rows) not in (tuple,list):
        raise ValueError("NATIVE_PHASE_EVALUATION_ROWS")
    observed={}
    for r in rows:
        if (type(r) is not dict or set(r)!={"actor_id","measurements","evidence_sha256"}
                or r["actor_id"] not in expected or r["actor_id"] in observed
                or not _pin(r["evidence_sha256"]) or type(r["measurements"]) is not dict
                or set(r["measurements"])-set(domain)):
            raise ValueError("NATIVE_PHASE_EVALUATION_ROWS")
        for k,v in r["measurements"].items():
            if v is None:continue
            if (type(v) not in (int,float) or not math.isfinite(v) or v<0
                    or (domain[k]=="binary" and v not in (0,1))
                    or ((domain[k]=="fraction_min" or k.endswith("_tv")) and v>1)):
                raise ValueError("NATIVE_PHASE_MEASUREMENT_DOMAIN")
        observed[r["actor_id"]]=r
    groups={}
    failures=[];qualified=[]
    for a,(_,split,stratum) in sorted(expected.items()):
        key=(split,stratum);g=groups.setdefault(key,dict(total=0,passed=0,unmeasured=0))
        g["total"]+=1
        measurements=observed.get(a,{}).get("measurements",{})
        missing=sorted(k for k in domain if measurements.get(k) is None)
        bad=sorted(k for k,kind in domain.items() if measurements.get(k) is not None
            and (measurements[k]>limits[k] if kind=="max" else measurements[k]<limits[k]))
        if missing:g["unmeasured"]+=1
        if missing or bad:failures.append(dict(actor_id=a,missing=missing,failed=bad))
        else:g["passed"]+=1;qualified.append(a)
    coverage=[]
    for split,stratum,minimum in fields["coverage"]:
        g=groups[split,stratum];fraction=g["passed"]/g["total"]
        coverage.append(dict(split=split,stratum=stratum,**g,pass_fraction=fraction,
            minimum=minimum,passed_gate=fraction>=minimum))
    return dict(schema=SCHEMA,policy_sha256=policy.digest(),source_stage=policy.source_stage,
        target_stage=NEXT[policy.source_stage],source_checkpoint_sha256=source_checkpoint_sha256,
        manifest_sha256=manifest_sha256,evaluator_sha256=policy.evaluator_sha256,
        measurement_rows_sha256=_digest([observed[k] for k in sorted(observed)]),
        coverage=coverage,qualified_actor_ids=qualified,failures=failures,
        measured_gate_passed=all(g["passed_gate"] for g in coverage),
        stationary_receipt_minted=False,training_admission=False,product_admission=False)


def load_native_phase_weights_v8(session,source_path,*,policy,rows,registry,expected_sha256,
                                 execution=None):
    """Start a new stage from the independently qualified source weights only.

    No source optimizer moments, RNG, cursor, registry or admission is imported.
    The destination schedule still requires its own F16/teacher receipts.
    """
    if type(session) is not NativeFactoryTrainingSessionV8:
        raise ValueError("NATIVE_PHASE_DESTINATION_SESSION")
    session._check()
    t=session.trainer;p=session.plan
    if (type(policy) is not NativePhaseGatePolicyV8 or session.cursor or t.optimizer.state
            or not _pin(expected_sha256) or p.parent_checkpoint_sha256!=expected_sha256
            or _file_sha(source_path)!=expected_sha256 or NEXT.get(policy.source_stage)!=p.stage):
        raise ValueError("NATIVE_PHASE_DESTINATION_OR_PARENT_DRIFT")
    payload=torch.load(source_path,map_location="cpu",weights_only=True)
    if type(payload) is not dict or type(payload.get("identity")) is not dict:
        raise ValueError("NATIVE_PHASE_SOURCE_CHECKPOINT_DOMAIN")
    identity=payload["identity"];step=payload.get("cursor");steps=identity.get("steps")
    if (identity.get("schema")!=SESSION_SCHEMA or identity.get("stage")!=policy.source_stage
            or identity.get("architecture_sha256")!=p.architecture_sha256
            or identity.get("manifest_sha256")!=p.manifest_sha256
            or identity.get("phase_gate_policy_sha256")!=policy.digest()
            or type(step) is not int or type(steps) is not int or not 1<=step<=steps):
        raise ValueError("NATIVE_PHASE_SOURCE_POLICY_DRIFT")
    group=identity.get("actors_per_step",1)
    if (type(group) is not int or group<1 or (step!=steps and step%group)
            or payload.get("optimizer_steps",step)!=(step+group-1)//group):
        raise ValueError("NATIVE_PHASE_SOURCE_OPTIMIZER_CLOCK_DRIFT")
    if (identity.get("condition_execution_policy")=="FRESH_IRIS_PER_FORWARD_V8"
            and (policy.source_stage!=FLOW_STAGE or identity.get("phase_evaluation_plan_sha256") is None)):
        raise ValueError("NATIVE_PHASE_LIVE_IRIS_EXECUTION_REQUIRED")
    if identity.get("phase_evaluation_plan_sha256") is not None:
        from .native_factory_phase_execution_v8 import verify_phase_execution_v8
        verify_phase_execution_v8(execution,policy=policy,identity=identity,rows=rows,
            checkpoint_sha256=expected_sha256,registry=registry)
    elif execution is not None:
        raise ValueError("NATIVE_PHASE_FOREIGN_EXECUTION")
    if identity.get("condition_execution_policy")=="FRESH_IRIS_PER_FORWARD_V8":
        from .native_factory_live_h_retention_v8 import require_live_h_retention_v8
        require_live_h_retention_v8(identity=identity,checkpoint_sha256=expected_sha256,
            phase_execution=execution,registry=registry)
    report=evaluate_native_phase_gate_v8(policy,source_checkpoint_sha256=expected_sha256,
        manifest_sha256=p.manifest_sha256,rows=rows)
    if not report["measured_gate_passed"]:
        raise ValueError("NATIVE_PHASE_MEASURED_GATE_HOLD")
    pin=_digest(report)
    # External review must establish that metrics were actually executed on
    # this file and that the real source sampler respected the declared split.
    review=dict(schema=SCHEMA,report_sha256=pin,source_checkpoint_sha256=expected_sha256,
        evaluator_sha256=policy.evaluator_sha256,independent_evaluation_review=True,
        source_training_split_verified=True)
    if registry.get("native_phase_gate:"+pin)!=review:
        raise ValueError("NATIVE_PHASE_INDEPENDENT_REVIEW_HOLD")
    state=payload.get("model");current=t.model.state_dict()
    if (type(state) is not dict or set(state)!=set(current)
            or any(not isinstance(v,torch.Tensor) or v.shape!=current[k].shape
                   or v.dtype!=current[k].dtype or not _finite(v) for k,v in state.items())):
        raise ValueError("NATIVE_PHASE_MODEL_ABI")
    try:
        t.model.load_state_dict(state,strict=True)
        t.model.zero_grad(set_to_none=True)
    except Exception:
        session._failed=True
        raise
    return dict(report_sha256=pin,source_global_step=(step+group-1)//group,source_actor_cursor=step,target_global_step=0,
        source_checkpoint_sha256=expected_sha256,source_stage=policy.source_stage,target_stage=p.stage,
        weights_loaded=True,optimizer_moments_imported=False,training_admission=False)
