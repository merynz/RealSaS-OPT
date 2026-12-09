"""Measured A/B -> H and H -> NATIVE curriculum gate.

A reviewed schedule and numeric limits are checkpoint-independent. Missing
measurements remain failures; the aggregate cannot mint source authority.
The consumer recomputes the decision from exact independently reviewed
evaluator receipts before any downstream optimizer or weight import.
"""
import math
from collections.abc import Mapping
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from .native_factory_training_session_v8 import _pin

PLAN="BUSTED.ReferenceGatePlan.v8.1"
REPORT="BUSTED.ReferenceGateReport.v8.1"
MEASUREMENT="BUSTED.ReferenceHeldoutMeasurement.v8.1"
PROFILES={
    "A":("STAGE_A",{"foreground_rgb_white_rmse":"max","alpha_rmse":"max","silhouette_iou":"min"}),
    "B":("STAGE_B",{"foreground_rgb_rmse":"max","foreground_encoded_normal_angle_deg":"max"}),
    "AB":("STAGE_B",{"foreground_rgb_rmse":"max","foreground_encoded_normal_angle_deg":"max"}),
    "H":("H",{"foreground_rgb_white_rmse":"max","alpha_rmse":"max","silhouette_iou":"min","role_balanced_recall":"min"}),
}
PREFIT="BUSTED.ReferenceGatePrefit.v8.2"
METRIC_POLICY="GLOBAL_RGB_AND_REVIEWED_ROLE_COHORT_V2"
B_PROFILES={"B":"ISOLATED_B_QUALIFIED_CANONICAL_FRONT_NOT_A_GENERATION","AB":"CASCADE_B_GENERATED_A_FRONT"}


def _number(v):
    return type(v) in (float,int) and math.isfinite(v)


def _name(v):
    return type(v) is str and bool(v.strip())


def _seed(v):
    return type(v) is int and 0<=v<2**63


def _row_key(r):
    return (r["profile"],r["source_key"],r["level"],r["seed"])


def _actor(r):
    return (r["source_asset_sha256"],r["source_family_id"])


def _pose(r):
    return (*_actor(r),r["canonical_pose_program_sha256"])


def _profile_metrics(profile,strict):
    metrics=dict(PROFILES[profile][1])
    if strict:
        metrics["rgb_rmse" if profile in ("B","AB") else "rgb_white_rmse"]="max"
    return metrics


def _validate_plan(p,kind,manifest,exports):
    profiles={"A","B","AB"} if kind=="AB" else {"H"}
    stages={"STAGE_A","STAGE_B"} if kind=="AB" else {"H"}
    if (not isinstance(p,Mapping) or p.get("schema")!=PLAN or p.get("kind")!=kind
        or p.get("dataset_manifest_sha256")!=manifest or not _pin(manifest)
        or not _pin(p.get("evaluator_sha256")) or set(exports)!=stages
        or p.get("fit_plan_sha256")!={k:v.get("plan_sha256") for k,v in exports.items()}
        or not all(_pin(v) for v in p["fit_plan_sha256"].values())):
        raise ValueError("FACTORY_REFERENCE_GATE_PLAN_DRIFT")
    strict=p.get("metric_policy")==METRIC_POLICY
    if "metric_policy" in p and not strict:
        raise ValueError("FACTORY_REFERENCE_GATE_METRIC_POLICY")
    if strict:
        expected=reference_prefit_fields_v8(p)
        pin=digest_json(expected)
        if any(v.get("reference_gate_prefit_sha256")!=pin for v in exports.values()):
            raise ValueError("FACTORY_REFERENCE_GATE_PREFIT_EXPORT_DRIFT")
    elif any("reference_gate_prefit_sha256" in v for v in exports.values()):
        raise ValueError("FACTORY_REFERENCE_GATE_PREFIT_EXPORT_DRIFT")
    limits=p.get("thresholds")
    if not isinstance(limits,Mapping) or set(limits)!=profiles:
        raise ValueError("FACTORY_REFERENCE_GATE_METRIC_POLICY")
    for profile,metrics in limits.items():
        if not isinstance(metrics,Mapping) or set(metrics)!=set(_profile_metrics(profile,strict)):
            raise ValueError("FACTORY_REFERENCE_GATE_METRIC_POLICY")
        for metric,v in metrics.items():
            upper=180 if metric.endswith("_deg") else 1
            if not _number(v) or not 0<=v<=upper or (_profile_metrics(profile,strict)[metric]=="min" and v==0):
                raise ValueError("FACTORY_REFERENCE_GATE_THRESHOLD")
    rows=p.get("rows");keys=set();actor_strata={};asset_family={};by_pose={}
    if type(rows) is not list or not rows:raise ValueError("FACTORY_REFERENCE_GATE_SCHEDULE")
    for r in rows:
        if (not isinstance(r,Mapping) or not {"level","seed"}<=set(r) or r.get("profile") not in profiles
            or not all(_pin(r.get(k)) for k in ("source_receipt_sha256","source_asset_sha256","canonical_pose_program_sha256"))
            or not all(_name(r.get(k)) for k in ("source_key","source_family_id","stratum"))
            or (r["profile"]=="A" and r.get("level") is not None)
            or (r["profile"]!="A" and (type(r.get("level")) is not int or r["level"] not in (0,1,2)))
            or (r["profile"]=="H" and r.get("seed") is not None)
            or (r["profile"]!="H" and not _seed(r.get("seed")))):
            raise ValueError("FACTORY_REFERENCE_GATE_ROW")
        if strict and kind=="H" and type(r.get("role_target_known")) is not bool:
            raise ValueError("FACTORY_REFERENCE_GATE_ROLE_COHORT_REQUIRED")
        if "role_target_known" in r and (not strict or kind!="H"):
            raise ValueError("FACTORY_REFERENCE_GATE_FOREIGN_ROLE_COHORT")
        k=_row_key(r)
        if k in keys:raise ValueError("FACTORY_REFERENCE_GATE_DUPLICATE_ROW")
        keys.add(k)
        if (asset_family.setdefault(r["source_asset_sha256"],r["source_family_id"])!=r["source_family_id"]
            or actor_strata.setdefault(_actor(r),r["stratum"])!=r["stratum"]):
            raise ValueError("FACTORY_REFERENCE_GATE_ACTOR_DRIFT")
        by_pose.setdefault(_pose(r),[]).append(r)
    coverage=p.get("coverage")
    if (not isinstance(coverage,Mapping) or set(coverage)!=set(actor_strata.values())
        or any(not _number(v) or not 0<v<=1 for v in coverage.values())):
        raise ValueError("FACTORY_REFERENCE_GATE_COVERAGE")
    peeled=False
    for group in by_pose.values():
        if kind=="AB":
            a=[r for r in group if r["profile"]=="A"]
            b={(r["source_key"],r["level"],r["seed"],r["source_receipt_sha256"]) for r in group if r["profile"]=="B"}
            ab={(r["source_key"],r["level"],r["seed"],r["source_receipt_sha256"]) for r in group if r["profile"]=="AB"}
            if len(a)!=1 or not b or b!=ab or not any(k[1]==0 for k in b):
                raise ValueError("FACTORY_REFERENCE_GATE_CASCADE_SCHEDULE")
            peeled|=any(k[1]>0 for k in b)
        else:
            levels={r["level"] for r in group}
            if 0 not in levels:raise ValueError("FACTORY_REFERENCE_GATE_H_FULL_ANCHOR")
            peeled|=bool(levels&{1,2})
    if not peeled:raise ValueError("FACTORY_REFERENCE_GATE_PEELED_COVERAGE")
    if strict and kind=="H" and not any(r["role_target_known"] for r in rows):
        raise ValueError("FACTORY_REFERENCE_GATE_ROLE_COHORT_EMPTY")
    return rows,actor_strata


def reference_prefit_fields_v8(plan):
    """Checkpoint-independent projection: no circular fit-plan hash."""
    if not isinstance(plan,Mapping) or plan.get("kind") not in ("AB","H"):
        raise ValueError("FACTORY_REFERENCE_PREFIT_DOMAIN")
    keys=("kind","dataset_manifest_sha256","evaluator_sha256","metric_policy",
          "thresholds","rows","coverage")
    if any(k not in plan for k in keys) or plan["metric_policy"]!=METRIC_POLICY:
        raise ValueError("FACTORY_REFERENCE_PREFIT_DOMAIN")
    return dict(schema=PREFIT,**{k:plan[k] for k in keys})


def require_reference_prefit_v8(pin,kind,manifest,fit_sources,registry):
    """Run before the first optimizer step, independently of task weights."""
    if not _pin(pin):raise ValueError("FACTORY_REFERENCE_PREFIT_PIN")
    fields=registry.get("factory_reference_prefit:"+pin)
    if (not isinstance(fields,Mapping) or fields.get("schema")!=PREFIT
            or fields.get("kind")!=kind or fields.get("dataset_manifest_sha256")!=manifest
            or reference_prefit_fields_v8(fields)!=fields or digest_json(fields)!=pin):
        raise ValueError("FACTORY_REFERENCE_PREFIT_PLAN_HOLD")
    expected=dict(schema=PREFIT,plan_sha256=pin,dataset_manifest_sha256=manifest,
        independent_heldout_schedule_and_threshold_review_before_fit=True)
    if registry.get("factory_reference_prefit:"+pin+":review")!=expected:
        raise ValueError("FACTORY_REFERENCE_PREFIT_REVIEW_HOLD")
    # Validate the SAME schedule/threshold court with placeholders ONLY
    # for the future fit digests. No measurement or checkpoint is invented.
    stages=("STAGE_A","STAGE_B") if kind=="AB" else ("H",)
    plan=dict(fields,schema=PLAN,fit_plan_sha256={s:"0"*64 for s in stages})
    exports={s:dict(plan_sha256="0"*64,reference_gate_prefit_sha256=pin) for s in stages}
    rows,_=_validate_plan(plan,kind,manifest,exports)
    assets={r[1] for r in fit_sources};families={r[2] for r in fit_sources};keys={r[0] for r in fit_sources}
    for row in rows:
        if (row["source_asset_sha256"] in assets or row["source_family_id"] in families or row["source_key"] in keys):
            raise ValueError("FACTORY_REFERENCE_PREFIT_SPLIT_LEAKAGE")
        review=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",dataset_manifest_sha256=manifest,
            source_qualification_key=row["source_key"],source_asset_sha256=row["source_asset_sha256"],
            source_family_id=row["source_family_id"],split="heldout",independent_source_family_review=True)
        if registry.get(row["source_key"]+":phase_source_split")!=review:
            raise ValueError("FACTORY_REFERENCE_PREFIT_SPLIT_REVIEW_HOLD")
    return fields


def _metrics(profile,m,limits,*,strict=False,role_known=None):
    if profile in ("B","AB"):
        if type(m) is not list or len(m)!=6 or any(not isinstance(v,Mapping) or type(v.get("view_index")) is not int for v in m):
            return False
        if {v["view_index"] for v in m}!=set(range(6)):return False
        # An independently rendered empty view has no foreground direction
        # target. Require valid pixels in all views and foreground in at least
        # one. Never average away a failed nonempty view.
        if any(type(v.get("valid_pixels")) is not int or v["valid_pixels"]<=0
            or type(v.get("foreground_pixels")) is not int or not 0<=v["foreground_pixels"]<=v["valid_pixels"] for v in m):
            return False
        active=[v for v in m if v["foreground_pixels"]>0]
        if not active:return False
        if strict and any(not _number(v.get("rgb_rmse")) or not 0<=v["rgb_rmse"]<=limits["rgb_rmse"] for v in m):
            return False
    else:
        if not isinstance(m,Mapping) or type(m.get("source_foreground_pixels")) is not int or m["source_foreground_pixels"]<=0:
            return False
        active=[m]
        if strict:
            count=m.get("valid_alpha_pixels" if profile=="H" else "valid_pixels")
            if type(count) is not int or count<m["source_foreground_pixels"]:return False
        if strict and profile=="H":
            counts=m.get("role_counts")
            if not isinstance(counts,Mapping) or any(
                not isinstance(v,Mapping) or type(v.get("known")) is not int or v["known"]<=0
                or type(v.get("correct")) is not int or not 0<=v["correct"]<=v["known"]
                for v in counts.values()):
                return False
            if bool(counts)!=role_known:return False
            if role_known:
                value=m.get("role_balanced_recall")
                actual=sum(v["correct"]/v["known"] for v in counts.values())/len(counts)
                if not _number(value) or abs(value-actual)>1e-9:return False
            elif m.get("role_balanced_recall") is not None:return False
    for v in active:
        for name,bound in limits.items():
            if strict and profile=="H" and name=="role_balanced_recall" and not role_known:continue
            x=v.get(name);direction=_profile_metrics(profile,strict)[name]
            if (not _number(x) or not 0<=x<=(180 if name.endswith("_deg") else 1)
                or (x>bound if direction=="max" else x<bound)):
                return False
    return True


def _profile(m):
    stage=m.get("stage")
    if stage=="STAGE_A":return "A"
    if stage=="H":return "H"
    if stage=="STAGE_B":
        for k,v in B_PROFILES.items():
            if m.get("conditioning_profile")==v:return k
    raise ValueError("FACTORY_REFERENCE_GATE_MEASUREMENT_PROFILE")


def _checkpoint(stage,export):
    return export.get("source_checkpoint_sha256" if stage=="H" else "task_checkpoint_sha256")


def _verified_measurement(m):
    if not isinstance(m,Mapping):raise ValueError("FACTORY_REFERENCE_GATE_MEASUREMENT")
    body=dict(m);sha=body.pop("measurement_sha256",None)
    if (m.get("schema")!=MEASUREMENT or not _pin(sha) or digest_json(body)!=sha
        or any(m.get(k) is not False for k in ("optimizer_executed","training_admission","product_release_qualified"))):
        raise ValueError("FACTORY_REFERENCE_GATE_MEASUREMENT_DIGEST")
    return sha


def reference_gate_report_v8(kind,manifest,*,plan,exports,measurements):
    if kind not in ("AB","H"):raise ValueError("FACTORY_REFERENCE_GATE_KIND")
    rows,actor_strata=_validate_plan(plan,kind,manifest,exports)
    from models.rss_vnext.reference_pose_policy_v8 import require_reference_export_pair_v8,require_checkpoint_reference_policy_v8,LEGACY_REFERENCE_POLICY
    if kind=="AB":
        reference_policy=require_reference_export_pair_v8(exports["STAGE_A"],exports["STAGE_B"])
    else:
        reference_policy=exports["H"].get("reference_pose_policy",LEGACY_REFERENCE_POLICY)
    checkpoints={k:_checkpoint(k,v) for k,v in exports.items()}
    if not all(_pin(v) for v in checkpoints.values()):raise ValueError("FACTORY_REFERENCE_GATE_CHECKPOINT")
    if any(v.get("dataset_manifest_sha256")!=manifest for v in exports.values()):
        raise ValueError("FACTORY_REFERENCE_GATE_EXPORT_MANIFEST")
    if type(measurements) is not list:raise ValueError("FACTORY_REFERENCE_GATE_MEASUREMENTS")
    scheduled={_row_key(r):r for r in rows};actual={};a_by_pose={}
    for m in measurements:
        sha=_verified_measurement(m);profile=_profile(m)
        k=(profile,m.get("source_key"),m.get("level"),m.get("seed"))
        r=scheduled.get(k);stage=PROFILES[profile][0]
        if (r is None or k in actual or stage not in exports
            or m.get("checkpoint_sha256")!=checkpoints[stage]
            or m.get("fit_plan_sha256")!=plan["fit_plan_sha256"][stage]
            or m.get("dataset_manifest_sha256")!=manifest
            or any(m.get(n)!=r[n] for n in ("source_receipt_sha256","source_asset_sha256",
                "source_family_id","canonical_pose_program_sha256"))):
            raise ValueError("FACTORY_REFERENCE_GATE_MEASUREMENT_DRIFT")
        require_checkpoint_reference_policy_v8(m,reference_policy)
        actual[k]=m
        if profile=="A":a_by_pose[_pose(r)]=m
        if profile=="H" and any(m.get(n)!=exports["H"].get(n.replace("checkpoint","task")) for n in
                ("stage_a_checkpoint_sha256","stage_b_checkpoint_sha256")):
            raise ValueError("FACTORY_REFERENCE_GATE_H_PARENT_DRIFT")
    strict=plan.get("metric_policy")==METRIC_POLICY
    actor_pass={a:True for a in actor_strata};details=[];role_pass={}
    for r in rows:
        k=_row_key(r);m=actual.get(k);profile=r["profile"]
        ok=m is not None and m.get("status")!="HOLD" and _metrics(profile,m.get("measurements"),
            plan["thresholds"][profile],strict=strict,role_known=r.get("role_target_known"))
        if strict and profile=="H" and r["role_target_known"]:
            role_pass[_actor(r)]=role_pass.get(_actor(r),True) and bool(ok)
        if profile=="AB" and m is not None:
            a=a_by_pose.get(_pose(r))
            if a is None:ok=False
            elif (m.get("stage_a_measurement_sha256")!=a["measurement_sha256"]
                or m.get("stage_a_checkpoint_sha256")!=a["checkpoint_sha256"]
                or m.get("stage_a_seed")!=a["seed"]
                or a.get("prediction_sha256")!=[m.get("generated_canonical_rgba_sha256")]):
                raise ValueError("FACTORY_REFERENCE_GATE_CASCADE_LINK_DRIFT")
            if m.get("sampler_executed") is not True:ok=False
        actor_pass[_actor(r)] &= bool(ok)
        details.append(dict(profile=profile,source_key=r["source_key"],level=r["level"],seed=r["seed"],
            measurement_sha256=None if m is None else m["measurement_sha256"],passed=bool(ok)))
    groups={}
    for actor,stratum in actor_strata.items():
        g=groups.setdefault(stratum,dict(planned=0,passed=0))
        g["planned"]+=1;g["passed"]+=int(actor_pass[actor])
    passed=all(g["passed"]/g["planned"]>=plan["coverage"][s] for s,g in groups.items())
    role_groups={}
    for actor,ok in role_pass.items():
        c=role_groups.setdefault(actor_strata[actor],dict(planned=0,passed=0))
        c["planned"]+=1;c["passed"]+=int(ok)
    if role_groups:
        passed=passed and all(c["passed"]/c["planned"]>=plan["coverage"][stratum] for stratum,c in role_groups.items())
    report=dict(schema=REPORT,kind=kind,dataset_manifest_sha256=manifest,plan_sha256=digest_json(plan),
        checkpoint_sha256=checkpoints,export_sha256={k:digest_json(v) for k,v in exports.items()},
        rows=details,strata=groups,passed=passed,training_admission=False,product_release_qualified=False)
    if strict:
        report.update(metric_policy=METRIC_POLICY,reference_gate_prefit_sha256=digest_json(reference_prefit_fields_v8(plan)),
            role_qualified_strata=role_groups)
    return dict(report,report_sha256=digest_json(report))


def reference_gate_key_v8(kind,exports):
    return "factory_reference_gate:"+kind+":"+digest_json({k:_checkpoint(k,v) for k,v in exports.items()})


def require_reference_gate_v8(kind,manifest,exports,registry):
    key=reference_gate_key_v8(kind,exports)
    evidence=registry.get(key)
    if not isinstance(evidence,Mapping):raise ValueError("FACTORY_REFERENCE_GATE_EVIDENCE_HOLD")
    plan=evidence.get("plan");plan_sha=digest_json(plan)
    review=dict(schema=PLAN,plan_sha256=plan_sha,dataset_manifest_sha256=manifest,
        independent_heldout_schedule_and_threshold_review_before_fit=True)
    if registry.get("factory_reference_gate_plan:"+plan_sha)!=review:
        raise ValueError("FACTORY_REFERENCE_GATE_PLAN_REVIEW_HOLD")
    if isinstance(plan,Mapping) and plan.get("metric_policy")==METRIC_POLICY:
        prefit=reference_prefit_fields_v8(plan)
        require_reference_prefit_v8(digest_json(prefit),kind,manifest,(),registry)
    report=reference_gate_report_v8(kind,manifest,plan=plan,exports=exports,measurements=evidence.get("measurements"))
    expected=dict(schema=REPORT,report_sha256=report["report_sha256"],plan_sha256=plan_sha,
        independent_exact_evaluator_execution_review=True,source_family_split_verified=True)
    if (report!=evidence.get("report") or not report["passed"]
        or registry.get(key+":review")!=expected):
        raise ValueError("FACTORY_REFERENCE_GATE_DECISION_HOLD")
    return report
