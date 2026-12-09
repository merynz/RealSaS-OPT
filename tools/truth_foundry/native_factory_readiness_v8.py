"""Read-only per-actor F16 readiness audit against actual binders.

Not a second admission predicate, registry writer, corpus generator, or
optimizer. Stage/profile failures are recorded separately from absent input;
unexpected software errors abort the audit. Callers supply a stage-configured
model and immutable source registry. A report does not certify training.
"""
from collections.abc import Mapping
import re
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.training_engine import architecture_digest
from models.rss_vnext.training_phase_handoff_v1 import _model_state_digest
from .native_factory_training_session_v8 import _pin
from .native_factory_objective_v8 import (
    STAGES,NATIVE_STAGE,TOKEN_STAGE,bind_factory_objective_v8,_require_reviewed_profile_v8)
from .native_factory_capacity_v8 import measure_native_actor_capacity_v8

SCHEMA="BUSTED.NativeFactoryReadiness.v8.1"
_CODE=re.compile(r"^(?:FACTORY|MATERIAL|NATIVE|RSS_VNEXT|HUMANOID|AXIS|MIRA|TESSA|CANONICAL|SLR|SOURCE|RECORD|REALSAS|SKIN|REFERENCE_POSE)_[A-Z0-9_]+$")


def _hold_code(exc):
    code=str(exc).split(":",1)[0]
    # Do not turn Python shape/index errors or arbitrary ValueErrors into
    # source HOLDs. Typed policy failures retain the actual owner code.
    if not _CODE.fullmatch(code):raise exc
    return code


def _capacity(model,kw,*,max_replay_faces,max_steps_per_owner):
    teacher=kw["teacher"];w=teacher.source_face_witness;skin=teacher.native_skin
    canonical=kw["canonical"];axis=kw["canonical_axis"];sequence=kw["sequence"]
    authority=dict(manifest=kw["manifest"],source_key=teacher.source_qualification_key,registry=kw["registry"])
    xyz,_,_=canonical.admit(w,skin,**authority)
    derived=axis.admit(sequence,model.axis.config,canonical,w,skin,**authority)
    return measure_native_actor_capacity_v8(vertices=xyz,faces=w.faces,skin=skin,
        surface_mass_vertices=w.vertices,sequence_events=int(derived.attention_mask[0].sum()),
        domain=model.tessa.material_domain,cfg=model.cfg,max_replay_faces=max_replay_faces,
        max_steps_per_owner=max_steps_per_owner)


@torch.no_grad()
def audit_native_factory_stage_v8(*,model,manifest,stage,invocations,max_replay_faces,max_steps_per_owner):
    """One invocation per actor per report, same model state and stage.

    Required invocation fields: source_key, asset, family, registry, candidate.
    candidate=None means no candidate supplied, never "unsupported actor".
    Optional fields are the existing F16 inputs/channels/slr_subset_budgets.
    """
    if (stage not in STAGES or not _pin(manifest) or
        any(type(n) is not int or n<1 for n in (max_replay_faces,max_steps_per_owner))):
        raise ValueError("FACTORY_READINESS_DOMAIN")
    before=_model_state_digest(dict(model.state_dict()))
    modes={n:m.training for n,m in model.named_modules()}
    owners={n:p.requires_grad for n,p in model.named_parameters()}
    rows=[];seen=set()
    for inv in invocations:
        required={"source_key","asset","family","registry","candidate"}
        if (not isinstance(inv,Mapping) or not required<=set(inv)
                or set(inv)-required-{"inputs","channels","slr_subset_budgets"}
                or not _pin(inv["asset"]) or not isinstance(inv["registry"],Mapping)
                or any(type(inv[k]) is not str or not inv[k].strip() for k in ("source_key","family"))
                or inv["asset"] in seen):
            raise ValueError("FACTORY_READINESS_INVOCATION_DOMAIN")
        seen.add(inv["asset"])
        key,asset,family=inv["source_key"],inv["asset"],inv["family"]
        registry=inv["registry"];candidate=inv["candidate"]
        row=dict(source_key=key,source_asset_sha256=asset,source_family_id=family,
            candidate_sha256=None,profile_sha256=None,binder_passed=False,external_profile_reviewed=False,
            capacity=None,native_optional_receipts=None,expected_optional_terms=None,
            reason=None,training_admission=False)
        rows.append(row)
        if candidate is None:
            row.update(status="NOT_SUPPLIED",reason="NO_CANDIDATE_SUPPLIED");continue
        ident=candidate.get("identity")
        if (not isinstance(ident,Mapping) or candidate.get("candidate_sha256")!=digest_json(dict(ident))
                or ident.get("dataset_manifest_sha256")!=manifest
                or ident.get("source_qualification_key")!=key or ident.get("source_asset_sha256")!=asset):
            raise ValueError("FACTORY_READINESS_CANDIDATE_ADDRESS_DRIFT")
        row["candidate_sha256"]=candidate["candidate_sha256"]
        split=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",dataset_manifest_sha256=manifest,
            source_qualification_key=key,source_asset_sha256=asset,source_family_id=family,
            split="fit",independent_source_family_review=True)
        if registry.get(key+":phase_source_split")!=split:
            row.update(status="SOURCE_REVIEW_HOLD",reason="FACTORY_READINESS_SOURCE_SPLIT_HOLD");continue
        if stage not in (NATIVE_STAGE,TOKEN_STAGE):
            raw=(inv.get("inputs") or {}).get("live_condition")
            from models.rss_vnext.material_live_iris_v8 import LiveIRISConditionV8
            if type(raw) is not LiveIRISConditionV8 or not _pin(raw.execution_sha256):
                row.update(status="CONDITION_EXECUTION_HOLD",reason="MATERIAL_LIVE_IRIS_EXECUTION_REQUIRED");continue
        kwargs={k:inv[k] for k in ("inputs","channels","slr_subset_budgets") if k in inv}
        try:
            kw,profile=bind_factory_objective_v8(model=model,candidate=candidate,
                manifest=manifest,registry=registry,stage=stage,**kwargs)
        except ValueError as exc:
            row.update(status="BINDER_HOLD",reason=_hold_code(exc));continue
        row.update(binder_passed=True,profile_sha256=digest_json(profile))
        report=profile.get("native_channels") or profile.get("parent_teacher_channels") or {}
        row.update(native_optional_receipts=report.get("channel_receipts",{}),
            expected_optional_terms=report.get("expected_terms",{}))
        try:
            row["capacity"]=_capacity(model,kw,max_replay_faces=max_replay_faces,
                max_steps_per_owner=max_steps_per_owner)
        except ValueError as exc:
            row.update(status="CAPACITY_MEASUREMENT_HOLD",reason=_hold_code(exc));continue
        if not row["capacity"]["all_listed_bounds_satisfied"]:
            row.update(status="RESOURCE_HOLD",reason="SOURCE_CAPACITY_HOLD");continue
        try:
            _require_reviewed_profile_v8(profile,registry,manifest,stage)
        except ValueError as exc:
            row.update(status="OBJECTIVE_REVIEW_HOLD",reason=_hold_code(exc));continue
        row.update(status="BINDER_AND_CAPACITY_PASS",external_profile_reviewed=True)
        del kw,profile
    if not rows:raise ValueError("FACTORY_READINESS_EMPTY")
    if (_model_state_digest(dict(model.state_dict()))!=before
            or {n:m.training for n,m in model.named_modules()}!=modes
            or {n:p.requires_grad for n,p in model.named_parameters()}!=owners):
        raise RuntimeError("FACTORY_READINESS_MODEL_MUTATION")
    counts={}
    for row in rows:counts[row["status"]]=counts.get(row["status"],0)+1
    body=dict(schema=SCHEMA,dataset_manifest_sha256=manifest,stage=stage,
        architecture_sha256=architecture_digest(model.cfg),model_state_sha256=before,
        max_replay_faces=max_replay_faces,max_steps_per_owner=max_steps_per_owner,
        rows=rows,status_counts=counts,objective_executed=False,optimizer_executed=False,
        training_admission=False,registry_entries_issued=False,gpu_throughput_qualified=False)
    return dict(body,report_sha256=digest_json(body))


def summarize_native_factory_readiness_v8(reports):
    """Join stage reports on source assets, not observation count.

    Missing stage observations remain NOT_MEASURED, not stage failure.
    Each report is one checkpoint-specific snapshot, not proof of temporal
    curriculum survival. Never infer a PASS from a different checkpoint.
    """
    reports=tuple(reports);by_stage={};actors={};man=None
    if not reports:raise ValueError("FACTORY_READINESS_REPORT_EMPTY")
    for report in reports:
        if (not isinstance(report,Mapping) or report.get("schema")!=SCHEMA
                or report.get("report_sha256")!=digest_json({k:v for k,v in report.items() if k!="report_sha256"})
                or report.get("training_admission") is not False
                or report.get("stage") not in STAGES or report["stage"] in by_stage
                or not _pin(report.get("dataset_manifest_sha256"))
                or (man is not None and report["dataset_manifest_sha256"]!=man)):
            raise ValueError("FACTORY_READINESS_REPORT_DRIFT")
        man=report["dataset_manifest_sha256"];stage=report["stage"];by_stage[stage]=report["report_sha256"]
        seen=set()
        for row in report["rows"]:
            asset=row["source_asset_sha256"];family=row["source_family_id"]
            if asset in seen or not _pin(asset):raise ValueError("FACTORY_READINESS_REPORT_ACTOR_DOMAIN")
            seen.add(asset)
            a=actors.setdefault(asset,dict(source_asset_sha256=asset,source_family_id=family,stages={}))
            if a["source_family_id"]!=family:raise ValueError("FACTORY_READINESS_FAMILY_DRIFT")
            a["stages"][stage]=dict(status=row["status"],reason=row["reason"],profile_sha256=row["profile_sha256"])
    rows=[]
    for asset,a in sorted(actors.items()):
        a["stages"]={s:a["stages"].get(s,dict(status="NOT_MEASURED",reason=None,profile_sha256=None)) for s in STAGES}
        rows.append(a)
    body=dict(schema="BUSTED.NativeFactoryStageCoverage.v8.1",dataset_manifest_sha256=man,
        stage_report_sha256s=by_stage,actors=rows,actor_count=len(rows),
        source_family_count=len({a["source_family_id"] for a in rows}),
        temporal_survival_qualified=False,training_admission=False)
    return dict(body,report_sha256=digest_json(body))
