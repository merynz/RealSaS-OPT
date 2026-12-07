from __future__ import annotations

"""Review-only V8 Foundry coverage inventory. Never creates registry entries.

The existing Foundry authority and actual trainer admission remain normative.
A status supplied by a caller is not a verified source receipt.
"""
import json
from pathlib import Path
from collections.abc import Mapping

DRAFT_PATH=Path(__file__).resolve().parents[2]/"canonical"/"TRUTH_FOUNDRY_V8_STANDARDIZATION_DRAFT.json"


def load_v8_standardization_draft_v1(path=DRAFT_PATH):
    with Path(path).open(encoding="utf-8") as f:
        contract=json.load(f)
    if (contract.get("schema")!="BUSTED.TruthFoundry.V8StandardizationDraft.v1"
            or contract.get("status")!="DRAFT_NOT_ACTIVE_NOT_FACTORY_FREEZE"
            or any(contract.get(k) is not False for k in
                ("writer_mints_qualification","training_admission","legacy_Mstar_transfer_for_v8",
                 "mandatory_dense_component_fields"))):
        raise ValueError("FACTORY_V8_DRAFT_AUTHORITY")
    rows=contract["stages"]
    if [r["id"] for r in rows]!=[f"F{i:02d}" for i in range(17)]:
        raise ValueError("FACTORY_V8_DRAFT_STAGE_COVERAGE")
    channels=[c for row in rows for c in row["channels"]]
    if len(channels)!=len(set(channels)):
        raise ValueError("FACTORY_V8_DRAFT_DUPLICATE_CHANNEL")
    known=set(channels)
    terms=[]
    for route in contract["native_objective_routes"]:
        if not route["terms"] or not route["channels"] or not set(route["channels"])<=known:
            raise ValueError("FACTORY_V8_DRAFT_ROUTE_DOMAIN")
        terms.extend(route["terms"])
    if len(terms)!=len(set(terms)) or set(terms)&set(contract["legacy_native_weight_fields"]):
        raise ValueError("FACTORY_V8_DRAFT_DUPLICATE_OBJECTIVE")
    profiles=contract["profiles"]
    if len({p["id"] for p in profiles})!=len(profiles) or any(
            not p["required"] or not set(p["required"])<=known for p in profiles):
        raise ValueError("FACTORY_V8_DRAFT_PROFILE_DOMAIN")
    policy=contract.get("coverage_inventory_policy",{})
    derived=policy.get("model_derived_channels",[])
    if len(set(derived))!=len(derived) or not set(derived)<=known:
        raise ValueError("FACTORY_V8_DRAFT_DERIVED_CHANNEL_DOMAIN")
    by_id={p["id"]:p for p in profiles}
    for p in profiles:
        for parent in p.get("inherits_required_profiles",[]):
            if parent==p["id"] or parent not in by_id or not set(by_id[parent]["required"])<=set(p["required"]):
                raise ValueError("FACTORY_V8_DRAFT_INHERITED_PROFILE_DOMAIN")
    return contract


def review_v8_factory_coverage_v1(channel_status,*,contract=None):
    """Per-profile reported source coverage, explicitly not training readiness.

    Unknown/absent channels stay unknown. No inferred negatives or receipt
    issuance. Actual trainers must independently validate content and hashes.
    """
    c=load_v8_standardization_draft_v1() if contract is None else contract
    channels={x for row in c["stages"] for x in row["channels"]}
    if (not isinstance(channel_status,Mapping) or not set(channel_status)<=channels
            or any(v not in c["status_values"] for v in channel_status.values())):
        raise ValueError("FACTORY_V8_DRAFT_STATUS_DOMAIN")
    status={k:channel_status.get(k,"UNKNOWN") for k in sorted(channels)}
    profiles={}
    derived=set(c.get("coverage_inventory_policy",{}).get("model_derived_channels",[]))
    for p in c["profiles"]:
        missing={k:status[k] for k in p["required"] if status[k]!="QUALIFIED"}
        source_missing={k:v for k,v in missing.items() if k not in derived}
        model_missing={k:v for k,v in missing.items() if k in derived}
        profiles[p["id"]]=dict(required_channels=p["required"],reported_missing=missing,
            reported_source_coverage_complete=not missing, # legacy all-input summary
            reported_source_prerequisites_complete=not source_missing,
            reported_source_missing=source_missing,reported_model_input_missing=model_missing,
            reported_model_inputs_complete=not model_missing,
            derived_model_receipt_required=p.get("derived_receipt"),
            training_admission=False)
    return dict(schema="BUSTED.TruthFoundry.V8CoverageReview.v1",
        authority="CALLER_REPORTED_COVERAGE_NOT_INDEPENDENT_QUALIFICATION",
        channel_status=status,profiles=profiles,
        native_objectives={t:dict(condition=r["condition"],
            reported_missing={k:status[k] for k in r["channels"] if status[k]!="QUALIFIED"})
            for r in c["native_objective_routes"] for t in r["terms"]},
        training_admission=False,registry_entries_issued=False,factory_frozen=False)



# Transport/inventory only. Neither worker rows nor their reducer mint F00/F16.
WORKER_SHARDS=("A","B","C","D")
WORKER_SCOPE_SCHEMA="BUSTED.V8FactoryWorkerScope.v1"
WORKER_REPORT_SCHEMA="BUSTED.V8FactoryWorkerReport.v1"


def _sha(v):
    return type(v) is str and len(v)==64 and all(c in "0123456789abcdef" for c in v)


def _git_sha(v):
    return type(v) is str and len(v)==40 and all(c in "0123456789abcdef" for c in v)


def _name(v):
    return type(v) is str and bool(v) and v==v.strip()


def _digest(v):
    import hashlib
    return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def build_v8_worker_scope_v1(*,manifest_sha256,repository_commit,assignments,contract=None):
    """Coordinator pins one assignment scope; not an F00 rights/family review.

    Assignments carry actor_key, source_asset_sha256 (native scene asset,
    not archive), family_key, split and shard. Family cannot cross splits;
    repeated assets/actors cannot be counted twice. Scope can contain zero
    work for a shard but is never empty globally.
    """
    c=load_v8_standardization_draft_v1() if contract is None else contract
    if not _sha(manifest_sha256) or not _git_sha(repository_commit):
        raise ValueError("FACTORY_WORKER_SCOPE_IDENTITY")
    rows=[];actors=set();assets=set();families={}
    for a in assignments:
        if (not isinstance(a,Mapping) or set(a)!={"actor_key","source_asset_sha256","family_key","split","shard"}
                or not _name(a["actor_key"]) or not _name(a["family_key"])
                or not _sha(a["source_asset_sha256"]) or a["split"] not in ("TRAIN","VAL","UNSEEN_TEST")
                or a["shard"] not in WORKER_SHARDS):
            raise ValueError("FACTORY_WORKER_SCOPE_ROW")
        if a["actor_key"] in actors or a["source_asset_sha256"] in assets:
            raise ValueError("FACTORY_WORKER_SCOPE_DUPLICATE")
        if families.setdefault(a["family_key"],a["split"])!=a["split"]:
            raise ValueError("FACTORY_WORKER_SCOPE_FAMILY_LEAK")
        actors.add(a["actor_key"]);assets.add(a["source_asset_sha256"]);rows.append(dict(a))
    if not rows:raise ValueError("FACTORY_WORKER_SCOPE_EMPTY")
    body=dict(schema=WORKER_SCOPE_SCHEMA,dataset_manifest_sha256=manifest_sha256,
        repository_commit=repository_commit,contract_sha256=_digest(c),
        assignments=sorted(rows,key=lambda a:a["actor_key"]),shards=list(WORKER_SHARDS),
        source_review_issued=False,training_admission=False)
    return dict(body,scope_sha256=_digest(body))


def _verify_worker_scope(scope,c):
    expected=build_v8_worker_scope_v1(manifest_sha256=scope["dataset_manifest_sha256"],
        repository_commit=scope["repository_commit"],assignments=scope["assignments"],contract=c)
    if scope!=expected:raise ValueError("FACTORY_WORKER_SCOPE_DRIFT")
    return {a["actor_key"]:a for a in expected["assignments"]}


def build_v8_worker_report_v1(*,scope,shard,rows,contract=None):
    """Worker reports source candidates and evidence references, never qualification.

    rows: actor_key, source_asset_sha256, channels. Each channel status is
    CANDIDATE/UNKNOWN/UNAVAILABLE/REJECTED. CANDIDATE requires nonempty
    evidence SHA pins. Missing channels are UNKNOWN; missing actor rows
    remain NOT_REPORTED in the reducer. Model-derived channels are not a
    source-standardization worker responsibility. Digests bind references,
    not the existence or correctness of the files they name.
    """
    c=load_v8_standardization_draft_v1() if contract is None else contract
    assigned=_verify_worker_scope(scope,c)
    if shard not in WORKER_SHARDS:raise ValueError("FACTORY_WORKER_SHARD")
    channels={x for stage in c["stages"] for x in stage["channels"]}
    channels-=set(c["coverage_inventory_policy"]["model_derived_channels"])|{"qualification"}
    result=[];seen=set()
    for r in rows:
        if (not isinstance(r,Mapping) or set(r)!={"actor_key","source_asset_sha256","channels"}
                or not _name(r["actor_key"]) or r["actor_key"] not in assigned or r["actor_key"] in seen
                or assigned[r["actor_key"]]["shard"]!=shard
                or assigned[r["actor_key"]]["source_asset_sha256"]!=r["source_asset_sha256"]
                or not isinstance(r["channels"],Mapping) or not set(r["channels"])<=channels):
            raise ValueError("FACTORY_WORKER_REPORT_ACTOR")
        seen.add(r["actor_key"]);clean={}
        for name,e in r["channels"].items():
            if (not isinstance(e,Mapping) or set(e)!={"status","evidence_sha256","reason"}
                    or e["status"] not in ("CANDIDATE","UNKNOWN","UNAVAILABLE","REJECTED")
                    or type(e["evidence_sha256"]) is not list
                    or any(not _sha(x) for x in e["evidence_sha256"])
                    or len(set(e["evidence_sha256"]))!=len(e["evidence_sha256"])
                    or (e["status"]=="CANDIDATE" and (not e["evidence_sha256"] or e["reason"] is not None))
                    or (e["status"]!="CANDIDATE" and not _name(e["reason"]))):
                raise ValueError("FACTORY_WORKER_CHANNEL_EVIDENCE")
            clean[name]=dict(status=e["status"],evidence_sha256=sorted(e["evidence_sha256"]),reason=e["reason"])
        result.append(dict(actor_key=r["actor_key"],source_asset_sha256=r["source_asset_sha256"],channels=clean))
    body=dict(schema=WORKER_REPORT_SCHEMA,scope_sha256=scope["scope_sha256"],
        shard=shard,rows=sorted(result,key=lambda r:r["actor_key"]),
        qualification_issued=False,training_admission=False)
    return dict(body,report_sha256=_digest(body))


def reduce_v8_worker_reports_v1(*,scope,reports,contract=None):
    """Join actor-shard reports; count source candidate coverage, NOT fit eligibility.

    One latest complete snapshot per shard. Reruns replace that shard snapshot;
    do not add historic snapshots. Missing actors/rows and VAL/TEST never count
    toward TRAIN candidate coverage. An actor with 39 renders still counts once.
    Actual independent registry and objective binders own qualified counts.
    """
    c=load_v8_standardization_draft_v1() if contract is None else contract
    assigned=_verify_worker_scope(scope,c);reports_by_shard={};by_actor={}
    for r in reports:
        expected=build_v8_worker_report_v1(scope=scope,shard=r["shard"],rows=r["rows"],contract=c)
        if r!=expected:raise ValueError("FACTORY_WORKER_REPORT_DRIFT")
        if r["shard"] in reports_by_shard:raise ValueError("FACTORY_WORKER_REPORT_DUPLICATE_SHARD")
        reports_by_shard[r["shard"]]=r["report_sha256"]
        by_actor.update({x["actor_key"]:x for x in r["rows"]})
    source_channels=sorted({x for s in c["stages"] for x in s["channels"]}
        -set(c["coverage_inventory_policy"]["model_derived_channels"])-{"qualification"})
    split_names=("TRAIN","VAL","UNSEEN_TEST")
    counts={s:{k:dict(CANDIDATE=0,UNKNOWN=0,UNAVAILABLE=0,REJECTED=0,NOT_REPORTED=0)
        for k in source_channels} for s in split_names}
    rows=[];profile_candidates={p["id"]:[] for p in c["profiles"]}
    for key,a in sorted(assigned.items()):
        report=by_actor.get(key)
        statuses={k:(report["channels"].get(k,{}).get("status","UNKNOWN") if report else "NOT_REPORTED")
            for k in source_channels}
        for k,v in statuses.items():counts[a["split"]][k][v]+=1
        for p in c["profiles"]:
            req=set(p["required"])-set(c["coverage_inventory_policy"]["model_derived_channels"])
            if a["split"]=="TRAIN" and req and all(statuses.get(k)=="CANDIDATE" for k in req):
                profile_candidates[p["id"]].append(key)
        rows.append(dict(**a,reported=report is not None,source_channel_status=statuses))
    body=dict(schema="BUSTED.V8FactoryWorkerCoverage.v1",scope_sha256=scope["scope_sha256"],
        shard_report_sha256s=reports_by_shard,rows=rows,
        assigned_actor_count=len(assigned),reported_actor_count=len(by_actor),
        missing_actor_keys=sorted(set(assigned)-set(by_actor)),
        split_counts={s:sum(a["split"]==s for a in assigned.values()) for s in split_names},
        channel_counts_by_split=counts,
        train_source_profile_candidate_counts={k:len(v) for k,v in profile_candidates.items()},
        train_source_profile_candidate_actor_keys=profile_candidates,
        qualified_expert_supervision_counts=None,qualification_issued=False,training_admission=False)
    return dict(body,coverage_sha256=_digest(body))
