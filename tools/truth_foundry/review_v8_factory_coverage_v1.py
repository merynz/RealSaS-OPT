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
