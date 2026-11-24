"""Read-only admission inventory for the user's real pilot manifest.

This is not a Foundry converter, sampler, tensor loader or training command.
It verifies the declared cohort and source receipt bytes using the mainline
gates and reports E phase exposure feasibility separately from launch proof.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, fields
import json
from pathlib import Path
import sys

from models.rss_vnext.product_real_pilot_cohort_v1 import (
    SCHEMA, SPLITS, VALID_TEACHERS, RealPilotAssetV1,
    qualify_real_pilot_cohort_v1, verify_pilot_source_evidence_v1,
)
from models.rss_vnext.product_e_execution_evidence_v1 import preflight_e_cohort_exposure_v1

STAGES = (
    "MSTAR_GEOMETRY_BOOTSTRAP", "IRIS_GEOMETRY_SLR_GRAPHICS",
    "AXIS_MIRA_MSTAR_BINDING", "SOURCE_POSED_CONSEQUENCE",
    "FULL_SHARED_H_FINETUNE",
)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("PILOT_PREFLIGHT_DUPLICATE_JSON_KEY:" + key)
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def load_assets(manifest):
    if type(manifest) is not dict or set(manifest) != {"schema", "assets"} or manifest["schema"] != SCHEMA:
        raise ValueError("PILOT_PREFLIGHT_MANIFEST_SCHEMA")
    rows = manifest["assets"]
    if type(rows) is not list or not 300 <= len(rows) <= 400:
        raise ValueError("PILOT_PREFLIGHT_REQUIRES_300_TO_400_SOURCES")
    keys = {field.name for field in fields(RealPilotAssetV1)}
    result = []
    for row in rows:
        if type(row) is not dict or set(row) != keys or type(row["teacher_families"]) is not list:
            raise ValueError("PILOT_PREFLIGHT_EXACT_ASSET_SCHEMA_REQUIRED")
        result.append(RealPilotAssetV1(**{**row, "teacher_families": tuple(row["teacher_families"])}))
    return tuple(result)


def inspect_pilot(manifest, receipt_root, *, phase_plan=None):
    assets = load_assets(manifest)
    cohort = qualify_real_pilot_cohort_v1(assets)
    cohort = verify_pilot_source_evidence_v1(assets, receipt_root, cohort)
    index = {a.source_id: a for a in assets}
    if phase_plan is not None:
        if type(phase_plan) is not dict or set(phase_plan) != set(STAGES):
            raise ValueError("PILOT_PREFLIGHT_EXACT_E_PLAN_REQUIRED")
        for plan in phase_plan.values():
            if type(plan) is not dict or set(plan) != {"planned_optimizer_steps", "accumulation_steps"}:
                raise ValueError("PILOT_PREFLIGHT_E_PLAN_SCHEMA")
    counts = {}
    for split in SPLITS:
        c = Counter(family for asset in assets if asset.split == split for family in asset.teacher_families)
        counts[split] = {family: c[family] for family in sorted(VALID_TEACHERS)}
    phases = {}
    for stage in STAGES:
        # Minimum one full TRAIN exposure is used ONLY to inspect family
        # feasibility when an actual user plan is not yet supplied.
        params = (phase_plan[stage] if phase_plan is not None else
                  {"planned_optimizer_steps": cohort.train_assets, "accumulation_steps": 1})
        try:
            preflight_e_cohort_exposure_v1(stage=stage, source_index=index, **params)
        except ValueError as exc:
            phases[stage] = {"feasible": False, "blocker": str(exc)}
        else:
            phases[stage] = {"feasible": True, "blocker": None}
    return {
        "schema": "RealSaS.RSSvNext.RealPilotReadOnlyPreflight.v1",
        "cohort": asdict(cohort),
        "teacher_family_coverage_by_split": counts,
        "actual_e_plan_supplied": phase_plan is not None,
        "e_exposure_feasibility": phases,
        "all_declared_e_exposure_feasible": all(p["feasible"] for p in phases.values()),
        "source_geometry_image_tensor_bytes_verified": False,
        "source_receipt_issuer_independently_verified": False,
        "stationary_d_registry_verified": False,
        "foundry_loader_execution_verified": False,
        "gpu_training_verified": False,
        "training_admission": False,
        "product_release_admission": False,
        "scope": "COHORT_AND_SOURCE_RECEIPT_BYTES_AND_DECLARED_EXPOSURE_ONLY",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--receipt-root", required=True, type=Path)
    parser.add_argument("--e-plan", type=Path)
    args = parser.parse_args()
    try:
        report = inspect_pilot(read_json(args.manifest), args.receipt_root,
                              phase_plan=read_json(args.e_plan) if args.e_plan else None)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(json.dumps({"status": "PILOT_PREFLIGHT_REJECTED", "blocker": str(exc),
                          "training_admission": False}, ensure_ascii=True), file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["all_declared_e_exposure_feasible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
