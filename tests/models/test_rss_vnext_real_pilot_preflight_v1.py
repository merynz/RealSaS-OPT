"""Synthetic-only CLI/receipt regression; never a real-source training claim."""
from dataclasses import asdict
from hashlib import sha256
import json

import pytest
from models.rss_vnext.product_real_pilot_cohort_v1 import (
    SCHEMA, EVIDENCE_SCHEMA, RealPilotAssetV1, VALID_TEACHERS,
)
from tools.training.busted_real_pilot_preflight_v1 import inspect_pilot, load_assets, read_json


def digest(value):
    return sha256(value.encode("utf-8")).hexdigest()


@pytest.fixture
def synthetic_manifest(tmp_path):
    rows = []
    for i in range(300):
        source_id = f"synthetic_{i}"
        source = digest(source_id)
        split = "TRAIN" if i < 298 else "VAL" if i == 298 else "UNSEEN_TEST"
        families = sorted(VALID_TEACHERS)
        directory = tmp_path / source_id
        directory.mkdir()
        receipts = {}
        for kind in ("license", "native", "render"):
            evidence = {"schema": EVIDENCE_SCHEMA, "kind": kind.upper(),
                        "source_id": source_id, "source_asset_sha256": source,
                        "decision": "APPROVED_SOURCE_VERIFICATION",
                        "reviewer": "SYNTHETIC_TEST_ONLY", "reviewed_at": "fixture"}
            if kind == "render":
                evidence["qualified_teacher_families"] = families
            raw = json.dumps(evidence).encode("utf-8")
            (directory / (kind + ".json")).write_bytes(raw)
            receipts[kind + "_receipt_sha256"] = sha256(raw).hexdigest()
        asset = RealPilotAssetV1(source_id=source_id, source_asset_sha256=source,
                    original_front_sha256=digest(source_id + "front"),
                    original_back_sha256=digest(source_id + "back"),
                    lineage_group=source_id, split=split, teacher_families=tuple(families),
                    **receipts)
        row = asdict(asset)
        row["teacher_families"] = families
        rows.append(row)
    return {"schema": SCHEMA, "assets": rows}, tmp_path


def test_preflight_reports_family_coverage_without_training_admission(synthetic_manifest):
    manifest, root = synthetic_manifest
    report = inspect_pilot(manifest, root)
    assert report["cohort"]["source_evidence_bytes_verified"] is True
    assert report["cohort"]["train_assets"] == 298
    assert report["cohort"]["val_assets"] == 1
    assert report["cohort"]["unseen_test_assets"] == 1
    assert report["all_declared_e_exposure_feasible"] is True
    assert report["actual_e_plan_supplied"] is False
    assert report["training_admission"] is False
    assert report["foundry_loader_execution_verified"] is False
    assert report["source_geometry_image_tensor_bytes_verified"] is False


def test_preflight_refuses_mutated_receipt_and_split_leak(synthetic_manifest):
    manifest, root = synthetic_manifest
    (root / "synthetic_0" / "native.json").write_text("{}")
    with pytest.raises(ValueError, match="SOURCE_EVIDENCE_SHA_DRIFT"):
        inspect_pilot(manifest, root)
    manifest["assets"][-1]["lineage_group"] = manifest["assets"][0]["lineage_group"]
    with pytest.raises(ValueError, match="LINEAGE_LEAK_BETWEEN_SPLITS"):
        inspect_pilot(manifest, root)


def test_preflight_requires_explicit_manifest_fields_and_unique_json_keys(synthetic_manifest):
    manifest, root = synthetic_manifest
    del manifest["assets"][0]["noai_review"]
    with pytest.raises(ValueError, match="EXACT_ASSET_SCHEMA_REQUIRED"):
        load_assets(manifest)
    path = root / "duplicate.json"
    path.write_text('{"schema":"a","schema":"b"}')
    with pytest.raises(ValueError, match="DUPLICATE_JSON_KEY"):
        read_json(path)
