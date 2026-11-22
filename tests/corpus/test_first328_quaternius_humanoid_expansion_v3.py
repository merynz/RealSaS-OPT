"""Quaternius humanoid append-only roster: identity and source-admission gates."""
from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "canonical/corpora/BUSTED_FIRST328_EXPANDED_SLR_ROSTER_v2.json"
V3 = ROOT / "canonical/corpora/BUSTED_FIRST328_EXPANDED_QUATERNIUS_HUMANOID_ROSTER_v3.json"

def test_quaternius_append_only_roster_and_no_teacher_promotion():
    v2 = json.loads(V2.read_text(encoding="utf-8"))
    v3 = json.loads(V3.read_text(encoding="utf-8"))
    original, combined = v2["sources"], v3["sources"]
    assert len(original) == 337
    assert v3["source_count"] == 440 == len(combined)
    assert combined[:337] == original
    assert len(set(x["source_id"] for x in combined)) == 440
    added = combined[337:]
    assert len(added) == 103
    assert all(x["source_provider"] == "Quaternius" for x in added)
    assert all(x["source_drive_folder_url"].startswith("https://drive.google.com/drive/folders/")
               for x in added)
    assert all(x["training_admitted"] is False and x["split"] is None for x in added)
    assert all(x["rig_skin_motion_truth"] == "NOT_REPLAYED" for x in added)
    assert all(x["slr_truth"] == "NOT_GENERATED" for x in added)
    assert len({x["canonical_subject_group_id"] for x in added}) == 99

    hashes = [x["source_asset_sha256"] for x in combined if x.get("source_asset_sha256")]
    assert len(hashes) == len(set(hashes))
    assert sum(x["source_byte_audit_status"] == "SOURCE_BYTES_SHA256_CHECKED" for x in added) == 8

    by_stem = {(x["source_pack_id"], x["source_variant_id"]): x for x in added}
    pack = "quaternius-ultimate-animated-character"
    for variant, canonical in (
        ("Ninja_Sand", "Ninja_Male"),
        ("Ninja_Sand_Female", "Ninja_Female"),
        ("Soldier_Male", "BlueSoldier_Male"),
        ("Soldier_Female", "BlueSoldier_Female"),
    ):
        a, b = by_stem[(pack, variant)], by_stem[(pack, canonical)]
        assert a["canonical_subject_group_id"] == b["canonical_subject_group_id"]
        assert a["source_asset_sha256"] != b["source_asset_sha256"]

    assert ("quaternius-platformer-kit", "Character_Gun") not in by_stem
    assert next(x for x in combined if x["source_id"] == "DISC03")["source_pack_id"] == "quaternius-zombie-apocalypse-kit"
