#!/usr/bin/env python3
"""Validate append-only First328 + KayKit SLR source expansion.

This is a manifest identity and provenance gate, NOT a claim that the SLR
Foundry has generated hidden-surface truth or that student training is admitted.
Requires only the Python standard library.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "canonical/corpora/BUSTED_FIRST328_SELECTION_ROSTER_v1.json"
EXTENDED = ROOT / "canonical/corpora/BUSTED_FIRST328_EXPANDED_SLR_ROSTER_v2.json"
AUDIT = ROOT / "canonical/corpora/audits/KAYKIT_CORPUS370_GLB9_NATIVE_STRUCTURAL_AUDIT_v1.json"
PARTS = [
    ROOT / f"canonical/corpora/audits/KAYKIT_37_ADMISSIONS_PART_{index:02}_v1.json"
    for index in range(1, 6)
]


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _check(condition: bool, reason: str) -> None:
    if not condition:
        raise AssertionError(reason)


def validate() -> dict:
    base = _read(BASE)
    extended = _read(EXTENDED)
    audit = _read(AUDIT)
    original = base["sources"]
    combined = extended["sources"]
    _check(len(original) == 328, "SOURCE_BASE_328_DRIFT")
    _check(len(combined) == 337 == extended["source_count"], "EXPANSION_337_DRIFT")
    _check(len({r["source_id"] for r in combined}) == 337, "SOURCE_ID_COLLISION")

    # Every base source retains all original fields and field values. Only
    # separate v2 provenance annotations may be added to DISC03.
    for before, after in zip(original, combined[:328]):
        _check(all(after.get(key) == value for key, value in before.items()),
               f"BASE_SOURCE_CHANGED:{before['source_id']}")

    quaternius = next(r for r in combined if r["source_id"] == "DISC03")
    _check(quaternius.get("source_provider_verified") == "Quaternius", "QUATERNIUS_MISSING")
    _check(quaternius.get("source_pack_id") == "quaternius-zombie-apocalypse-kit",
           "QUATERNIUS_PACK_ALIAS_MISSING")
    _check(quaternius["morphology_lane"] == "MIXED_PACK_SPLIT_ENTITIES",
           "QUATERNIUS_PACK_MUST_SPLIT_ENTITIES")

    added = combined[328:]
    _check(len(added) == 9, "KAYKIT_ADD_NINE_EXACT")
    _check(all(x.get("source_provider") == "KayKit" for x in added), "NON_KAYKIT_ADDITION")
    _check(all(x.get("source_asset_sha256") and len(x["source_asset_sha256"]) == 64
               for x in added), "KAYKIT_SOURCE_SHA_MISSING")
    _check(all(x.get("source_format") == "glb" for x in added), "KAYKIT_CANONICAL_GLB_ONLY")
    _check(all(x.get("training_admitted") is False and x.get("split") is None
               for x in added), "NEW_SOURCE_SPLIT_OR_TRAINING_LEAK")

    all_hashes = [r["source_asset_sha256"] for r in combined if r.get("source_asset_sha256")]
    _check(len(all_hashes) == len(set(all_hashes)), "EXACT_SOURCE_SHA_COLLISION")
    _check(len({x["canonical_subject_group_id"] for x in added}) == 8,
           "CANONICAL_SUBJECT_FAMILY_COLLISION")
    pack_counts = {
        pack: sum(x["source_pack_id"] == pack for x in added)
        for pack in ("kaykit-adventurers", "kaykit-skeletons")
    }
    _check(pack_counts == {"kaykit-adventurers": 5, "kaykit-skeletons": 4},
           "KAYKIT_PACK_COUNTS")
    rogue = [x for x in added if x["source_id"] in ("KK-ADV-ROGUE", "KK-ADV-ROGUE-HOODED")]
    _check(len(rogue) == 2
           and len({x["canonical_subject_group_id"] for x in rogue}) == 1,
           "ROGUE_HOODED_MUST_BE_VARIANT_NOT_NEW_SUBJECT")

    native = audit["records"]
    _check(len(native) == 9, "CORPUS370_NATIVE9_DRIFT")
    _check(audit.get("glb_bytes_match_manifest") is True, "NATIVE_AUDIT_PROVENANCE")
    natives = {x["sha256"]: x for x in native}
    _check(len(natives) == 9, "NATIVE9_SHA_COLLISION")
    for row in added:
        source = natives.get(row["source_asset_sha256"])
        _check(source is not None, f"NATIVE_SOURCE_NOT_FOUND:{row['source_id']}")
        _check(source["pack"] == row["source_pack_id"], "NATIVE_PACK_DRIFT")
        _check(source["skin_joints"] == row["source_technical_audit"]["native_glb_skin_joints"],
               "NATIVE_JOINT_DRIFT")
        _check(source["animations"] == row["source_technical_audit"]["native_glb_animation_clips"],
               "NATIVE_ANIMATION_DRIFT")
        _check(row["source_raw_locator_status"] == "VERIFIED_CORPUS370_SOURCE_BUNDLE_MEMBER",
               "SOURCE_BUNDLE_NOT_HASH_BOUND")

    source_rows = [row for part in PARTS for row in _read(part)["records"]]
    _check(len(source_rows) == 37
           and len({x["source_sha256"] for x in source_rows}) == 37,
           "KAYKIT_37_RAW_CENSUS")
    prior_glbs = [x for x in source_rows if "/Characters/gltf/" in x["original_path"]
                  and x["original_path"].endswith(".glb")]
    prior_fbxs = [x for x in source_rows if "/Characters/fbx/" in x["original_path"]
                  and x["original_path"].endswith(".fbx")]
    props = [x for x in source_rows if "/Assets/fbx/" in x["original_path"]]
    _check((len(prior_glbs), len(prior_fbxs), len(props)) == (5, 5, 27),
           "KAYKIT_5_GLB_5_FBX_27_PROPS")
    selected_adventurer_shas = {x["source_asset_sha256"] for x in added
                              if x["source_pack_id"] == "kaykit-adventurers"}
    _check(selected_adventurer_shas == {x["source_sha256"] for x in prior_glbs},
           "ADVENTURERS_BUNDLE_VS_OLD_CORPUS_SHA_MISMATCH")

    def normalize(filename: str) -> str:
        return "".join(c for c in Path(filename).stem.lower() if c.isalnum())

    _check({normalize(x["original_path"]) for x in prior_fbxs}
           == {normalize(x["original_path"]) for x in prior_glbs},
           "FBX_GLB_TRANSPORTS_NOT_MATCHED")
    _check(all(x.get("decision") == "ADMIT_GEOMETRY_ONLY" for x in props),
           "PROP_MISCLASSIFIED_AS_CHARACTER")
    _check(extended["deduplication"]["raw_hash_crosscheck_against_first328_incomplete"]
           is True, "CROSS_PROVIDER_UNKNOWN_RAW_SHA_MUST_REMAIN_DISCLOSED")
    return {
        "status": "PASS",
        "base_sources": 328,
        "expanded_sources": 337,
        "kaykit_source_assets": 9,
        "kaykit_unique_subject_families": 8,
        "adventurer_glbs": 5,
        "skeleton_glbs": 4,
        "excluded_fbx_transports": 5,
        "auxiliary_props_not_counted": 27,
        "quaternius_pack_source": "DISC03",
        "training_admission": False,
    }


if __name__ == "__main__":
    print(json.dumps(validate(), indent=2, sort_keys=True))
