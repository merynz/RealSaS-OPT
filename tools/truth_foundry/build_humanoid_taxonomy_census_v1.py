from __future__ import annotations

"""Humanoid v1 source-driven taxonomy census.

Two strictly separate lanes:
  (1) Source names from real native/forensic CSV are CANDIDATE HINTS.
  (2) Reviewed labels from licensed sources are candidate semantic vocabulary
      entries, but this census does NOT verify the underlying receipt bytes.

Never infer positive vertex/bone semantics from material names, joint names,
gltf component membership, or static skin proximity. Missing == UNKNOWN.
The result is an inventory; it is deliberately not an optimizer admission.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any

SCHEMA = "BUSTED.HumanoidTaxonomyCensus.v1"
REVIEW_SCHEMA = "BUSTED.HumanoidQualifiedSemanticSource.v1"
KINDS = frozenset(("BODY", "AUXILIARY"))
RESERVED = frozenset(("unknown", "background", "unlabeled"))
GENERIC_NAME_STEMS = frozenset((
    "bone", "mesh", "node", "joint", "material", "cube", "cylinder",
    "sphere", "icosphere", "object", "root", "default", "def", "bip",
    "mixamorig", "uv", "checker", "grid", "rig", "primitive",
))
NAME_PATTERN = re.compile(r"^[a-z][a-z0-9_]{1,63}$")
SHA_PATTERN = re.compile(r"^[0-9a-f]{64}$")
TOKEN_PATTERN = re.compile(r"[a-zA-Z]+(?:[0-9]+)?")

def _sha(value: Any) -> bool:
    return type(value) is str and SHA_PATTERN.fullmatch(value) is not None

def _read_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as stream:
        for lineno, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"INVALID_SEMANTIC_JSONL:{path}:{lineno}") from exc
            if type(value) is not dict:
                raise ValueError(f"INVALID_SEMANTIC_OBJECT:{path}:{lineno}")
            yield value

def _hint_stems(value: str) -> set[str]:
    # Non-authoritative statistics ONLY. Do not use these as training targets.
    suffix = str(value).split(":")[-1]
    words = TOKEN_PATTERN.findall(suffix.replace("_", " "))
    out = set()
    for word in words:
        stem = re.sub(r"[0-9]+$", "", word.lower())
        if len(stem) >= 3 and stem not in GENERIC_NAME_STEMS:
            out.add(stem)
    return out

def collect_native_hints(paths: list[Path]) -> list[dict]:
    evidence: dict[str, set[str]] = defaultdict(set)
    mentions: Counter[str] = Counter()
    for path in paths:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not {"source_id"} <= set(reader.fieldnames or []):
                raise ValueError(f"HINT_CSV_SOURCE_ID_REQUIRED:{path}")
            columns = [x for x in (
                "joint_name", "mesh_name", "source_mesh_name",
                "source_material_name", "material_name",
            ) if x in (reader.fieldnames or [])]
            if not columns:
                raise ValueError(f"HINT_CSV_NAME_COLUMNS_REQUIRED:{path}")
            for row in reader:
                source_id = row.get("source_id", "").strip()
                if not source_id:
                    continue
                stems = set()
                for column in columns:
                    if row.get(column):
                        stems |= _hint_stems(row[column])
                for stem in stems:
                    mentions[stem] += 1
                    evidence[stem].add(source_id)
    return [
        {"stem": stem, "distinct_source_ids": len(ids),
         "observed_rows": mentions[stem], "authority": "SOURCE_NAME_HINT_ONLY"}
        for stem, ids in sorted(
            evidence.items(), key=lambda kv: (-len(kv[1]), -mentions[kv[0]], kv[0])
        )
    ]

def collect_reviewed_sources(paths: list[Path], *, minimum_sources: int) -> dict:
    if minimum_sources < 2:
        raise ValueError("SEMANTIC_MINIMUM_INDEPENDENT_SOURCES_AT_LEAST_TWO")
    seen_sources: set[str] = set()
    groups: dict[tuple[str, str], set[str]] = defaultdict(set)
    sources: dict[tuple[str, str], set[str]] = defaultdict(set)
    vertices: Counter[tuple[str, str]] = Counter()
    joints: Counter[tuple[str, str]] = Counter()
    receipts: set[str] = set()
    rows = 0
    for path in paths:
        for row in _read_jsonl(path):
            rows += 1
            required = ("source_id", "source_asset_sha256", "lineage_group",
                        "license_receipt_sha256", "semantic_review_receipt_sha256",
                        "review_status", "classes")
            if row.get("schema") != REVIEW_SCHEMA or any(k not in row for k in required):
                raise ValueError("SEMANTIC_REVIEW_SCHEMA_OR_FIELDS_INVALID")
            sid = row["source_id"]
            group = row["lineage_group"]
            if (not isinstance(sid, str) or not sid or sid in seen_sources
                    or not isinstance(group, str) or not group
                    or any(not _sha(row[key]) for key in (
                        "source_asset_sha256", "license_receipt_sha256",
                        "semantic_review_receipt_sha256"
                    ))
                    or row["review_status"] != "SOURCE_NATIVE_SEMANTICS_REVIEWED"
                    or not isinstance(row["classes"], list)):
                raise ValueError(f"SEMANTIC_REVIEW_UNQUALIFIED_OR_DUPLICATED:{sid}")
            seen_sources.add(sid)
            receipts.add(row["semantic_review_receipt_sha256"])
            in_asset: set[tuple[str, str]] = set()
            for cls in row["classes"]:
                if not isinstance(cls, dict):
                    raise ValueError("SEMANTIC_CLASS_NOT_OBJECT")
                label = cls.get("label")
                kind = cls.get("kind")
                cv = cls.get("qualified_vertex_count")
                cj = cls.get("qualified_joint_count")
                digest = cls.get("source_evidence_sha256")
                if (type(label) is not str or not NAME_PATTERN.fullmatch(label)
                        or label in RESERVED or kind not in KINDS
                        or type(cv) is not int or type(cj) is not int
                        or cv < 0 or cj < 0 or cv + cj == 0
                        or not _sha(digest) or (kind, label) in in_asset):
                    raise ValueError(f"SEMANTIC_CLASS_INVALID:{sid}:{label}")
                in_asset.add((kind, label))
                groups[(kind, label)].add(group)
                sources[(kind, label)].add(sid)
                vertices[(kind, label)] += cv
                joints[(kind, label)] += cj
    ranked = sorted(groups, key=lambda k: (
        -len(groups[k]), -len(sources[k]), -(vertices[k] + joints[k]), k
    ))
    entries = [
        {"kind": kind, "label": label, "independent_lineage_groups": len(groups[k]),
         "distinct_sources": len(sources[k]), "reviewed_vertices": vertices[k],
         "reviewed_joints": joints[k],
         "statistical_minimum_met": len(groups[k]) >= minimum_sources,
         "authority": "REVIEWED_METADATA_RECEIPT_BYTES_NOT_INDEPENDENTLY_VERIFIED"}
        for k in ranked for kind, label in [k]
    ]
    return {"source_records": rows, "distinct_sources": len(seen_sources),
            "distinct_review_receipts": len(receipts),
            "minimum_independent_lineage_groups": minimum_sources,
            "classes": entries}

def build_census(*, hint_csv: list[Path], reviewed_jsonl: list[Path],
                 minimum_sources: int = 2, maximum_classes: int = 21) -> dict:
    if not 2 <= maximum_classes <= 64:
        raise ValueError("SEMANTIC_TAXONOMY_CAP_INVALID")
    hints = collect_native_hints(hint_csv)
    reviewed = collect_reviewed_sources(reviewed_jsonl, minimum_sources=minimum_sources)
    eligible = [x for x in reviewed["classes"] if x["statistical_minimum_met"]]
    return {
        "schema": SCHEMA,
        "candidate_name_hints": hints,
        "reviewed_semantic_statistics": reviewed,
        "maximum_target_classes": maximum_classes,
        "statistically_supported_class_count": len(eligible),
        "proposed_classes": eligible[:maximum_classes],
        "unselected_supported_classes": max(0, len(eligible) - maximum_classes),
        "taxonomy_status": (
            "UNQUALIFIED_CANDIDATE_NO_REVIEWED_SEMANTICS"
            if not reviewed["source_records"]
            else "STATISTICS_ONLY_REQUIRES_SOURCE_BYTE_AND_LICENSE_AUDIT"
        ),
        "training_admission": False,
        "note": (
            "No artificial class padding to 20/21. Source-native names cannot "
            "be promoted to semantic truth. A separate foundry court must "
            "verify each actual receipt byte, exact vertex/joint addresses, "
            "rights and split before any optimizer target is authorized."
        ),
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--hint-csv", type=Path, action="append", default=[])
    parser.add_argument("--reviewed-jsonl", type=Path, action="append", default=[])
    parser.add_argument("--min-independent-sources", type=int, default=2)
    parser.add_argument("--max-classes", type=int, default=21)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result = build_census(
        hint_csv=args.hint_csv, reviewed_jsonl=args.reviewed_jsonl,
        minimum_sources=args.min_independent_sources,
        maximum_classes=args.max_classes,
    )
    output = json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(output, encoding="utf-8")
    print(json.dumps({
        "schema": result["schema"],
        "native_name_hint_stems": len(result["candidate_name_hints"]),
        "reviewed_sources": result["reviewed_semantic_statistics"]["distinct_sources"],
        "supported_classes": result["statistically_supported_class_count"],
        "training_admission": False,
    }, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
