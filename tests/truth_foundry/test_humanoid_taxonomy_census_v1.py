from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.truth_foundry.build_humanoid_taxonomy_census_v1 import (
    REVIEW_SCHEMA, build_census,
)

H = "a" * 64

class HumanoidTaxonomyCensusTests(unittest.TestCase):
    def test_source_name_hints_cannot_become_training_truth(self):
        with TemporaryDirectory() as root:
            csv_path = Path(root) / "scene.csv"
            with csv_path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=(
                    "source_id", "mesh_name", "joint_name"
                ))
                writer.writeheader()
                writer.writerow({
                    "source_id": "asset1", "mesh_name": "Cloth_Skirt",
                    "joint_name": "Skirt_L_01",
                })
                writer.writerow({
                    "source_id": "asset2", "mesh_name": "Cloth_Skirt",
                    "joint_name": "Skirt_R_01",
                })
            result = build_census(hint_csv=[csv_path], reviewed_jsonl=[])
            hints = {x["stem"]: x for x in result["candidate_name_hints"]}
            self.assertEqual(hints["skirt"]["distinct_source_ids"], 2)
            self.assertEqual(result["statistically_supported_class_count"], 0)
            self.assertEqual(result["proposed_classes"], [])
            self.assertFalse(result["training_admission"])

    def test_independence_counts_lineage_not_repeated_assets(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "reviewed.jsonl"
            rows = []
            for ident, lineage in (("a", "family_1"), ("b", "family_1"), ("c", "family_2")):
                rows.append({
                    "schema": REVIEW_SCHEMA,
                    "source_id": ident,
                    "source_asset_sha256": H,
                    "lineage_group": lineage,
                    "license_receipt_sha256": H,
                    "semantic_review_receipt_sha256": H,
                    "review_status": "SOURCE_NATIVE_SEMANTICS_REVIEWED",
                    "classes": [{
                        "label": "cape", "kind": "AUXILIARY",
                        "qualified_vertex_count": 100,
                        "qualified_joint_count": 3,
                        "source_evidence_sha256": H,
                    }],
                })
            path.write_text("\n".join(json.dumps(x) for x in rows), encoding="utf-8")
            result = build_census(hint_csv=[], reviewed_jsonl=[path])
            record = result["proposed_classes"][0]
            self.assertEqual(record["independent_lineage_groups"], 2)
            self.assertEqual(record["distinct_sources"], 3)
            self.assertEqual(record["reviewed_vertices"], 300)
            self.assertFalse(result["training_admission"])

    def test_rejects_unreviewed_and_invalid_class_names(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "reviewed.jsonl"
            row = {
                "schema": REVIEW_SCHEMA,
                "source_id": "a", "source_asset_sha256": H,
                "lineage_group": "family",
                "license_receipt_sha256": H,
                "semantic_review_receipt_sha256": H,
                "review_status": "INFERRED_FROM_BONE_NAME",
                "classes": [{
                    "label": "garment", "kind": "AUXILIARY",
                    "qualified_vertex_count": 3, "qualified_joint_count": 2,
                    "source_evidence_sha256": H,
                }],
            }
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SEMANTIC_REVIEW_UNQUALIFIED"):
                build_census(hint_csv=[], reviewed_jsonl=[path])
            row["review_status"] = "SOURCE_NATIVE_SEMANTICS_REVIEWED"
            row["classes"][0]["label"] = "Some Guess"
            path.write_text(json.dumps(row), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SEMANTIC_CLASS_INVALID"):
                build_census(hint_csv=[], reviewed_jsonl=[path])

if __name__ == "__main__":
    unittest.main()
