"""Regression for user-selected Sketchfab humanoid batch; no admission authority."""
from __future__ import annotations

import json
import re
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "docs/corpus/SKETCHFAB_HUMANOID_INTAKE_20261122_v1.json"


class SketchfabHumanoidIntakeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.batch = json.loads(SOURCE.read_text(encoding="utf-8"))

    def test_baseline_and_counts(self):
        b = self.batch
        rows = b["records"]
        self.assertEqual(b["baseline_row_count"], 310)
        self.assertEqual(len(rows), 31)
        self.assertEqual(len({r["source_uuid"] for r in rows}), 31)
        self.assertEqual(sum(bool(r["old_source_id"]) for r in rows), 13)
        self.assertEqual(sum(not r["old_source_id"] for r in rows), 18)
        self.assertEqual(b["projected_unique_source_url_count"], 328)
        self.assertRegex(b["baseline_manifest_sha256"], r"^[0-9a-f]{64}$")

    def test_no_premature_admission(self):
        for row in self.batch["records"]:
            for key in ("rights_qualified", "teacher_qualified", "training_admitted"):
                self.assertIs(row[key], False)
            self.assertEqual(row["noai_verification"], "UNVERIFIED_ON_THIS_BATCH")

    def test_urls_and_dedup_identity(self):
        new = []
        for row in self.batch["records"]:
            uid = row["source_uuid"]
            self.assertRegex(uid, r"^[0-9a-f]{32}$")
            self.assertTrue(row["url"].startswith("https://sketchfab.com/3d-models/"))
            self.assertTrue(row["url"].endswith(uid))
            if row["old_source_id"]:
                self.assertEqual(row["disposition"], "EXISTING_KEEP")
                self.assertIsNone(row["new_candidate_id"])
            else:
                self.assertTrue(row["disposition"].startswith("NEW_"))
                new.append(row["new_candidate_id"])
        self.assertEqual(new, [f"SKH20261122-{i:03d}" for i in range(1, 19)])

    def test_concatenated_links_recovered(self):
        ids = {r["source_uuid"] for r in self.batch["records"]}
        self.assertIn("ea3591bd79f549d68be122b164f47584", ids)
        self.assertIn("af1d90b1457946f4aa25de29712b7114", ids)

    def test_faputa_author_linked_full_source(self):
        faputa = next(r for r in self.batch["records"]
                      if r["source_uuid"] == "bf23cc901cad47e18bb12bfa2d4a37a7")
        self.assertEqual(faputa["native_source"], "AUTHOR_LINKED_FULL_BLEND_DRIVE_PRESENT")
        self.assertIn("drive.google.com/drive/folders/", faputa["native_source_url"])
        self.assertIs(faputa["teacher_qualified"], False)


if __name__ == "__main__":
    unittest.main()
