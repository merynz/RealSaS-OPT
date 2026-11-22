"""First328 intake, rights, and evidence policy regression tests (no GPU/Drive)."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tools.corpus.prepare_first328_evidence_v1 import (
    RIGHTS_SCHEMA, UNKNOWN, CANDIDATE, OBSERVED,
    derive_families, policy_rights, read_rights_observations, run, source_report,
)

ROSTER = Path(__file__).resolve().parents[2] / (
    "canonical/corpora/BUSTED_FIRST328_SELECTION_ROSTER_v1.json"
)


def source(sid="SK190", blocked=False):
    return {
        "source_id": sid, "source_uuid": "a" * 32,
        "source_url": "https://sketchfab.com/3d-models/a" * 1,
        "rights_source_state": (
            "BLOCKED_EXPLICIT" if blocked
            else "PUBLISHER_DECLARATION_RECORDED_NOT_FINAL_ADMISSION"),
        "morphology_lane": "HUMANOID_CORE_RIG_CANDIDATE",
        "origin": "RETRIAGE310",
    }


def evidence(**kwargs):
    return {
        "source_page_checked": True,
        "evidence_url": "https://sketchfab.com/3d-models/example",
        "evidence_sha256": "1" * 64, **kwargs,
    }


class RightsPolicyTests(unittest.TestCase):
    def test_declared_ccby_with_no_contrary_is_accepted(self):
        result = policy_rights(source(), {"rights_license": "CC-BY"}, None)
        self.assertTrue(result["declaration_accepted_as_intake"])
        self.assertFalse(result["training_admitted"])

    def test_prior_block_is_not_automatic_exclusion(self):
        result = policy_rights(source(blocked=True),
                               {"rights_license": "CC-BY"}, None)
        self.assertEqual(result["decision"],
                         "LEGACY_NOAI_CLAIM_REQUIRES_CONCRETE_SOURCE_RECHECK")
        self.assertFalse(result["contrary_evidence_present"])

    def test_source_recheck_resolves_old_unsupported_block(self):
        result = policy_rights(
            source(blocked=True), {"rights_license": "CC-BY"},
            evidence(explicit_noai=False,
                     explicit_incompatible_condition=False),
        )
        self.assertTrue(result["declaration_accepted_as_intake"])
        self.assertIn("CONFIRMED", result["decision"])
        self.assertFalse(result["training_admitted"])

    def test_real_noai_is_excluded(self):
        result = policy_rights(
            source(), {"rights_license": "CC-BY"},
            evidence(explicit_noai=True),
        )
        self.assertEqual(result["decision"],
                         "SOURCE_EVIDENCED_RESTRICTION_EXCLUDE")
        self.assertFalse(result["declaration_accepted_as_intake"])

    def test_no_declared_license_not_assumed(self):
        result = policy_rights(source(), None, None)
        self.assertEqual(result["decision"],
                         "PUBLISHER_LICENSE_DECLARATION_NOT_YET_FOUND")

    def test_invalid_unchecked_restriction_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rights.json"
            path.write_text(json.dumps({
                "schema": RIGHTS_SCHEMA, "by_source_uuid": {
                    "a" * 32: {
                        "source_page_checked": False,
                        "explicit_noai": True,
                    }
                }
            }))
            with self.assertRaisesRegex(ValueError, "NEGATIVE_WITHOUT"):
                read_rights_observations(path)



    def test_saved_page_noai_metadata_cannot_be_declared_absent(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "source.html"
            page.write_text(
                '<html><head><meta name="robots" content="index,noai"></head>'
                '<body>Declared CC-BY</body></html>',encoding="utf-8")
            snapshot = {
                "schema": RIGHTS_SCHEMA, "by_source_uuid": {
                    "a" * 32: {
                        "source_page_checked": True,
                        "evidence_url": "https://sketchfab.com/3d-models/a",
                        "evidence_file": "source.html",
                        "evidence_sha256": hashlib.sha256(
                            page.read_bytes()).hexdigest(),
                        "declared_license": "CC-BY",
                        "explicit_noai": False,
                    }
                },
            }
            path = root / "rights.json"
            path.write_text(json.dumps(snapshot))
            with self.assertRaisesRegex(ValueError, "UNDISCLOSED_NOAI"):
                read_rights_observations(path, root)
            snapshot["by_source_uuid"]["a" * 32]["explicit_noai"] = True
            path.write_text(json.dumps(snapshot))
            permitted = read_rights_observations(path, root)
            self.assertTrue(permitted["a" * 32]["explicit_noai"])

    def test_rights_snapshot_content_hash_mandatory(self):
        import hashlib
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page = root / "source.html"
            page.write_text("<html><head></head></html>", encoding="utf-8")
            path = root / "rights.json"
            path.write_text(json.dumps({
                "schema": RIGHTS_SCHEMA, "by_source_uuid": {
                    "a" * 32: {
                        "source_page_checked": True,
                        "evidence_url": "https://sketchfab.com/3d-models/a",
                        "evidence_file": "source.html",
                        "evidence_sha256": "0" * 64,
                        "declared_license": "CC-BY",
                        "explicit_noai": False,
                    }
                }
            }))
            with self.assertRaisesRegex(ValueError, "SNAPSHOT_MISSING_OR_DRIFT"):
                read_rights_observations(path, root)

class SourceEvidenceTests(unittest.TestCase):
    def test_source_structural_evidence_not_teacher(self):
        court = {"source_id": "SK190", "family_status": {
            "geometry_source_indexed": "SOURCE_INDEXED_VERIFIED",
            "native_skin_numeric": "SOURCE_NUMERIC_CANDIDATE_NEEDS_BIND_POSE",
            "native_pose_samples": "SOURCE_POSE_ALL_NUMERIC_CANDIDATE",
            "slr_surface_semantic": "CANDIDATES_ONLY_NOT_ADMITTED",
            "mechanics_semantic_ownership":
                "SKIN_INFLUENCE_CANDIDATES_NOT_SEMANTIC_TEACHER",
        }, "clip_count": 2}
        scene = {"source_id":"SK190",
                 "status":"SOURCE_SCENE_GRAPH_PARTITION_CANDIDATE",
                 "source_parts":[{"declared_skin_index": 0}],
                 "entity_candidates":[{"id":"candidate"}],
                 "source_scene":{"graph":{"animation_count": 2}},
                 "canonical_transform": {
                     "canonical_zup_to_source":[[1,0,0,0]],
                     "metric_unit_scale":"UNKNOWN",
                 }}
        rights = policy_rights(source(), {"rights_license": "CC-BY"}, None)
        families = derive_families(source(), court, scene, rights)
        self.assertEqual(families["topology_indexed"]["state"], OBSERVED)
        self.assertEqual(families["vertex_skin_weights"]["state"], CANDIDATE)
        for forbidden in ("authored_ik_controls",
                          "authored_physics_and_contacts",
                          "native_xpbd_parameter_measurements",
                          "mstar_face_barycentric_alignment",
                          "independent_pose_replay",
                          "semantic_layering_and_occlusion"):
            self.assertEqual(families[forbidden]["state"], UNKNOWN)
        self.assertTrue(all(not x["teacher_admitted"]
                            for x in families.values()))

    def test_source_sk195_null_original_graph_is_not_an_exception(self):
        # Real 310-source scene-court observed shape for SK195. Some
        # archives cannot be independently verified; original-source
        # nodes and metadata are intentionally JSON null.
        scene = {
            "source_id": "SK195",
            "status": "SOURCE_SCENE_GRAPH_NOT_VERIFIED_WITH_BLOCKERS",
            "source_archive_sha256": "a" * 64,
            "source_scene": {
                "archive_address": None, "graph": None,
                "verified_archive": False,
            },
            "canonical_transform": {
                "canonical_zup_to_source": [[1.0, 0, 0, 0]],
                "source_to_canonical_zup": [[1.0, 0, 0, 0]],
                "reversible": True,
                "metric_unit_scale": "UNKNOWN",
            },
            "source_parts": [
                {"declared_skin_index": 0},
            ],
            "entity_candidates": [{"id": "unverified_rig"}],
        }
        rights = policy_rights(source("SK195"), None, None)
        family_states = derive_families(source("SK195"), None, scene, rights)
        for rejected in (
            "source_bytes", "scene_entities", "rig_hierarchy_joint_order",
            "native_animation_clips", "inverse_bind_matrices",
            "vertex_skin_weights",
        ):
            self.assertEqual(family_states[rejected]["state"], UNKNOWN, rejected)
        self.assertEqual(family_states[
            "local_world_coordinate_frame"]["state"], CANDIDATE)
        self.assertTrue(all(not row["teacher_admitted"]
                            for row in family_states.values()))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = (root / "BUSTED_SOURCE_SCENE_ENTITY_v1" /
                    "per_asset" / "SK195" / "SCENE_ENTITY_REPORT.json")
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(scene))
            report = source_report(root, source("SK195"), {})
            self.assertTrue(report["source_reports_available"])
            self.assertFalse(report["mstar_teacher_qualified"])
            self.assertFalse(report["training_admitted"])
            self.assertEqual(report["source_family_states"][
                "source_bytes"]["state"], UNKNOWN)

    def test_missing_archive_fields_cannot_accidentally_pass_hash_court(self):
        scene = {
            "source_scene": {
                "archive_address": {"archive_sha256": None},
                "graph": {"animation_count": 1},
                "verified_archive": False,
            },
            "source_archive_sha256": None,
            "status": "SOURCE_SCENE_GRAPH_PARTITION_CANDIDATE",
            "source_parts": [],
        }
        rights = policy_rights(source("SK195"), None, None)
        families = derive_families(source("SK195"), None, scene, rights)
        self.assertEqual(families["source_bytes"]["state"], UNKNOWN)
        self.assertEqual(families["scene_entities"]["state"], UNKNOWN)
        self.assertEqual(families["native_animation_clips"]["state"], UNKNOWN)

    def test_full_roster_and_unique_subject_source_ids(self):
        doc = json.loads(ROSTER.read_text())
        self.assertEqual(doc["source_count"], 328)
        self.assertEqual(len(doc["sources"]), 328)
        self.assertEqual(
            len({r["source_id"] for r in doc["sources"]}), 328)
        self.assertEqual(sum(r["origin"] == "RETRIAGE310"
                             for r in doc["sources"]), 310)
        self.assertEqual(sum(r["origin"] == "USER_SKETCHFAB_20261122"
                             for r in doc["sources"]), 18)
        self.assertEqual(sum(
            r["rights_source_state"] == "BLOCKED_EXPLICIT"
            for r in doc["sources"]), 77)
        self.assertTrue(all(not r["training_admitted"]
                            for r in doc["sources"]))

    def test_read_only_evidence_missing_does_not_admit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            result = run(
                roster_path=ROSTER,
                drive_root=root / "empty_drive",
                output=root / "output",
                max_sources=2,
            )
            self.assertEqual(result["source_ids_processed"], 2)
            self.assertEqual(result["counts"]["source_reports_missing"], 2)
            self.assertEqual(result["training_admitted_count"], 0)
            files = list((root / "output/per_source").glob(
                "*/EVIDENCE_REPORT.json"))
            self.assertEqual(len(files), 2)


if __name__ == "__main__":
    unittest.main()
