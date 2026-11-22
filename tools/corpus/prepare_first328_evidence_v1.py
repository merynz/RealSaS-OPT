#!/usr/bin/env python3
"""First328 source-evidence assembly for RSS.vNext (read-only inputs).

This script DOES NOT mint source-truth, independent replay, M* transport,
physical material, Semantic/SLR annotations or training admission.
Only first-party native source audits and independent registries may do that.

The rights decision respects declared CC0/CC BY/MIT absent concrete contrary
evidence; stale NoAI-court labels become REVIEW, not automatic exclusion.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path

ROSTER_SCHEMA = "BUSTED.First328SelectionRoster.v1"
REPORT_SCHEMA = "BUSTED.First328EvidenceReport.v1"
RIGHTS_SCHEMA = "BUSTED.First328RightsObservations.v1"

RIGHTS_DECLARED = {
    "CC0", "CC0 1.0", "CC BY", "CC BY 4.0", "CC-BY",
    "CC-BY-4.0", "MIT",
}
SOURCE_FAMILIES = (
    "source_bytes", "rights", "scene_entities", "local_world_coordinate_frame",
    "metric_scale", "topology_indexed", "component_udf",
    "closed_component_signed_sdf", "normals", "uv_materials",
    "source_camera_and_original_pair", "semantic_slr_surface_roles",
    "semantic_region_pair_membership", "semantic_layering_and_occlusion",
    "source_first_hit_rgb_alpha_depth", "rig_hierarchy_joint_order",
    "inverse_bind_matrices", "vertex_skin_weights",
    "rest_bind_pose", "native_animation_clips", "native_pose_samples",
    "independent_pose_replay", "deformation_lbs_parity",
    "mstar_face_barycentric_alignment", "attachment_directed_edges",
    "authored_ik_controls", "fk_joint_limits_constraints",
    "secondary_motion_controls", "authored_physics_and_contacts",
    "native_xpbd_parameter_measurements", "post_physics_graphics_parity",
)
UNKNOWN = "UNKNOWN_NOT_OBSERVED"
CANDIDATE = "SOURCE_CANDIDATE_NOT_TEACHER"
OBSERVED = "SOURCE_OBSERVED_NOT_TEACHER"
DERIVABLE = "DERIVABLE_NOT_MATERIALIZED"
NOT_APPLICABLE = "NOT_APPLICABLE_TO_SOURCE"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def object_digest(value) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        allow_nan=False
    ).encode("utf-8")).hexdigest()


def json_file(path: Path, source_id: str) -> tuple[dict | None, dict]:
    """A corrupt or untrusted file is never quietly promoted to evidence."""
    if not path.is_file() or path.is_symlink():
        return None, {"state": "MISSING"}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("source_id") != source_id:
            return None, {"state": "INVALID_SOURCE_ID"}
        return data, {
            "state": "BYTE_LOADED_SOURCE_ID_MATCH",
            "sha256": digest(path), "bytes": path.stat().st_size,
        }
    except (UnicodeError, OSError, ValueError, TypeError):
        return None, {"state": "INVALID_JSON"}


class _NoAIMetaParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.explicit_noai = False

    def handle_starttag(self, tag, attrs):
        values = {str(k).lower(): str(v or "").lower() for k, v in attrs}
        name = values.get("name", "") or values.get("property", "")
        content = values.get("content", "")
        # Check actual NoAI metadata, not site-wide terms or a user
        # description merely discussing AI. Account protection may not
        # appear among user-visible model tags.
        if tag.lower() == "meta":
            tokens = {s.strip() for s in content.replace(";",",").split(",")}
            if (name in {"noai", "ai-usage", "ai-usage-policy"}
                    and (not content or "noai" in tokens or "disallow" in tokens
                         or content == "true")):
                self.explicit_noai = True
            elif name in {"robots", "googlebot"} and "noai" in tokens:
                self.explicit_noai = True
        # A model tag URL may be rendered even without a visible label.
        if tag.lower() == "a":
            href = values.get("href", "").rstrip("/")
            if href.endswith("/tags/noai") or href.endswith("/tags/NoAI"):
                self.explicit_noai = True


def read_rights_observations(path: Path | None,
                             snapshot_root: Path | None = None) -> dict:
    if path is None:
        return {}
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("schema") != RIGHTS_SCHEMA:
        raise ValueError("FIRST328_RIGHTS_OBSERVATIONS_SCHEMA")
    rows = document.get("by_source_uuid")
    if not isinstance(rows, dict):
        raise ValueError("FIRST328_RIGHTS_OBSERVATIONS_MAPPING")
    for uid, value in rows.items():
        if not isinstance(uid, str) or len(uid) != 32 or not isinstance(value, dict):
            raise ValueError("FIRST328_RIGHTS_OBSERVATIONS_IDENTITY")
        if not isinstance(value.get("source_page_checked"), bool):
            raise ValueError("FIRST328_RIGHTS_OBSERVATIONS_REVIEW_FLAG")
        if value.get("source_page_checked") and (
            not value.get("evidence_url")
            or not isinstance(value.get("evidence_sha256"), str)
            or len(value["evidence_sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in value["evidence_sha256"])
            or not isinstance(value.get("evidence_file"), str)
            or not value["evidence_file"]
        ):
            raise ValueError("FIRST328_RIGHTS_OBSERVATIONS_PROVENANCE")
        for key in ("explicit_noai", "explicit_incompatible_condition"):
            if key in value and type(value[key]) is not bool:
                raise ValueError("FIRST328_RIGHTS_OBSERVATIONS_TYPE")
        if value.get("explicit_noai") or value.get("explicit_incompatible_condition"):
            if not value.get("source_page_checked"):
                raise ValueError("FIRST328_RIGHTS_NEGATIVE_WITHOUT_SOURCE_EVIDENCE")
        if value.get("source_page_checked"):
            if snapshot_root is None:
                raise ValueError("FIRST328_RIGHTS_SNAPSHOT_ROOT_REQUIRED")
            base = snapshot_root.resolve()
            snap = (base / value["evidence_file"]).resolve()
            if (Path(value["evidence_file"]).is_absolute()
                    or not snap.is_relative_to(base)
                    or not snap.is_file() or snap.is_symlink()
                    or digest(snap) != value["evidence_sha256"]):
                raise ValueError("FIRST328_RIGHTS_SNAPSHOT_MISSING_OR_DRIFT")
            if snap.suffix.lower() in {".html", ".htm"}:
                probe = _NoAIMetaParser()
                probe.feed(snap.read_text(encoding="utf-8"))
                if probe.explicit_noai and value.get("explicit_noai") is False:
                    raise ValueError("FIRST328_RIGHTS_UNDISCLOSED_NOAI_META")
    return rows


def policy_rights(source: dict, prior: dict | None,
                  observation: dict | None) -> dict:
    """Old 'explicit NoAI' labels are hypotheses until source evidence checked."""
    old = source["rights_source_state"]
    previous_flag = "BLOCKED_EXPLICIT" in old
    # A source-native court may contain publisher declaration, but 'CC-BY'
    # alone is not proof that a NoAI marker is absent.
    court_declared = (
        prior.get("rights_license") if isinstance(prior, dict) else None
    )
    observed = observation or {}
    rights_declared = observed.get("declared_license") or court_declared
    if not rights_declared and "CC_BY_SOURCE_PAGE" in old:
        rights_declared = "CC BY 4.0"
    normalized = str(rights_declared or "").strip().upper().replace("_", " ")
    accepted = normalized in RIGHTS_DECLARED
    checked = observed.get("source_page_checked") is True

    if checked and (
        observed.get("explicit_noai") is True or
        observed.get("explicit_incompatible_condition") is True
    ):
        decision = "SOURCE_EVIDENCED_RESTRICTION_EXCLUDE"
    elif checked and accepted:
        decision = "DECLARED_LICENSE_ACCEPTED_CONFIRMED_NO_CONTRARY_EVIDENCE"
    elif previous_flag and not checked:
        decision = "LEGACY_NOAI_CLAIM_REQUIRES_CONCRETE_SOURCE_RECHECK"
    elif accepted:
        decision = "DECLARED_LICENSE_ACCEPTED_NO_CONTRARY_EVIDENCE_IN_RECORD"
    else:
        decision = "PUBLISHER_LICENSE_DECLARATION_NOT_YET_FOUND"
    return {
        "decision": decision,
        "declared_license": normalized or None,
        "legacy_court_noai_flag": previous_flag,
        "observed_source_page_checked": checked,
        "contrary_evidence_present": checked and (
            observed.get("explicit_noai") is True or
            observed.get("explicit_incompatible_condition") is True
        ),
        "evidence_url": observed.get("evidence_url") if checked else None,
        "evidence_sha256": observed.get("evidence_sha256") if checked else None,
        "declaration_accepted_as_intake": decision.startswith("DECLARED_LICENSE_ACCEPTED"),
        "training_admitted": False,
    }


def family(state: str, evidence: str, next_gate: str) -> dict:
    return {"state": state, "source_evidence": evidence, "next_gate": next_gate,
            "teacher_admitted": False}


def derive_families(source: dict, court: dict | None, scene: dict | None,
                    rights: dict) -> dict:
    result = {k: family(UNKNOWN, "NOT_OBSERVED", "REQUIRE_SOURCE_NATIVE_EVIDENCE")
              for k in SOURCE_FAMILIES}
    def set_family(key, state, evidence, next_gate):
        result[key] = family(state, evidence, next_gate)
    if rights["declaration_accepted_as_intake"]:
        set_family("rights", OBSERVED, rights["decision"],
                   "RETAIN_DECLARATION_AND_MONITOR_CONCRETE_CONTRARY_EVIDENCE")
    else:
        set_family("rights", CANDIDATE, rights["decision"],
                   "RECHECK_EXPLICIT_FLAG_OR_FETCH_PUBLISHER_LICENSE")
    if scene:
        # A scene report can be structurally valid even when original ZIP
        # verification failed. SK195, U710, U716 legitimately store JSON
        # null for source_scene.graph and source_scene.archive_address.
        # Their numeric evidence is useful, but no verified-source claim
        # may be derived from these absent original-archive fields.
        source_scene = scene.get("source_scene")
        source_scene = source_scene if isinstance(source_scene, dict) else {}
        source_graph = source_scene.get("graph")
        source_graph = source_graph if isinstance(source_graph, dict) else {}
        archive = source_scene.get("archive_address")
        archive = archive if isinstance(archive, dict) else {}
        archive_sha = archive.get("archive_sha256")
        verified_archive = source_scene.get("verified_archive") is True
        if (verified_archive and isinstance(archive_sha, str)
                and len(archive_sha) == 64
                and archive_sha == scene.get("source_archive_sha256")):
            set_family("source_bytes", OBSERVED, "SOURCE_ARCHIVE_SHA256_BOUND",
                       "PRESERVE_ORIGINAL_SOURCE_ARCHIVE")
        if (verified_archive and
                str(scene.get("status") or "").startswith(
                    "SOURCE_SCENE_GRAPH_PARTITION_CANDIDATE")):
            set_family("scene_entities", CANDIDATE,
                       "SCENE_GRAPH_PARTITION_AND_RIG_GROUPS",
                       "INDEPENDENT_ENTITY_MEMBERSHIP_AND_INDEXED_REPLAY")
        canonical = scene.get("canonical_transform")
        canonical = canonical if isinstance(canonical, dict) else {}
        if (verified_archive and canonical.get("reversible") is True
                and canonical.get("canonical_zup_to_source")
                and canonical.get("source_to_canonical_zup")):
            set_family("local_world_coordinate_frame", OBSERVED,
                       "INVERTIBLE_SOURCE_ZUP_FRAME", "VERIFY_SOURCE_CAMERA_FRAME")
        elif canonical:
            set_family("local_world_coordinate_frame", CANDIDATE,
                       "PARTIAL_CANONICAL_FRAME",
                       "CHECK_INVERSE_SOURCE_CANONICAL_COORDINATES")
        scale = canonical.get("metric_unit_scale")
        if isinstance(scale, (float, int)) and scale > 0:
            set_family("metric_scale", CANDIDATE,
                       "DECLARED_SCALE_REQUIRES_EXTERNAL_CONFIRMATION",
                       "VERIFY_AUTHORING_UNITS")
        parts = scene.get("source_parts") or []
        if parts:
            set_family("topology_indexed", CANDIDATE, "SOURCE_PART_FACE_ADDRESSES",
                       "SOURCE_FACE_INDEX_AND_MSTAR_REINDEX_COURT")
            set_family("component_udf", DERIVABLE,
                       "SOURCE_OPEN_AND_CLOSED_PART_SURFACES",
                       "MATERIALIZE_UDF_SAMPLES_AND_INDEPENDENTLY_VERIFY")
            # No global SDF from a scene. Even a closed component requires a
            # separate orientation/winding and inside/outside sign court.
            set_family("closed_component_signed_sdf", CANDIDATE,
                       "SOURCE_COMPONENT_TOPOLOGY_CANDIDATES",
                       "PROVE_WATERTIGHT_OUTWARD_CLOSED_COMPONENT_AND_SIGN")
            if (verified_archive and any(
                    isinstance(p, dict) and p.get("declared_skin_index") is not None
                    for p in parts)):
                set_family("inverse_bind_matrices", CANDIDATE,
                           "SOURCE_SKIN_LINKS_DECLARED",
                           "VERIFY_EXACT_IBMS_SOURCE_JOINT_ORDER")
                set_family("vertex_skin_weights", CANDIDATE,
                           "SOURCE_SKIN_ARRAY_PRESENCE",
                           "VERIFY_NATIVE_DENSE_WEIGHTS_AND_ZERO_SUM_MASKS")
        if verified_archive and scene.get("entity_candidates"):
            set_family("rig_hierarchy_joint_order", CANDIDATE,
                       "NATIVE_SKIN_GROUPS_WITH_NODE_INDICES",
                       "SOURCE_JOINT_IDENTITY_AND_PARENT_ORDER_VERIFICATION")
        if verified_archive and source_graph.get("animation_count", 0):
            set_family("native_animation_clips", CANDIDATE,
                       "SOURCE_CLIP_INVENTORY",
                       "SOURCE_TIMEBASE_AND_POSE_REPLAY")
    if court:
        fs = court.get("family_status")
        fs = fs if isinstance(fs, dict) else {}
        if fs.get("geometry_source_indexed") == "SOURCE_INDEXED_VERIFIED":
            set_family("topology_indexed", OBSERVED,
                       "SOURCE_FACE_INDEX_WITNESS_VERIFIED",
                       "INDEPENDENT_SOURCE_TO_MSTAR_FACE_BARYCENTRIC_REINDEX")
            set_family("component_udf", DERIVABLE,
                       "VERIFIED_SOURCE_MESH",
                       "MATERIALIZE_TYPED_OPEN_COMPONENT_UDF_QUERIES")
        if fs.get("normals_numeric") == "SOURCE_NUMERIC_PRESENT":
            set_family("normals", CANDIDATE,
                       "SOURCE_NORMAL_NUMERIC_PRESENT",
                       "REPLAY_NATIVE_ORIENTED_NORMALS_AND_POSE_TRANSFORMS")
        if fs.get("uv_numeric") == "SOURCE_NUMERIC_PRESENT":
            set_family("uv_materials", CANDIDATE,
                       "SOURCE_UV_NUMERIC_PRESENT",
                       "VERIFY_UV_TEXTURE_MATERIAL_TRANSPORT")
        if "SOURCE_POSE_" in fs.get("native_pose_samples", ""):
            set_family("native_pose_samples", CANDIDATE,
                       "SOURCE_POSE_NUMERIC_CANDIDATE",
                       "INDEPENDENT_SOURCE_CLIP_AND_BIND_POSE_REPLAY")
        if "SOURCE_NUMERIC" in fs.get("native_skin_numeric", ""):
            set_family("vertex_skin_weights", CANDIDATE,
                       "SOURCE_SKIN_NUMERIC_CANDIDATE",
                       "VERIFY_WEIGHTS_SOURCE_TO_MSTAR_PARITY")
        if fs.get("slr_surface_semantic", "").startswith("CANDIDATES"):
            set_family("semantic_slr_surface_roles", CANDIDATE,
                       "NAME_MATERIAL_SURFACE_ROLE_HINTS_ONLY",
                       "CURATE_SOURCE_FACE_ROLE_LABELS_WITH_REVIEW_EVIDENCE")
        if fs.get("mechanics_semantic_ownership", "").startswith("SKIN_"):
            set_family("attachment_directed_edges", CANDIDATE,
                       "SKIN_INFLUENCE_IS_NOT_ATTACHMENT",
                       "SOURCE_PARENT_EDGE_OR_CONTROL_INTERVENTION_REQUIRED")
        if court.get("clip_count", 0):
            set_family("deformation_lbs_parity", CANDIDATE,
                       "NATIVE_CLIP_CANDIDATE",
                       "INDEPENDENT_MULTI_FRAME_VERTEX_POSE_PARITY")
    # Consciously never assign teacher truth for IK, physics, contact,
    # layering, rendering, controls, native M* or original source cameras
    # based on a source part name, counts or pose samples alone.
    return result


def source_report(root: Path, source: dict, observations: dict) -> dict:
    sid = source["source_id"]
    def sub(*parts: str) -> Path:
        p = root.joinpath(*parts).resolve()
        if not p.is_relative_to(root.resolve()):
            raise ValueError("FIRST328_PATH_ESCAPE")
        return p
    court, c_receipt = json_file(sub(
        "BUSTED_310_ADAPTIVE_TRUTH_COURT_v1","per_asset",sid,"REPORT.json"),sid)
    scene, s_receipt = json_file(sub(
        "BUSTED_SOURCE_SCENE_ENTITY_v1","per_asset",sid,"SCENE_ENTITY_REPORT.json"),sid)
    slr, slr_receipt = json_file(sub(
        "BUSTED_310_ADAPTIVE_TRUTH_COURT_v1","per_asset",sid,
        "SLR_SURFACE_CANDIDATES.json"),sid)
    mechanics, m_receipt = json_file(sub(
        "BUSTED_310_ADAPTIVE_TRUTH_COURT_v1","per_asset",sid,
        "MECHANICS_SEMANTIC_CANDIDATES.json"),sid)
    # Only count native reports when UUID/source subject can be addressed
    # from the frozen manifest. No unvalidated cross-file alias guessing.
    rights = policy_rights(source, court, observations.get(source["source_uuid"]))
    groups = derive_families(source, court, scene, rights)
    summary = {
        "source_id": sid, "source_uuid": source["source_uuid"],
        "source_url": source["source_url"],
        "morphology_lane": source["morphology_lane"],
        "original_morphology_role": source["origin"],
        "rights": rights,
        "source_report_receipts": {
            "adaptive_truth_court": c_receipt,
            "scene_entity_report": s_receipt,
            "slr_surface_candidates": slr_receipt,
            "mechanics_semantic_candidates": m_receipt,
        },
        "source_entity_candidates": (
            len(scene.get("entity_candidates") or []) if scene else 0
        ),
        "source_part_count": court.get("source_part_count") if court else None,
        "native_clip_count": court.get("clip_count") if court else None,
        "source_family_states": groups,
        "source_reports_available": bool(scene or court),
        "subject_identity_qualified": False,
        "mstar_teacher_qualified": False,
        "full_truth_complete": False,
        "training_admitted": False,
    }
    summary["evidence_receipt_sha256"] = object_digest(summary)
    return summary


def run(*, roster_path: Path, drive_root: Path, output: Path,
        rights_evidence: Path | None = None, max_sources: int = 0) -> dict:
    roster = json.loads(roster_path.read_text(encoding="utf-8"))
    if roster.get("schema") != ROSTER_SCHEMA or len(roster.get("sources", [])) != 328:
        raise ValueError("FIRST328_ROSTER_SCHEMA_OR_COUNT")
    uuids = [x["source_uuid"] for x in roster["sources"]]
    ids = [x["source_id"] for x in roster["sources"]]
    if len(set(uuids)) != 328 or len(set(ids)) != 328:
        raise ValueError("FIRST328_ROSTER_DUPLICATE_IDENTITY")
    observations = read_rights_observations(rights_evidence, drive_root)
    output.mkdir(parents=True, exist_ok=True)
    count = Counter()
    selected = roster["sources"][:max_sources or None]
    queue = []
    for source in selected:
        sid = source["source_id"]
        if not sid.replace("_","").replace("-","").isalnum():
            raise ValueError("FIRST328_UNSAFE_SOURCE_ID")
        report = source_report(drive_root, source, observations)
        path = output / "per_source" / sid / "EVIDENCE_REPORT.json"
        path.parent.mkdir(parents=True,exist_ok=True)
        part = path.with_suffix(".json.partial")
        part.write_text(json.dumps(report, indent=2, sort_keys=True,
                                   ensure_ascii=False) + "\n")
        part.replace(path)
        count["processed"] += 1
        count["source_reports_present" if report["source_reports_available"]
              else "source_reports_missing"] += 1
        count[report["rights"]["decision"]] += 1
        for k, v in report["source_family_states"].items():
            if v["state"] != UNKNOWN:
                count["evidence_family_" + k] += 1
            # Explicit, machine-readable workload from the actual source
            # status; never call these work orders completed teacher data.
            if not v["teacher_admitted"]:
                queue.append({
                    "source_id": sid, "source_uuid": source["source_uuid"],
                    "morphology_lane": source["morphology_lane"],
                    "family": k, "observed_evidence_state": v["state"],
                    "next_gate": v["next_gate"],
                    "rights_intake_state": report["rights"]["decision"],
                    "source_entity_count": report["source_entity_candidates"],
                    "priority": (
                        "RIGHTS_EVIDENCE_RECHECK" if k == "rights"
                            and not report["rights"]["declaration_accepted_as_intake"]
                        else "SOURCE_RECOVERY" if not report["source_reports_available"]
                        else "NATIVE_EVIDENCE_OR_PARITY"
                    ),
                    "teacher_admitted": False,
                })
    queue_path = output / "EVIDENCE_TASK_QUEUE.csv"
    with queue_path.open("w",newline="",encoding="utf-8") as stream:
        fields = (
            "source_id","source_uuid","morphology_lane","family",
            "observed_evidence_state","next_gate","rights_intake_state",
            "source_entity_count","priority","teacher_admitted",
        )
        writer = csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(queue)
    summary = {
        "schema": "BUSTED.First328EvidencePreparationSummary.v1",
        "roster_sha256": digest(roster_path),
        "roster_count": 328, "source_ids_processed": len(selected),
        "evidence_task_queue_size": len(queue),
        "counts": dict(sorted(count.items())),
        "training_admitted_count": 0,
        "source_to_mstar_qualified_count": 0,
        "full_truth_complete_count": 0,
        "source_reports_are_teachers": False,
        "rights_policy": (
            "ACCEPT_DECLARED_CC0_CCBY_MIT_UNLESS_CONCRETE_CONTRARY;"
            "EXPLICIT_NOAI_EXCLUDE; LEGACY_FLAG_REVIEW_NOT_AUTOMATIC_BLOCK"
        ),
    }
    (output / "SUMMARY.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roster",type=Path,default=Path(
        "canonical/corpora/BUSTED_FIRST328_SELECTION_ROSTER_v1.json"))
    ap.add_argument("--drive-root",type=Path,required=True,
                    help="Existing mounted MyDrive root (read-only)")
    ap.add_argument("--output",type=Path,required=True)
    ap.add_argument("--rights-evidence",type=Path)
    ap.add_argument("--max-sources",type=int,default=0,
                    help="0 means all 328, else bounded initial smoke")
    args = ap.parse_args()
    if args.max_sources < 0:
        ap.error("--max-sources must be nonnegative")
    print(json.dumps(run(
        roster_path=args.roster, drive_root=args.drive_root,
        output=args.output, rights_evidence=args.rights_evidence,
        max_sources=args.max_sources),indent=2))


if __name__ == "__main__":
    main()
