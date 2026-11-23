from __future__ import annotations

"""One real retarget operator across many library entries: no silent rest hold."""

from copy import deepcopy

import pytest

from compiler.realsas_compiler_core.motion_library_retarget_preflight_v1 import (
    preflight_motion_library_for_humanoid_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_source_motion_to_controls_v1 import (
    _rig, _mechanics, _source, _binding,
)


def test_clip_library_scans_real_retargeter_without_excluding_other_clips():
    rig = _rig()
    mechanics = _mechanics(rig)
    candidate = {"clip_id": "REAL_LIB:RUN", "source_payload": _source(),
                 "binding": _binding()}
    missing_mapping = {
        "clip_id": "REAL_LIB:WING", "source_payload": _source(),
        "binding": None,
    }
    missing_source = {
        "clip_id": "REAL_LIB:UNMATERIALIZED", "source_payload": None,
        "binding": _binding(),
    }
    mismatch = deepcopy(candidate)
    mismatch["clip_id"] = "REAL_LIB:FOREIGN_JOINT"
    mismatch["binding"]["target_joint_to_source"] = {"J0": "FAKE_JOINT"}
    report = preflight_motion_library_for_humanoid_v1(
        rig=rig, mechanics=mechanics,
        entries=(missing_mapping, mismatch, candidate, missing_source),
    )
    assert report["total_clip_count"] == 4
    assert report["retargetable_candidate_count"] == 1
    assert report["retargetable_clip_ids"] == ["REAL_LIB:RUN"]
    assert report["automatically_selected_motion"] is False
    assert report["automatically_inferred_joint_correspondence"] is False
    assert report["source_redistribution_or_product_proof"] is False
    statuses = {e["clip_id"]: e for e in report["entries"]}
    assert statuses["REAL_LIB:WING"]["reason"] == (
        "EXPLICIT_JOINT_CONTROL_CORRESPONDENCE_MISSING"
    )
    assert statuses["REAL_LIB:UNMATERIALIZED"]["reason"] == (
        "SOURCE_CLIP_NOT_MATERIALIZED"
    )
    assert "CORRESPONDENCE_UNKNOWN" in statuses[
        "REAL_LIB:FOREIGN_JOINT"]["reason"]
    assert statuses["REAL_LIB:RUN"]["canonical_motion_proposal_hash"]


def test_library_refuses_duplicates_and_fake_auxiliary_part_evidence():
    rig = _rig()
    mechanics = _mechanics(rig)
    row = {"clip_id": "X", "source_payload": _source(),
           "binding": _binding()}
    with pytest.raises(QualificationError, match="DUPLICATE_CLIP_ID"):
        preflight_motion_library_for_humanoid_v1(
            rig=rig, mechanics=mechanics, entries=[row, deepcopy(row)],
        )
    with pytest.raises(QualificationError, match="INPUT_OR_PARENT_INVALID"):
        preflight_motion_library_for_humanoid_v1(
            rig=rig, mechanics=mechanics, entries=[row],
            required_categories=("wing",),
        )
    result = preflight_motion_library_for_humanoid_v1(
        rig=rig, mechanics=mechanics, entries=[row],
        required_categories=("wing",), part_bindings={},
    )
    assert result["retargetable_candidate_count"] == 0
    assert result["entries"][0]["status"] == "NOT_READY"
    assert result["entries"][0]["all_requested_auxiliary_parts_controlled"] is False


def test_clip_library_requires_canonical_rig_lineage():
    rig = _rig()
    mechanics = _mechanics(rig)
    with pytest.raises(QualificationError, match="INPUT_OR_PARENT_INVALID"):
        preflight_motion_library_for_humanoid_v1(
            rig=rig,
            mechanics=__import__("dataclasses").replace(
                mechanics, rig_lineage_hash="0"*64
            ),
            entries=[{"clip_id": "X", "source_payload": _source(),
                      "binding": _binding()}],
        )
