from __future__ import annotations

"""Candidate-only large clip inventory, no rights/rig/skin authority."""

import json
from hashlib import sha256
from pathlib import Path

from tests.corpus.test_gltf_animation_authority_v1 import write_source
from tools.motion.build_source_motion_library_inventory_v1 import (
    build_motion_library_inventory_v1,
)


def _native_source(folder: Path) -> Path:
    path = folder / "real_quaternius.motion.json"
    path.write_text(json.dumps({
        "schema": "RealSaS.MotionSourceClip.v2",
        "source_space": "SOURCE_RIG_TRACKS_V2",
        "clip_id": "real_source_flying",
        "clip_kind": "FLYING",
        "duration_seconds": 1.,
        "source_skeleton": [{
            "source_joint_id": "root",
            "parent_source_joint_id": None,
            "rest_position": [0., 0., 0.],
        }],
        "tracks": [{
            "source_joint_id": "root",
            "keyframes": [{
                "time_seconds": 0.,
                "local_rotation_quat_xyzw": [0., 0., 0., 1.],
                "local_translation_xyz": [0., 0., 0.],
                "local_scale_xyz": [1., 1., 1.],
            }],
        }],
        "metadata": {"source_take": "SkeletalFlyingAction"},
    }, sort_keys=True) + "\n")
    return path


def test_real_glTF_and_blender_clip_inventory_keeps_source_facts_separate(tmp_path):
    root = tmp_path / "cliplibrary"
    root.mkdir()
    native = _native_source(root)
    gltf = root / "animated.gltf"
    write_source(gltf)
    srcsha = sha256(native.read_bytes()).hexdigest()
    manifest = build_motion_library_inventory_v1(
        source_roots=[root],
        rights_registry={
            srcsha: {"license": "CC0", "noai_explicit": False,
                     "evidence_sha256": "a" * 64},
        },
    )
    assert manifest["source_file_count"] == 2
    assert manifest["clip_candidate_count"] == 2
    assert manifest["invalid_clip_count"] == 0
    assert manifest["commercial_release_authorized"] is False
    assert manifest["all_clip_correspondences_independently_qualified"] is False
    native_result = next(x for x in manifest["clips"] if x["source_format"].startswith("REALSAS"))
    gltf_result = next(x for x in manifest["clips"] if x["source_format"].startswith("NATIVE"))
    assert native_result["source_kind"] == "FLYING"
    assert native_result["source_joint_count"] == 1
    assert native_result["license_candidate_eligible_not_source_authority"] is True
    assert native_result["product_release_admission"] is False
    assert gltf_result["clip_name"] == "MoveAndTurn"
    assert gltf_result["channel_count"] == 2
    assert gltf_result["source_joint_count"] == 1
    assert gltf_result["duration_seconds"] == 1.0
    assert gltf_result["license_candidate_eligible_not_source_authority"] is False
    assert all(x["motion_quality_or_retarget_qualified"] is False
               for x in manifest["clips"])
    # Deterministic scan is byte-independent of directory listing order.
    assert manifest == build_motion_library_inventory_v1(
        source_roots=[root],
        rights_registry={
            srcsha: {"license": "CC0", "noai_explicit": False,
                     "evidence_sha256": "a" * 64},
        },
    )


def test_explicit_noai_excluded_and_bad_clip_recorded_not_misclassified(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    native = _native_source(root)
    srcsha = sha256(native.read_bytes()).hexdigest()
    (root / "broken.motion.json").write_text('{"clip_id":"bad"}')
    state = build_motion_library_inventory_v1(
        source_roots=[root],
        rights_registry={
            srcsha: {"license": "CC-BY", "noai_explicit": True,
                     "evidence_sha256": "f" * 64},
        },
    )
    assert state["source_file_count"] == 2
    assert state["invalid_clip_count"] == 1
    bad = next(x for x in state["clips"] if x["status"] == "SOURCE_INVALID_ABSTAIN")
    assert bad["failure"].startswith("ValueError:")
    good = next(x for x in state["clips"] if x["status"].startswith("SOURCE_CANDIDATE"))
    assert good["explicit_noai"] is True
    assert good["license_candidate_eligible_not_source_authority"] is False
