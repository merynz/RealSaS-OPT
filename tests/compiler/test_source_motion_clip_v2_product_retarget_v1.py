from __future__ import annotations

"""Real MotionSourceClip.v2 wire schema -> strict product.motion v2 retarget."""

from copy import deepcopy
import numpy as np
import pytest

from compiler.realsas_compiler_core.source_motion_clip_v2_bridge_v1 import (
    bridge_motion_source_clip_v2_to_source_rig_motion_v1 as bridge,
)
from compiler.realsas_compiler_core.types import QualificationError
from compiler.rss_vnext.workers.product_downstream_executor_v1 import (
    execute_motion_capability_v2, MOTION_CONTRACT,
)
from tests.compiler.test_source_motion_to_controls_v1 import (
    _sealed_cas_parents, _source, _binding,
)
from tests.compiler.test_product_downstream_cas_v1 import _Cas


def _native():
    # Same typed and provenance ABI as Blender's Quaternius v2 extraction.
    # Source curves deliberately built from existing rest-frame regression;
    # there is NO bundled or redistributed proprietary/private raw motion.
    x = deepcopy(_source())
    x.pop("schema_version", None)
    x.update({
        "schema": "RealSaS.MotionSourceClip.v2",
        "clip_id": "library_source",
        "clip_kind": "SLASH",
        "source_space": "SOURCE_RIG_TRACKS_V2",
        "coordinate_frame": "REALSAS_OBJECT_FRAME_V1",
        "joint_frame_semantics": "REALSAS_DERIVED_JOINT_FRAME_V1",
        "channel_contract": [
            "LOCAL_ROTATION_QUAT_XYZW", "LOCAL_TRANSLATION_XYZ",
            "LOCAL_SCALE_XYZ",
        ],
        "duration_seconds": 1.,
        "loop": False,
    })
    x["metadata"].update({
        "source_fbx_sha256": "a"*64,
        "license_evidence_sha256": "b"*64,
        "motion_semantics_only": True,
        "source_mesh_used_as_product_authority": False,
        "source_skin_used_as_product_authority": False,
        "source_material_used_as_product_authority": False,
        "source_texture_used_as_product_authority": False,
        "source_skeleton_used_as_final_target_authority": False,
    })
    return x


def test_native_clip_v2_adapts_without_overwriting_tracks_or_rights():
    src = _native()
    result = bridge(src)
    assert result["schema_version"] == "RealSaS.SourceRigMotion.v1"
    assert result["source_skeleton"] == src["source_skeleton"]
    assert result["tracks"] == src["tracks"]
    assert result["metadata"]["source_clip_sha256"]
    assert result["metadata"]["source_motion_rights_qualified"] is False
    assert result["metadata"]["no_generated_skeleton_or_correspondences"] is True


def test_real_product_motion_worker_consumes_native_v2_with_explicit_binding():
    cas = _Cas()
    rig, mechanics = _sealed_cas_parents()
    refs = [
        cas.put(rig, "RealSaS.CanonicalRigIR", "v2"),
        cas.put(mechanics, "RealSaS.CanonicalMechanicsIR", "v1"),
        cas.put(_native(), "RealSaS.MotionSourceClip", "v2"),
        cas.put(_binding(), "RealSaS.ControlMotionRetargetBinding", "v1"),
    ]
    request = {
        "capability_id": "product.motion", "kind": "MODULE",
        "capability_metadata": {
            "executor_contract": MOTION_CONTRACT,
            "default_rest_hold_policy": "DETERMINISTIC_ZERO_TRACK_REST_HOLD_V1",
        },
        "input_artifacts": refs, "model_releases": [],
    }
    result = execute_motion_capability_v2(
        request, read_object=cas.read_object, put_bytes=cas.put_bytes,
    )
    assert result["status"] == "PASS"
    assert result["diagnostics"]["motion_source_kind"] == (
        "EXTRACTED_CLIP_V2_EXPLICIT_RETARGET_CANDIDATE"
    )
    assert result["diagnostics"]["product_revision_minted"] is False
    assert result["diagnostics"]["source_motion_independently_verified"] is False
    # Product.motion admits only a *single* selected source clip per run.
    request["input_artifacts"].append(
        cas.put(_source(), "RealSaS.SourceRigMotion", "v1")
    )
    with pytest.raises(RuntimeError, match="SOURCE_AMBIGUOUS"):
        execute_motion_capability_v2(
            request, read_object=cas.read_object, put_bytes=cas.put_bytes,
        )


def test_clip_v2_rejects_unqualified_source_mutations():
    src = _native()
    for mutated, code in [
        ({"schema": "RealSaS.MotionSourceClip.v1"}, "SOURCE_SCHEMA_REQUIRED"),
        ({"source_space": "UNSEEN_UNKNOWN_SOURCE"}, "COORDINATE_AND_CHANNEL"),
    ]:
        obj = deepcopy(src)
        obj.update(mutated)
        with pytest.raises(QualificationError, match=code):
            bridge(obj)
    obj = deepcopy(src)
    obj["metadata"]["source_skeleton_used_as_final_target_authority"] = True
    with pytest.raises(QualificationError, match="PROVENANCE_OR_AUTHORITY"):
        bridge(obj)
    obj = deepcopy(src)
    obj["tracks"][0]["keyframes"][1]["local_rotation_quat_xyzw"] = [0., 0., 0., 0.]
    with pytest.raises(QualificationError, match="ROTATION_NOT_UNIT"):
        bridge(obj)
    obj = deepcopy(src)
    obj["tracks"].pop()
    with pytest.raises(QualificationError, match="SKELETON_OR_TRACK_COUNT"):
        bridge(obj)
    obj = deepcopy(src)
    obj["source_skeleton"][0]["parent_source_joint_id"] = "hand"
    with pytest.raises(QualificationError, match="ONE_ROOT_REQUIRED"):
        bridge(obj)
