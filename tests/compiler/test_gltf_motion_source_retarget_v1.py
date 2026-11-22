from __future__ import annotations

"""Real glTF 2.0 node TRS -> rest-derived source motion -> Compiler controls.

Tests actual authored glTF/GLB reader and sampler, including extra skeletal
joints and original absolute node translations. Does NOT claim human wing
skeleton identity, licensed provenance, unseen retarget quality or cloth.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from compiler.realsas_compiler_core.canonical_motion_ir_v2 import (
    mint_canonical_motion_v2,
)
from compiler.realsas_compiler_core.control_motion_ir_v1 import (
    qualify_control_motion_v1,
)
from compiler.realsas_compiler_core.source_motion_to_controls_v1 import (
    retarget_source_motion_to_canonical_controls_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.corpus.test_gltf_animation_authority_v1 import write_source
from tests.compiler.test_control_motion_v2 import _rig, _mechanics
from compiler.realsas_compiler_core.joint_frames_v1 import derive_joint_frames_from_rows
from tools.motion.materialize_gltf_control_retarget_source_v1 import (
    materialize_gltf_source_rig_motion_v1,
)


def _real_gltf_fixture(tmp_path: Path) -> Path:
    """Extend the standard actual encoded glTF fixture by one linked joint.

    Two distinct joints establish a measurable source body scale without
    inventing a scale oracle for a degenerate single-bone skeleton.
    """
    path = tmp_path / "animated_wing.gltf"
    write_source(path)
    doc = json.loads(path.read_text())
    assert len(doc["nodes"]) == 2
    doc["nodes"][0]["children"] = [2]
    doc["nodes"].append({
        "name": "WingRoot",
        "translation": [0., 1., 0.],
    })
    doc["skins"][0]["joints"] = [0, 2]
    path.write_text(json.dumps(doc, sort_keys=True) + "\n")
    return path


def test_gltf_absolute_trs_to_exact_source_rest_frames_and_canonical_retarget(tmp_path):
    source = _real_gltf_fixture(tmp_path)
    a = materialize_gltf_source_rig_motion_v1(
        source, animation_name="MoveAndTurn", sample_rate_hz=30,
    )
    b = materialize_gltf_source_rig_motion_v1(
        source, animation_name="MoveAndTurn", sample_rate_hz=30,
    )
    assert a == b
    assert a["schema_version"] == "RealSaS.SourceRigMotion.v1"
    assert len(a["source_skeleton"]) == 2
    assert [r["source_joint_id"] for r in a["source_skeleton"]] == [
        "GLTF:0000:Root", "GLTF:0002:WingRoot",
    ]
    assert len(a["tracks"]) == 2
    assert all(len(t["keyframes"]) == 31 for t in a["tracks"])
    assert a["metadata"]["source_body_scale"] == 1.0
    assert a["metadata"]["original_source_motion_rights_qualified"] is False
    assert a["metadata"]["source_mesh_used_as_product_authority"] is False
    assert a["metadata"]["source_physics_qualified"] is False
    root = a["tracks"][0]["keyframes"]
    assert root[0]["time_seconds"] == 0.
    assert root[-1]["time_seconds"] == 1.
    # Source +Y becomes derived-joint-frame +Z. Require EXACT reversible
    # object-frame movement, NOT a silent axis rename.
    root_frames = derive_joint_frames_from_rows(
        a["source_skeleton"], joint_id_key="source_joint_id",
        parent_id_key="parent_source_joint_id",
        position_key="rest_position",
    )
    restored = (
        np.asarray(root_frames["GLTF:0000:Root"].rotation_matrix)
        @ np.asarray(root[-1]["local_translation_xyz"])
        * a["metadata"]["source_body_scale"]
    )
    np.testing.assert_allclose(restored, [0., 1., 0.], atol=1e-6)
    # Both root and child carry the same skin transform; child has no
    # independent movement and must not inherit duplicate translation.
    child = a["tracks"][1]["keyframes"]
    np.testing.assert_allclose(child[-1]["local_translation_xyz"], [0., 0., 0.], atol=1e-6)

    rig = _rig()
    mechanics = _mechanics(rig)
    proposal = retarget_source_motion_to_canonical_controls_v1(
        a, rig=rig, mechanics=mechanics,
        target_joint_to_source={"J0": "GLTF:0000:Root"},
        target_joint_to_control={"J0": "C0"},
        object_rotation=np.eye(3).tolist(),
        target_body_scale=2.,
        clip_id="gltf_actual_motion", display_name="Imported Source",
        intent="IMPORTED_SOURCE_CLIP", loop=False,
    )
    assert len(proposal.tracks) == 1
    assert proposal.metadata["source_animation_rights_qualified"] is False
    canonical = mint_canonical_motion_v2(qualify_control_motion_v1(
        proposal, rig=rig, mechanics=mechanics,
    ))
    assert len(canonical.control_tracks) == 1
    assert canonical.control_tracks[0].canonical_control_id == "C0"
    assert canonical.duration_seconds == 1.


def test_gltf_motion_materializer_refuses_unknown_animation_and_unmeasured_body(tmp_path):
    source = _real_gltf_fixture(tmp_path)
    with pytest.raises(QualificationError, match="ANIMATION_SELECTION_NOT_UNIQUE"):
        materialize_gltf_source_rig_motion_v1(
            source, animation_name="Unknown", sample_rate_hz=30,
        )
    with pytest.raises(QualificationError, match="SELECTOR_INVALID"):
        materialize_gltf_source_rig_motion_v1(
            source, animation_name="MoveAndTurn", sample_rate_hz=0,
        )
    doc = json.loads(source.read_text())
    doc["nodes"][2]["translation"] = [0., 0., 0.]
    source.write_text(json.dumps(doc) + "\n")
    with pytest.raises(QualificationError, match="JOINT_FRAME_BONE_DEGENERATE"):
        materialize_gltf_source_rig_motion_v1(
            source, animation_name="MoveAndTurn",
        )
