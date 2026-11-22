#!/usr/bin/env python3
from __future__ import annotations

"""Real glTF/GLB skeletal animation -> SourceRigMotion.v1, for exact retarget.

Unlike the Blender MotionSourceClip.v2 adapter, glTF animation channels are
authored *absolute node-local TRS*, not already derived-frame normalized delta.
A direct field rename would silently corrupt every bone. Reconstruct glTF
world matrices, compute world skin deltas against native rest, re-express the
result in the repository's derived-joint-frame basis, and sample the actual
source interpolation before passing it to existing retargeting.

No joint correspondence guesses, Motion qualification, source licensing claim,
mesh/skin authority or native/Graphics ProductProof is created here.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from compiler.realsas_compiler_core.joint_frames_v1 import (
    derive_joint_frames_from_rows,
)
from compiler.realsas_compiler_core.types import QualificationError
from tools.corpus.gltf_bind_scene_v1 import SourceGLTF
from tools.corpus.build_gltf_animation_canonical_replay_v1 import (
    base_trs, local, sample,
)

SCHEMA = "RealSaS.SourceRigMotion.v1"
MAX_JOINTS = 512
MAX_SAMPLES = 1024


def _fail(code: str):
    raise QualificationError("GLTF_MOTION_RETARGET_SOURCE:" + code)


def _rigid(m, *, code: str) -> None:
    rot = m[:3, :3]
    if (
        m.shape != (4, 4)
        or not np.isfinite(m).all()
        or not np.allclose(rot.T @ rot, np.eye(3), rtol=0., atol=1.e-4)
        or not 0.9999 < np.linalg.det(rot) < 1.0001
    ):
        _fail(code)


def materialize_gltf_source_rig_motion_v1(
    path: Path, *, animation_name: str, skin_index: int = 0,
    sample_rate_hz: int = 30,
) -> dict:
    p = Path(path).resolve()
    if not p.is_file() or p.suffix.lower() not in (".gltf", ".glb"):
        _fail("SOURCE_GLTF_REQUIRED")
    if (
        type(animation_name) is not str or not animation_name.strip()
        or type(skin_index) is not int or skin_index < 0
        or type(sample_rate_hz) is not int or not 1 <= sample_rate_hz <= 120
    ):
        _fail("SELECTOR_INVALID")
    g = SourceGLTF(p)
    nodes = list(g.doc.get("nodes") or ())
    skins = g.doc.get("skins") or ()
    animations = g.doc.get("animations") or ()
    if skin_index >= len(skins):
        _fail("SKIN_NOT_FOUND")
    matching = [a for a in animations if a.get("name") == animation_name]
    if len(matching) != 1:
        _fail("ANIMATION_SELECTION_NOT_UNIQUE")
    animation = matching[0]
    joint_nodes = list(skins[skin_index].get("joints") or ())
    if (
        not 1 <= len(joint_nodes) <= MAX_JOINTS
        or len(set(joint_nodes)) != len(joint_nodes)
        or any(type(idx) is not int or not 0 <= idx < len(nodes) for idx in joint_nodes)
    ):
        _fail("SOURCE_SKIN_JOINTS_INVALID")
    joint_set = set(joint_nodes)
    joint_parent = {}
    for i in joint_nodes:
        parent = g.parents.get(i)
        while parent is not None and parent not in joint_set:
            parent = g.parents.get(parent)
        joint_parent[i] = parent
    if sum(parent is None for parent in joint_parent.values()) != 1:
        _fail("SOURCE_JOINT_TREE_NOT_SINGLE_ROOT")
    # Include node index in ID so duplicate bone names cannot alias.
    ids = {
        idx: "GLTF:%04d:%s" % (idx, str(nodes[idx].get("name") or "unnamed"))
        for idx in joint_nodes
    }
    rest_world = [g.world(i).astype(np.float64) for i in range(len(nodes))]
    if any(not np.isfinite(m).all() for m in rest_world):
        _fail("NONFINITE_REST_MATRIX")
    source_rows = [
        {
            "source_joint_id": ids[j],
            "parent_source_joint_id": (
                None if joint_parent[j] is None else ids[joint_parent[j]]
            ),
            "rest_position": rest_world[j][:3, 3].tolist(),
        }
        for j in joint_nodes
    ]
    frames = derive_joint_frames_from_rows(
        source_rows, joint_id_key="source_joint_id",
        parent_id_key="parent_source_joint_id", position_key="rest_position",
    )
    ref = {}
    for j in joint_nodes:
        frame = frames[ids[j]]
        matrix = np.eye(4, dtype=np.float64)
        matrix[:3, :3] = np.asarray(frame.rotation_matrix, np.float64)
        matrix[:3, 3] = np.asarray(frame.rest_position, np.float64)
        _rigid(matrix, code="DERIVED_REST_FRAME_INVALID")
        ref[j] = matrix

    samplers = animation.get("samplers") or ()
    channels = animation.get("channels") or ()
    if not samplers or not channels:
        _fail("ANIMATION_CHANNELS_MISSING")
    track_channels = {}
    all_times = []
    for channel in channels:
        target = channel.get("target") or {}
        if target.get("node") is None:
            _fail("NON_NODE_CHANNEL")
        node = int(target["node"])
        if not 0 <= node < len(nodes):
            _fail("CHANNEL_NODE_OUTSIDE_SCENE")
        path_name = target.get("path")
        if path_name not in ("rotation", "translation", "scale"):
            _fail("UNSUPPORTED_ANIMATED_CHANNEL")
        key = (node, path_name)
        if key in track_channels:
            _fail("DUPLICATE_TRS_CHANNEL")
        idx = int(channel.get("sampler", -1))
        if not 0 <= idx < len(samplers):
            _fail("SAMPLER_UNRESOLVED")
        sampler = samplers[idx]
        mode = str(sampler.get("interpolation", "LINEAR"))
        if mode not in ("LINEAR", "STEP", "CUBICSPLINE"):
            _fail("INTERPOLATION_UNSUPPORTED")
        t = np.asarray(g.accessor(int(sampler["input"])), np.float64).reshape(-1)
        vals = np.asarray(g.accessor(int(sampler["output"])), np.float64)
        if (
            not len(t) or not np.isfinite(t).all()
            or np.any(np.diff(t) <= 0.) or not np.isfinite(vals).all()
            or vals.shape[0] != (3 if mode == "CUBICSPLINE" else 1) * len(t)
        ):
            _fail("KEYFRAME_ARRAY_INVALID")
        track_channels[key] = (t, vals, mode)
        all_times.extend(t.tolist())
    tmin, tmax = min(all_times), max(all_times)
    if abs(tmin) > 1.e-6 or not 0. < tmax <= 60.:
        _fail("SOURCE_TIME_RANGE_UNSUPPORTED")
    sample_count = int(np.ceil(tmax * sample_rate_hz)) + 1
    if not 2 <= sample_count <= MAX_SAMPLES:
        _fail("SAMPLE_BUDGET_EXCEEDED")
    times = np.linspace(0., tmax, sample_count, dtype=np.float64)
    base = [base_trs(n) for n in nodes]
    if any(base[node] is None for node, _ in track_channels):
        _fail("ANIMATED_MATRIX_NODE")
    for i, b in enumerate(base):
        if b is not None and (
            not np.isfinite(b["translation"]).all()
            or not np.isfinite(b["rotation"]).all()
            or not np.allclose(b["scale"], 1., atol=5.e-5, rtol=0.)
        ):
            # Static source uniform/nonuniform scale needs separate frame
            # normalization and cannot be erased by an animation adapter.
            _fail("SOURCE_SCALED_REST_NODE")
    for m in rest_world:
        _rigid(m, code="SOURCE_REST_NOT_RIGID")
    positions = np.stack([rest_world[j][:3, 3] for j in joint_nodes])
    bounds = np.ptp(positions, axis=0)
    source_body_scale = float(np.max(bounds))
    if source_body_scale <= 1.e-8:
        _fail("SOURCE_BODY_SCALE_UNDETERMINED")

    keyed = {j: [] for j in joint_nodes}
    for time in times:
        sampled = [None if b is None else {k: v.copy() for k, v in b.items()}
                   for b in base]
        for (node, path_name), (t, values, mode) in track_channels.items():
            val = sample(t, values, mode, path_name, float(time))
            if path_name == "scale" and not np.allclose(
                val, 1., atol=5.e-5, rtol=0.,
            ):
                _fail("SOURCE_ANIMATED_SCALE_UNSUPPORTED")
            sampled[node][path_name] = val

        world_cache = {}
        def world(index):
            if index in world_cache:
                return world_cache[index]
            node = nodes[index]
            matrix = (
                local(sampled[index]) if sampled[index] is not None
                else np.asarray(node["matrix"], np.float64).reshape(4, 4).T
            )
            pidx = g.parents.get(index)
            if pidx is not None:
                matrix = world(pidx) @ matrix
            world_cache[index] = matrix
            return matrix

        # Skin transforms relative to the SOURCE rest pose. No source root
        # location/axis or non-joint ancestor is discarded.
        posed_skin = {
            j: world(j) @ np.linalg.inv(rest_world[j])
            for j in joint_nodes
        }
        for j in joint_nodes:
            _rigid(posed_skin[j], code="SOURCE_POSED_NONRIGID")
            parent = joint_parent[j]
            parent_skin = (
                np.eye(4) if parent is None else posed_skin[parent]
            )
            # The existing retargeter composes
            #   posed[j] = skin[parent] @ derived_rest[j] @ D[j].
            # Thus this is the UNIQUE D that reconstructs source skin[j].
            D = (
                np.linalg.inv(ref[j]) @ np.linalg.inv(parent_skin)
                @ posed_skin[j] @ ref[j]
            )
            _rigid(D, code="DERIVED_DELTA_NONRIGID")
            q = Rotation.from_matrix(D[:3, :3]).as_quat()
            if keyed[j] and np.dot(
                q, keyed[j][-1]["local_rotation_quat_xyzw"],
            ) < 0.:
                q = -q
            keyed[j].append({
                "time_seconds": float(time),
                "local_rotation_quat_xyzw": q.tolist(),
                "local_translation_xyz": (
                    D[:3, 3] / source_body_scale
                ).tolist(),
                "local_scale_xyz": [1., 1., 1.],
            })

    source_bytes = p.read_bytes()
    return {
        "schema_version": SCHEMA,
        "source_skeleton": source_rows,
        "tracks": [
            {"source_joint_id": ids[j], "keyframes": keyed[j]}
            for j in joint_nodes
        ],
        "metadata": {
            "source_body_scale": source_body_scale,
            "source_body_scale_method": "REST_JOINT_AXIAL_AABB_EXTENT",
            "source_asset_sha256": sha256(source_bytes).hexdigest(),
            "source_asset_type": "GLTF2",
            "skin_index": skin_index,
            "original_animation_name": animation_name,
            "sample_rate_hz": sample_rate_hz,
            "gltf_export_unit_scale_noise_tolerance": 5.e-5,
            "sampling_policy": "UNIFORM_SOURCE_INTERPOLATION_REPLAY_V1",
            "sampled_track_count": len(joint_nodes),
            "retarget_coordinate_semantics": (
                "SOURCE_SKIN_RELATIVE_REST_TO_DERIVED_JOINT_FRAMES"
            ),
            "original_source_motion_rights_qualified": False,
            "source_mesh_used_as_product_authority": False,
            "source_skin_used_as_product_authority": False,
            "source_skeleton_used_as_target_rig": False,
            "source_physics_qualified": False,
            "independent_pose_parity_qualified": False,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--animation-name", required=True)
    parser.add_argument("--skin-index", type=int, default=0)
    parser.add_argument("--sample-rate-hz", type=int, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        _fail("OUTPUT_EXISTS")
    result = materialize_gltf_source_rig_motion_v1(
        args.source, animation_name=args.animation_name,
        skin_index=args.skin_index, sample_rate_hz=args.sample_rate_hz,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n", encoding="utf-8",
    )
    print(json.dumps({
        "schema": SCHEMA,
        "source_sha256": result["metadata"]["source_asset_sha256"],
        "animation_name": args.animation_name,
        "joint_count": len(result["source_skeleton"]),
        "key_count": len(result["tracks"][0]["keyframes"]),
        "authority": "SOURCE_CLIP_CANDIDATE_NOT_PRODUCT",
    }, sort_keys=True))


if __name__ == "__main__":
    main()
