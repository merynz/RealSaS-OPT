from __future__ import annotations

"""Licensed source clip candidate v2 -> product.motion SourceRigMotion.v1.

A bridge for real Blender-extracted Quaternius/FBX clips and other clips
meeting the same typed source schema. This is NOT a source-rig conversion
algorithm, skeleton guess, or grant of redistribution/physics authority.
No animated joint is silently omitted; unknown controls still ABSTAIN at
the existing explicit correspondence-driven retargeter.
"""

import math
from collections.abc import Mapping
from hashlib import sha256
import json
from typing import Any

from .types import QualificationError

SOURCE_SCHEMA = "RealSaS.MotionSourceClip.v2"
TARGET_SCHEMA = "RealSaS.SourceRigMotion.v1"
REQUIRED_CHANNELS = (
    "LOCAL_ROTATION_QUAT_XYZW",
    "LOCAL_TRANSLATION_XYZ",
    "LOCAL_SCALE_XYZ",
)
MAX_JOINTS = 512
MAX_KEYS_PER_JOINT = 8192
MAX_TIME_SECONDS = 86400.0


def _sha(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        v in "0123456789abcdef" for v in value
    )


def _numbers(value: object, count: int, code: str) -> tuple[float, ...]:
    if not isinstance(value, (list, tuple)) or len(value) != count:
        raise QualificationError(code)
    try:
        out = tuple(float(v) for v in value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QualificationError(code) from exc
    if not all(math.isfinite(v) for v in out):
        raise QualificationError(code)
    return out


def bridge_motion_source_clip_v2_to_source_rig_motion_v1(
    payload: Mapping[str, Any], *, expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Preserve exact source curves and source metadata under a typed adapter.

    The expected checksum is over the canonical JSON bytes of the parsed
    payload. At CAS level the caller additionally authenticates original
    object bytes; these are different identities, and both are preserved.
    """
    if not isinstance(payload, Mapping) or payload.get("schema") != SOURCE_SCHEMA:
        raise QualificationError("MOTION_CLIP_V2_SOURCE_SCHEMA_REQUIRED")
    if (
        payload.get("source_space") != "SOURCE_RIG_TRACKS_V2"
        or payload.get("coordinate_frame") != "REALSAS_OBJECT_FRAME_V1"
        or payload.get("joint_frame_semantics") != "REALSAS_DERIVED_JOINT_FRAME_V1"
        or tuple(payload.get("channel_contract") or ()) != REQUIRED_CHANNELS
        or type(payload.get("loop")) is not bool
    ):
        raise QualificationError("MOTION_CLIP_V2_COORDINATE_AND_CHANNEL_CONTRACT")
    clip_id, kind = payload.get("clip_id"), payload.get("clip_kind")
    if any(type(v) is not str or not v.strip() for v in (clip_id, kind)):
        raise QualificationError("MOTION_CLIP_V2_IDENTITY_REQUIRED")
    duration = float(payload.get("duration_seconds", 0.))
    if not math.isfinite(duration) or not 0. < duration <= MAX_TIME_SECONDS:
        raise QualificationError("MOTION_CLIP_V2_DURATION_INVALID")
    meta = payload.get("metadata")
    if not isinstance(meta, Mapping):
        raise QualificationError("MOTION_CLIP_V2_METADATA_REQUIRED")
    scale = float(meta.get("source_body_scale", 0.))
    if not math.isfinite(scale) or scale <= 0.:
        raise QualificationError("MOTION_CLIP_V2_BODY_SCALE_INVALID")
    if (
        not _sha(meta.get("source_fbx_sha256"))
        or not _sha(meta.get("license_evidence_sha256"))
        or meta.get("motion_semantics_only") is not True
        or any(meta.get(flag) is not False for flag in (
            "source_mesh_used_as_product_authority",
            "source_skin_used_as_product_authority",
            "source_material_used_as_product_authority",
            "source_texture_used_as_product_authority",
            "source_skeleton_used_as_final_target_authority",
        ))
    ):
        raise QualificationError("MOTION_CLIP_V2_PROVENANCE_OR_AUTHORITY_INVALID")
    skeleton = payload.get("source_skeleton")
    tracks = payload.get("tracks")
    if (
        not isinstance(skeleton, (tuple, list))
        or not 1 <= len(skeleton) <= MAX_JOINTS
        or not isinstance(tracks, (tuple, list))
        or len(tracks) != len(skeleton)
    ):
        raise QualificationError("MOTION_CLIP_V2_SKELETON_OR_TRACK_COUNT")
    parents: dict[str, str | None] = {}
    for row in skeleton:
        if not isinstance(row, Mapping):
            raise QualificationError("MOTION_CLIP_V2_JOINT_DOMAIN")
        jid = row.get("source_joint_id")
        parent = row.get("parent_source_joint_id")
        if (
            type(jid) is not str or not jid.strip() or jid in parents
            or (parent is not None and (type(parent) is not str or not parent.strip()))
        ):
            raise QualificationError("MOTION_CLIP_V2_JOINT_IDENTITY")
        _numbers(row.get("rest_position"), 3, "MOTION_CLIP_V2_JOINT_REST_INVALID")
        parents[jid] = parent
    if sum(parent is None for parent in parents.values()) != 1:
        raise QualificationError("MOTION_CLIP_V2_ONE_ROOT_REQUIRED")
    if any(parent is not None and parent not in parents for parent in parents.values()):
        raise QualificationError("MOTION_CLIP_V2_JOINT_PARENT_UNRESOLVED")
    for sid in parents:
        visited = set()
        cur = sid
        while cur is not None:
            if cur in visited:
                raise QualificationError("MOTION_CLIP_V2_JOINT_CYCLE")
            visited.add(cur)
            cur = parents[cur]
    indexed = {}
    for row in tracks:
        if not isinstance(row, Mapping):
            raise QualificationError("MOTION_CLIP_V2_TRACK_DOMAIN")
        sid = row.get("source_joint_id")
        keys = row.get("keyframes")
        if (
            sid not in parents or sid in indexed
            or not isinstance(keys, (tuple, list))
            or not 1 <= len(keys) <= MAX_KEYS_PER_JOINT
        ):
            raise QualificationError("MOTION_CLIP_V2_TRACK_ADDRESS_INVALID")
        previous = -1.
        for key in keys:
            if not isinstance(key, Mapping):
                raise QualificationError("MOTION_CLIP_V2_KEY_DOMAIN")
            t = float(key.get("time_seconds", -1.))
            if not math.isfinite(t) or not previous < t <= duration + 1.e-8:
                raise QualificationError("MOTION_CLIP_V2_KEY_TIME_INVALID")
            previous = t
            quat = _numbers(
                key.get("local_rotation_quat_xyzw"), 4,
                "MOTION_CLIP_V2_ROTATION_INVALID",
            )
            if abs(sum(v * v for v in quat) - 1.) > 3.e-3:
                raise QualificationError("MOTION_CLIP_V2_ROTATION_NOT_UNIT")
            _numbers(
                key.get("local_translation_xyz"), 3,
                "MOTION_CLIP_V2_TRANSLATION_INVALID",
            )
            sizes = _numbers(
                key.get("local_scale_xyz"), 3,
                "MOTION_CLIP_V2_SCALE_INVALID",
            )
            if any(abs(v - 1.) > 1.e-6 for v in sizes):
                raise QualificationError("MOTION_CLIP_V2_ANIMATED_SCALE_UNSUPPORTED")
        if abs(float(keys[0]["time_seconds"])) > 1.e-8 or (
            abs(float(keys[-1]["time_seconds"]) - duration) > 1.e-6
        ):
            raise QualificationError("MOTION_CLIP_V2_TRACK_INTERVAL_INCOMPLETE")
        indexed[sid] = keys
    if set(indexed) != set(parents):
        raise QualificationError("MOTION_CLIP_V2_TRACK_COVERAGE")
    raw = json.dumps(
        dict(payload), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    digest = sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise QualificationError("MOTION_CLIP_V2_CONTENT_DIGEST_DRIFT")
    # Original values are deliberately preserved. Rest-frame transform,
    # source-body normalization, and skipped-ancestor handling belong to
    # the existing retargeter; no generated joint identities enter here.
    result = dict(payload)
    result["schema_version"] = TARGET_SCHEMA
    result["metadata"] = {
        **dict(meta),
        "source_clip_schema": SOURCE_SCHEMA,
        "source_clip_sha256": digest,
        "source_clip_authority": "EXTRACTED_MOTION_CANDIDATE_NO_SOURCE_PROOF",
        "source_motion_rights_qualified": False,
        "no_generated_skeleton_or_correspondences": True,
    }
    return result


__all__ = [
    "SOURCE_SCHEMA", "TARGET_SCHEMA",
    "bridge_motion_source_clip_v2_to_source_rig_motion_v1",
]
