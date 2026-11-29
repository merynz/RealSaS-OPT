from __future__ import annotations

"""Deterministic runtime sampling for CanonicalMotionIR.v2.

Sampling yields animator-control transforms consumed by Mechanics.  It never
writes deform-joint tracks and never bypasses the rig constraint program.
"""

from typing import Sequence
from dataclasses import dataclass
from bisect import bisect_left
import math

import numpy as np

from .canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1
from .canonical_motion_ir_v2 import CanonicalMotionIRV2, canonical_motion_lineage_hash_v2
from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .mechanics_control_solver_v1 import ControlTransformIRV1, MechanicsPoseIRV1, solve_control_pose_v1
from .types import QualificationError


def _normalize_quat(value: Sequence[float]) -> np.ndarray:
    q = np.asarray(tuple(map(float, value)), dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all():
        raise QualificationError("MOTION_RUNTIME_QUAT_INVALID")
    norm = float(np.linalg.norm(q))
    if norm <= 1.0e-12:
        raise QualificationError("MOTION_RUNTIME_QUAT_DEGENERATE")
    return q / norm


def _slerp(a: Sequence[float], b: Sequence[float], alpha: float) -> tuple[float, float, float, float]:
    qa = _normalize_quat(a)
    qb = _normalize_quat(b)
    dot = float(np.dot(qa, qb))
    if dot < 0.0:
        qb = -qb
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        q = qa + float(alpha) * (qb - qa)
        q = q / float(np.linalg.norm(q))
    else:
        theta0 = math.acos(dot)
        sin0 = math.sin(theta0)
        theta = theta0 * float(alpha)
        s0 = math.sin(theta0 - theta) / sin0
        s1 = math.sin(theta) / sin0
        q = s0 * qa + s1 * qb
    return tuple(float(x) for x in q)  # type: ignore[return-value]


def _sample_time(motion: CanonicalMotionIRV2, time_seconds: float) -> float:
    t = float(time_seconds)
    duration = float(motion.duration_seconds)
    if not math.isfinite(t) or duration <= 0.0:
        raise QualificationError("MOTION_RUNTIME_TIME_INVALID")
    if motion.loop:
        if t == duration:
            return duration
        return t % duration
    return min(max(t, 0.0), duration)


@dataclass(frozen=True,eq=False)
class PreparedControlMotionV2:
    """Session-owned index of an exact, qualified immutable control clip."""
    motion: CanonicalMotionIRV2
    rig: CanonicalRigIRV2
    mechanics: CanonicalMechanicsIRV1
    track_times: tuple[tuple[float,...], ...]


def prepare_control_motion_v2(motion, *, rig, mechanics) -> PreparedControlMotionV2:
    if (motion.rig_lineage_hash!=rig.rig_lineage_hash
        or motion.control_program_hash!=rig.control_program_hash
        or motion.mechanics_lineage_hash!=mechanics.mechanics_lineage_hash
        or mechanics.rig_lineage_hash!=rig.rig_lineage_hash
        or mechanics.control_program_hash!=rig.control_program_hash
        or motion.motion_lineage_hash!=canonical_motion_lineage_hash_v2(motion)):
        raise QualificationError("MOTION_PREPARED_PARENT_OR_CLIP_DRIFT")
    duration=float(motion.duration_seconds)
    if not math.isfinite(duration) or duration<=0.:
        raise QualificationError("MOTION_RUNTIME_TIME_INVALID")
    controls={c.canonical_control_id for c in rig.controls}
    seen=set();times=[]
    for track in motion.control_tracks:
        cid=track.canonical_control_id
        if cid not in controls or cid in seen:
            raise QualificationError("MOTION_PREPARED_CONTROL_ADDRESS_INVALID")
        seen.add(cid)
        ts=tuple(float(k.time_seconds) for k in track.keys)
        if (not ts or any(not math.isfinite(t) or not 0.<=t<=duration for t in ts)
            or any(b<=a for a,b in zip(ts,ts[1:]))):
            raise QualificationError("MOTION_RUNTIME_KEY_ORDER_DRIFT")
        times.append(ts)
    return PreparedControlMotionV2(motion,rig,mechanics,tuple(times))


def sample_control_transforms_v2(
    motion: CanonicalMotionIRV2,
    *,
    rig: CanonicalRigIRV2,
    mechanics: CanonicalMechanicsIRV1,
    time_seconds: float,
    prepared: PreparedControlMotionV2 | None = None,
) -> tuple[ControlTransformIRV1, ...]:
    if prepared is not None and (type(prepared) is not PreparedControlMotionV2
        or prepared.motion is not motion or prepared.rig is not rig or prepared.mechanics is not mechanics):
        raise QualificationError("MOTION_PREPARED_PARENT_OR_CLIP_DRIFT")
    if motion.rig_lineage_hash != rig.rig_lineage_hash:
        raise QualificationError("MOTION_RUNTIME_RIG_LINEAGE_DRIFT")
    if motion.control_program_hash != rig.control_program_hash:
        raise QualificationError("MOTION_RUNTIME_CONTROL_PROGRAM_DRIFT")
    if motion.mechanics_lineage_hash != mechanics.mechanics_lineage_hash:
        raise QualificationError("MOTION_RUNTIME_MECHANICS_LINEAGE_DRIFT")
    control_ids = {c.canonical_control_id for c in rig.controls} if prepared is None else None
    t = _sample_time(motion, time_seconds)
    out: list[ControlTransformIRV1] = []
    for track_index,track in enumerate(motion.control_tracks):
        if control_ids is not None and track.canonical_control_id not in control_ids:
            raise QualificationError("MOTION_RUNTIME_CONTROL_UNKNOWN")
        keys = track.keys
        if not keys:
            raise QualificationError("MOTION_RUNTIME_TRACK_EMPTY")
        if t <= keys[0].time_seconds:
            left = right = keys[0]
            alpha = 0.0
        elif t >= keys[-1].time_seconds:
            left = right = keys[-1]
            alpha = 0.0
        else:
            left = keys[0]
            right = keys[-1]
            if prepared is not None:
                # At an exact interior key the reference chooses the interval
                # ending at that key, retaining quaternion sign semantics.
                index=bisect_left(prepared.track_times[track_index],t)
                left,right=keys[index-1],keys[index]
            else:
                for index in range(len(keys) - 1):
                    if keys[index].time_seconds <= t <= keys[index + 1].time_seconds:
                        left, right = keys[index], keys[index + 1]
                        break
            span = float(right.time_seconds - left.time_seconds)
            if span <= 0.0:
                raise QualificationError("MOTION_RUNTIME_KEY_ORDER_DRIFT")
            alpha = float((t - left.time_seconds) / span)
        translation = tuple(
            float((1.0 - alpha) * a + alpha * b)
            for a, b in zip(left.translation, right.translation)
        )
        scale = tuple(
            float((1.0 - alpha) * a + alpha * b)
            for a, b in zip(left.scale, right.scale)
        )
        rotation = _slerp(left.rotation_quat_wxyz, right.rotation_quat_wxyz, alpha)
        out.append(ControlTransformIRV1(
            canonical_control_id=track.canonical_control_id,
            translation=translation,  # type: ignore[arg-type]
            rotation_quat_wxyz=rotation,
            scale=scale,  # type: ignore[arg-type]
        ))
    return tuple(out)


def solve_motion_pose_v2(
    motion: CanonicalMotionIRV2,
    *,
    rig: CanonicalRigIRV2,
    mechanics: CanonicalMechanicsIRV1,
    time_seconds: float,
) -> MechanicsPoseIRV1:
    controls = sample_control_transforms_v2(
        motion,
        rig=rig,
        mechanics=mechanics,
        time_seconds=time_seconds,
    )
    return solve_control_pose_v1(rig, controls)


__all__ = ["sample_control_transforms_v2", "solve_motion_pose_v2",
           "PreparedControlMotionV2", "prepare_control_motion_v2"]
