from __future__ import annotations

"""DIAGNOSTIC/OPT-IN FALLBACK ONLY: synthetic wing descent control clip.

CLIP-FIRST PRODUCT RULE: prefer imported licensed flying/wing animation via\nMotionSourceClip.v2 + explicit retarget and authored root descent overlay.\nNever select this synthetic flap as a product.motion default or as evidence\nthat the generated wing rig is controllable by a real source clip.\n\nThis is *not* a wing classifier, semantic-to-socket guess, motion diffusion,
aerodynamics or independently observed physics. It provides a deterministic
native control-space source for the already active product.motion v2 input
`RealSaS.ControlMotionClipProposalIR`. No new motion authority or control
is synthesized: exact ROOT and two distinct FK controls must pre-exist on the
admitted AXIS CanonicalRig. Model-predicted wing component ownership/attachment
must separately pass its Compiler and source/artist admission tests.
"""

from dataclasses import dataclass
import math

from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1
from .control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,
    ControlMotionTrackProposalIRV1,
    ControlMotionKeyProposalIRV1,
    seal_control_motion_proposal_v1,
    qualify_control_motion_v1,
)
from .types import QualificationError


@dataclass(frozen=True)
class ExplicitHumanoidWingDescentV1:
    root_control_id: str
    left_wing_control_id: str
    right_wing_control_id: str
    left_local_axis: tuple[float, float, float]
    right_local_axis: tuple[float, float, float]
    descent_meters: float
    duration_seconds: float
    wing_cycles: int
    flap_amplitude_radians: float
    sample_rate_hz: int = 60
    clip_id: str = "DECLARED_WING_DESCENT"
    display_name: str = "Wing Descent"


def _unit_xyz(xyz: tuple[float, float, float]) -> tuple[float, float, float]:
    if not isinstance(xyz, tuple) or len(xyz) != 3:
        raise QualificationError("WING_DESCENT_AXIS_DOMAIN")
    try:
        values = tuple(float(x) for x in xyz)
    except (TypeError, ValueError, OverflowError) as exc:
        raise QualificationError("WING_DESCENT_AXIS_DOMAIN") from exc
    if not all(math.isfinite(v) for v in values):
        raise QualificationError("WING_DESCENT_AXIS_DOMAIN")
    size = math.sqrt(sum(v*v for v in values))
    if size < 1e-7:
        raise QualificationError("WING_DESCENT_AXIS_ZERO")
    return tuple(v/size for v in values)


def _quat(axis: tuple[float, float, float], angle: float):
    h = angle*0.5
    s = math.sin(h)
    return (math.cos(h), s*axis[0], s*axis[1], s*axis[2])


def author_explicit_humanoid_wing_descent_v1(
    *,
    rig: CanonicalRigIRV2,
    mechanics: CanonicalMechanicsIRV1,
    intent: ExplicitHumanoidWingDescentV1,
) -> ControlMotionClipProposalIRV1:
    """Produce exact qualified control-domain candidates for product.motion.

    The left/right label is an *artist declaration*, never inferred from
    geometry proximity, texture or joint name. Rig/skinning/sockets and
    component ownership remain upstream evidence obligations.
    """
    if not isinstance(rig, CanonicalRigIRV2) or not isinstance(
        mechanics, CanonicalMechanicsIRV1
    ) or not isinstance(intent, ExplicitHumanoidWingDescentV1):
        raise QualificationError("WING_DESCENT_CANONICAL_INPUT_REQUIRED")
    if (
        rig.rig_lineage_hash != mechanics.rig_lineage_hash
        or rig.control_program_hash != mechanics.control_program_hash
        or rig.mesh_lineage_hash != mechanics.mesh_lineage_hash
        or not all(isinstance(s, str) and s.strip() for s in (
            intent.root_control_id, intent.left_wing_control_id,
            intent.right_wing_control_id, intent.clip_id, intent.display_name,
        ))
        or len({
            intent.root_control_id, intent.left_wing_control_id,
            intent.right_wing_control_id,
        }) != 3
    ):
        raise QualificationError("WING_DESCENT_CANONICAL_CONTROL_OR_PARENT_DRIFT")
    controls = {c.canonical_control_id: c for c in rig.controls}
    selected = [
        controls.get(intent.root_control_id),
        controls.get(intent.left_wing_control_id),
        controls.get(intent.right_wing_control_id),
    ]
    if (
        any(c is None for c in selected)
        or selected[0].control_kind != "ROOT"
        or any(c.control_kind != "FK" or len(c.target_canonical_joint_ids) != 1
               for c in selected[1:])
        or selected[1].target_canonical_joint_ids ==
           selected[2].target_canonical_joint_ids
    ):
        raise QualificationError("WING_DESCENT_REQUIRES_TWO_DISTINCT_FK_AND_ROOT")
    if (
        not isinstance(intent.sample_rate_hz, int)
        or not 15 <= intent.sample_rate_hz <= 120
        or not isinstance(intent.wing_cycles, int)
        or not 1 <= intent.wing_cycles <= 32
        or not all(math.isfinite(float(v)) for v in (
            intent.descent_meters, intent.duration_seconds,
            intent.flap_amplitude_radians,
        ))
        or not 0.0 < intent.duration_seconds <= 8.0
        or intent.descent_meters <= 0.0
        or not 0.01 <= intent.flap_amplitude_radians <= 1.5
    ):
        raise QualificationError("WING_DESCENT_INTENT_NUMERIC_DOMAIN")
    total_steps = int(round(intent.duration_seconds * intent.sample_rate_hz))
    if not 2 <= total_steps <= 511:
        raise QualificationError("WING_DESCENT_FRAME_BUDGET")
    left_axis = _unit_xyz(intent.left_local_axis)
    right_axis = _unit_xyz(intent.right_local_axis)
    sampled = [intent.duration_seconds * i / total_steps
               for i in range(total_steps+1)]
    root = []
    left = []
    right = []
    for t in sampled:
        progress = t / intent.duration_seconds
        phase = math.sin(2.0 * math.pi * intent.wing_cycles * progress)
        root.append(ControlMotionKeyProposalIRV1(
            time_seconds=t,
            translation=(0.0, -intent.descent_meters * progress, 0.0),
        ))
        left.append(ControlMotionKeyProposalIRV1(
            time_seconds=t,
            rotation_quat_wxyz=_quat(
                left_axis, intent.flap_amplitude_radians * phase,
            ),
        ))
        right.append(ControlMotionKeyProposalIRV1(
            time_seconds=t,
            rotation_quat_wxyz=_quat(
                right_axis, -intent.flap_amplitude_radians * phase,
            ),
        ))
    proposal = seal_control_motion_proposal_v1(
        ControlMotionClipProposalIRV1(
            proposal_clip_id=intent.clip_id,
            display_name=intent.display_name,
            intent="HUMANOID_DESCENT_WING_FLAP_EXPLICIT_AUTHOR",
            duration_seconds=intent.duration_seconds,
            loop=False,
            tracks=tuple(
                ControlMotionTrackProposalIRV1(
                    proposal_track_id=key,
                    canonical_control_id=control_id,
                    keys=tuple(keys),
                )
                for key, control_id, keys in (
                    ("DECLARED_ROOT_DESCENT", intent.root_control_id, root),
                    ("DECLARED_LEFT_WING_FLAP", intent.left_wing_control_id, left),
                    ("DECLARED_RIGHT_WING_FLAP", intent.right_wing_control_id, right),
                )
            ),
            rig_lineage_hash=rig.rig_lineage_hash,
            control_program_hash=rig.control_program_hash,
            mechanics_lineage_hash=mechanics.mechanics_lineage_hash,
            metadata={
                "authoring_policy": "EXPLICIT_ARTIST_WING_CONTROLS_V1",
                "wing_control_identity_source": "ARTIST_DECLARED_NOT_DISCOVERED",
                "root_vertical_descent": True,
                "simulation_is_separate_mechanics_domain": True,
                "source_motion_or_physics_authority": False,
                "learned_motion": False,
            },
        )
    )
    qualify_control_motion_v1(proposal, rig=rig, mechanics=mechanics)
    return proposal


__all__ = [
    "ExplicitHumanoidWingDescentV1",
    "author_explicit_humanoid_wing_descent_v1",
]
