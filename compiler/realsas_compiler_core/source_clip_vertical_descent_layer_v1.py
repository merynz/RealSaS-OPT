from __future__ import annotations

"""Clip-FIRST wing/body motion: preserve imported clip, add authored root travel.

TailorRig++ puppets can receive REAL flying/wing clips from the source-rig
retargeter. If the artist asks the character to DESCEND, that root translation
is a small independently editable control layer, not a generated wing-flap
curve or a learned aerodynamics claim.

Source motion is resampled in its canonical control space; its every non-root
joint/FK curve is transported without change at corresponding samples. Only
the pre-existing ROOT's local translation receives an explicit -Y offset.
The new clip MUST go through the existing ControlMotion qualification.
"""

import math

from .canonical_motion_ir_v2 import (
    CanonicalMotionIRV2, canonical_motion_lineage_hash_v2,
)
from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1
from .control_motion_runtime_v2 import sample_control_transforms_v2
from .control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,
    ControlMotionTrackProposalIRV1,
    ControlMotionKeyProposalIRV1,
    seal_control_motion_proposal_v1,
    qualify_control_motion_v1,
)
from .types import QualificationError


def layer_authored_root_descent_on_source_clip_v1(
    *, source_clip: CanonicalMotionIRV2,
    rig: CanonicalRigIRV2,
    mechanics: CanonicalMechanicsIRV1,
    root_control_id: str,
    descent_meters: float,
    sample_rate_hz: int = 60,
) -> ControlMotionClipProposalIRV1:
    """Return a qualified candidate: imported clip + artist-authored Y descent.

    The canonical clip must already come from an admitted explicit source
    mapping or external authored controls. No source clip rights or
    source-body / wing landmark correctness are inferred.
    """
    if (
        not isinstance(source_clip, CanonicalMotionIRV2)
        or not isinstance(rig, CanonicalRigIRV2)
        or not isinstance(mechanics, CanonicalMechanicsIRV1)
        or source_clip.motion_lineage_hash
           != canonical_motion_lineage_hash_v2(source_clip)
        or source_clip.rig_lineage_hash != rig.rig_lineage_hash
        or source_clip.control_program_hash != rig.control_program_hash
        or source_clip.mechanics_lineage_hash != mechanics.mechanics_lineage_hash
        or rig.rig_lineage_hash != mechanics.rig_lineage_hash
        or type(root_control_id) is not str or not root_control_id
    ):
        raise QualificationError("SOURCE_CLIP_DESCENT_CANONICAL_PARENT_DRIFT")
    root_controls = [
        c for c in rig.controls if c.canonical_control_id == root_control_id
    ]
    if len(root_controls) != 1 or root_controls[0].control_kind != "ROOT":
        raise QualificationError("SOURCE_CLIP_DESCENT_EXACT_ROOT_REQUIRED")
    if (
        type(descent_meters) not in (float, int)
        or not math.isfinite(descent_meters)
        or descent_meters <= 0.
        or descent_meters > 100.
        or type(sample_rate_hz) is not int
        or not 15 <= sample_rate_hz <= 120
        or not math.isfinite(source_clip.duration_seconds)
        or not 0. < source_clip.duration_seconds <= 60.
    ):
        raise QualificationError("SOURCE_CLIP_DESCENT_NUMERIC_DOMAIN")
    total_steps = int(
        math.ceil(source_clip.duration_seconds * sample_rate_hz)
    )
    if not 1 <= total_steps < 512:
        raise QualificationError("SOURCE_CLIP_DESCENT_FRAME_BUDGET")
    duration = source_clip.duration_seconds
    times = [duration * i / total_steps for i in range(total_steps + 1)]
    tracks = {t.canonical_control_id: [] for t in source_clip.control_tracks}
    if len(tracks) != len(source_clip.control_tracks):
        raise QualificationError("SOURCE_CLIP_DESCENT_DUPLICATE_CONTROL_TRACK")
    tracks.setdefault(root_control_id, [])
    for t in times:
        sampled = sample_control_transforms_v2(
            source_clip, rig=rig, mechanics=mechanics,
            time_seconds=float(t),
        )
        source_by_control = {c.canonical_control_id: c for c in sampled}
        for cid in tracks:
            control = source_by_control.get(cid)
            if cid == root_control_id:
                original_xyz = (
                    control.translation if control is not None else
                    (0., 0., 0.)
                )
                xyz = (
                    float(original_xyz[0]),
                    float(original_xyz[1] - descent_meters * t / duration),
                    float(original_xyz[2]),
                )
            elif control is not None:
                xyz = control.translation
            else:
                raise QualificationError("SOURCE_CLIP_DESCENT_TRACK_REPLAY_MISSING")
            tracks[cid].append(ControlMotionKeyProposalIRV1(
                time_seconds=float(t),
                translation=xyz,
                rotation_quat_wxyz=(
                    control.rotation_quat_wxyz if control is not None
                    else (1., 0., 0., 0.)
                ),
                scale=control.scale if control is not None else (1., 1., 1.),
            ))
    candidate = seal_control_motion_proposal_v1(
        ControlMotionClipProposalIRV1(
            proposal_clip_id=source_clip.canonical_clip_id + ":DESCENT",
            display_name=source_clip.display_name + " (Descending)",
            intent="SOURCE_CLIP_WITH_ARTIST_ROOT_DESCENT",
            duration_seconds=duration,
            loop=False,
            tracks=tuple(
                ControlMotionTrackProposalIRV1(
                    proposal_track_id="SOURCE_REPLAY:" + cid,
                    canonical_control_id=cid,
                    keys=tuple(keys),
                    metadata={"source_clip_control_id": cid,
                              "wing_motion_unchanged": cid != root_control_id},
                )
                for cid, keys in sorted(tracks.items())
            ),
            rig_lineage_hash=rig.rig_lineage_hash,
            control_program_hash=rig.control_program_hash,
            mechanics_lineage_hash=mechanics.mechanics_lineage_hash,
            metadata={
                "authoring_policy": "CLIP_FIRST_ROOT_DESCENT_LAYER_V1",
                "source_canonical_motion_lineage_hash":
                    source_clip.motion_lineage_hash,
                "only_modified_control_id": root_control_id,
                "artist_declared_descent_meters": descent_meters,
                "real_source_clip_rights_qualified": False,
                "learned_or_procedural_wing_flap_generated": False,
                "secondary_cloth_motion_owned_by_mechanics_xpbd": True,
                "product_revision_minted": False,
            },
        )
    )
    qualify_control_motion_v1(candidate, rig=rig, mechanics=mechanics)
    return candidate


__all__ = ["layer_authored_root_descent_on_source_clip_v1"]
