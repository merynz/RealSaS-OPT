from __future__ import annotations

"""Real clip is the motion authority; root travel is only an artist layer."""

from dataclasses import replace
import pytest

from compiler.realsas_compiler_core.canonical_motion_ir_v2 import (
    mint_canonical_motion_v2,
)
from compiler.realsas_compiler_core.control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,
    ControlMotionTrackProposalIRV1,
    ControlMotionKeyProposalIRV1,
    seal_control_motion_proposal_v1,
    qualify_control_motion_v1,
)
from compiler.realsas_compiler_core.control_motion_runtime_v2 import (
    sample_control_transforms_v2,
)
from compiler.realsas_compiler_core.source_clip_vertical_descent_layer_v1 import (
    layer_authored_root_descent_on_source_clip_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_humanoid_explicit_wing_descent_motion_v1 import _fixture


def _fixture_clip():
    rig, mechanics, _ = _fixture()
    def track(jid, keys):
        return ControlMotionTrackProposalIRV1(
            proposal_track_id="SOURCE:" + jid, canonical_control_id=jid,
            keys=tuple(keys),
        )
    source = seal_control_motion_proposal_v1(
        ControlMotionClipProposalIRV1(
            proposal_clip_id="TEST_IMPORTED_WING_SOURCE",
            display_name="Source Flying Idle",
            intent="IMPORTED_SOURCE_CLIP",
            duration_seconds=1.,
            loop=True,
            tracks=(
                track("C_ROOT", (
                    ControlMotionKeyProposalIRV1(0., translation=(0., .1, 0.)),
                    ControlMotionKeyProposalIRV1(1., translation=(0., .3, 0.)),
                )),
                track("LEFT", (
                    ControlMotionKeyProposalIRV1(0.),
                    ControlMotionKeyProposalIRV1(
                        1., rotation_quat_wxyz=(.9800665778, .1986693308, 0., 0.)
                    ),
                )),
                track("RIGHT", (
                    ControlMotionKeyProposalIRV1(0.),
                    ControlMotionKeyProposalIRV1(
                        1., rotation_quat_wxyz=(.9800665778, -.1986693308, 0., 0.)
                    ),
                )),
            ),
            rig_lineage_hash=rig.rig_lineage_hash,
            control_program_hash=rig.control_program_hash,
            mechanics_lineage_hash=mechanics.mechanics_lineage_hash,
        )
    )
    clip = mint_canonical_motion_v2(qualify_control_motion_v1(
        source, rig=rig, mechanics=mechanics,
    ))
    return rig, mechanics, clip


def test_real_clip_wing_tracks_are_unchanged_during_root_descent():
    rig, mechanics, clip = _fixture_clip()
    proposed = layer_authored_root_descent_on_source_clip_v1(
        source_clip=clip, rig=rig, mechanics=mechanics,
        root_control_id="C_ROOT", descent_meters=1.5, sample_rate_hz=60,
    )
    assert proposed.metadata["learned_or_procedural_wing_flap_generated"] is False
    assert proposed.metadata["real_source_clip_rights_qualified"] is False
    assert proposed.metadata["only_modified_control_id"] == "C_ROOT"
    assert len(proposed.tracks) == 3
    composite = mint_canonical_motion_v2(qualify_control_motion_v1(
        proposed, rig=rig, mechanics=mechanics,
    ))
    for t in (0., .25, .5, 1.):
        source = {c.canonical_control_id: c for c in sample_control_transforms_v2(
            clip, rig=rig, mechanics=mechanics, time_seconds=t,
        )}
        layered = {c.canonical_control_id: c for c in sample_control_transforms_v2(
            composite, rig=rig, mechanics=mechanics, time_seconds=t,
        )}
        for wing in ("LEFT", "RIGHT"):
            assert layered[wing].translation == pytest.approx(
                source[wing].translation, abs=1e-7
            )
            assert layered[wing].rotation_quat_wxyz == pytest.approx(
                source[wing].rotation_quat_wxyz, abs=1e-7
            )
        assert layered["C_ROOT"].translation[1] == pytest.approx(
            source["C_ROOT"].translation[1] - 1.5*t, abs=1e-7
        )


def test_artist_descent_refuses_fake_root_and_foreign_motion():
    rig, mechanics, clip = _fixture_clip()
    kwargs = dict(source_clip=clip, rig=rig, mechanics=mechanics,
                  root_control_id="C_ROOT", descent_meters=1.5)
    with pytest.raises(QualificationError, match="EXACT_ROOT_REQUIRED"):
        layer_authored_root_descent_on_source_clip_v1(
            **{**kwargs, "root_control_id": "LEFT"}
        )
    with pytest.raises(QualificationError, match="NUMERIC_DOMAIN"):
        layer_authored_root_descent_on_source_clip_v1(
            **{**kwargs, "descent_meters": -1.}
        )
    with pytest.raises(QualificationError, match="CANONICAL_PARENT_DRIFT"):
        layer_authored_root_descent_on_source_clip_v1(
            **{**kwargs, "source_clip": replace(
                clip, rig_lineage_hash="0"*64,
            )}
        )
