from __future__ import annotations

"""Artist-declared auxiliary wing controls, not learned wing identification."""

from dataclasses import replace
import math

import pytest

from compiler.realsas_compiler_core.canonical_motion_ir_v2 import (
    mint_canonical_motion_v2,
)
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import CanonicalRigControlIRV2
from compiler.realsas_compiler_core.control_motion_ir_v1 import qualify_control_motion_v1
from compiler.realsas_compiler_core.control_motion_runtime_v2 import (
    sample_control_transforms_v2,
)
from compiler.realsas_compiler_core.humanoid_explicit_wing_descent_motion_v1 import (
    ExplicitHumanoidWingDescentV1, author_explicit_humanoid_wing_descent_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_mechanics_xpbd_product_bridge_v1 import _editor_bundle


def _fixture():
    bundle, _, _ = _editor_bundle()
    # These two controls are synthetic proxies for pre-existing authored wing
    # FK controls, never claimed as model-identified wing anatomy.
    rig = replace(
        bundle.rig,
        controls=bundle.rig.controls + (
            CanonicalRigControlIRV2(
                "LEFT", "FK", ("J1",), "C_ROOT", (0., 1., 0.), "SOURCE_L"
            ),
            CanonicalRigControlIRV2(
                "RIGHT", "FK", ("J2",), "C_ROOT", (0., 2., 0.), "SOURCE_R"
            ),
        ),
    )
    intent = ExplicitHumanoidWingDescentV1(
        root_control_id="C_ROOT",
        left_wing_control_id="LEFT",
        right_wing_control_id="RIGHT",
        left_local_axis=(1.0, 0.0, 0.0),
        right_local_axis=(1.0, 0.0, 0.0),
        descent_meters=1.5,
        duration_seconds=1.0,
        wing_cycles=2,
        flap_amplitude_radians=0.45,
        sample_rate_hz=60,
    )
    return rig, bundle.mechanics, intent


def test_explicit_descent_flaps_are_separate_canonical_controls():
    rig, mechanics, intent = _fixture()
    proposal = author_explicit_humanoid_wing_descent_v1(
        rig=rig, mechanics=mechanics, intent=intent
    )
    qualified = qualify_control_motion_v1(
        proposal, rig=rig, mechanics=mechanics
    )
    canonical = mint_canonical_motion_v2(qualified)
    assert len(canonical.control_tracks) == 3
    assert proposal.metadata["learned_motion"] is False
    assert proposal.metadata["source_motion_or_physics_authority"] is False
    tracks = {t.canonical_control_id: t for t in canonical.control_tracks}
    assert set(tracks) == {"C_ROOT", "LEFT", "RIGHT"}
    assert all(len(t.keys) == 61 for t in tracks.values())
    assert tracks["C_ROOT"].keys[-1].translation == (0., -1.5, 0.)
    assert tracks["LEFT"].keys[0].rotation_quat_wxyz == (1., 0., 0., 0.)
    # Quarter-wave: left/right deflect in opposite local directions.
    first_left = tracks["LEFT"].keys[7].rotation_quat_wxyz
    first_right = tracks["RIGHT"].keys[7].rotation_quat_wxyz
    assert first_left[1] > 0.
    assert first_right[1] < 0.
    assert math.isclose(first_left[1], -first_right[1], abs_tol=1e-6)
    sampled = sample_control_transforms_v2(
        canonical, rig=rig, mechanics=mechanics,
        time_seconds=0.25,
    )
    by_control = {c.canonical_control_id: c for c in sampled}
    assert math.isclose(by_control["C_ROOT"].translation[1], -0.375)
    assert math.isclose(
        math.sqrt(sum(v*v for v in by_control["LEFT"].rotation_quat_wxyz)),
        1.0, abs_tol=1e-8,
    )


def test_artist_wing_intent_rejects_implicit_or_invalid_ownership():
    rig, mechanics, intent = _fixture()
    def make(**changes):
        return author_explicit_humanoid_wing_descent_v1(
            rig=rig, mechanics=mechanics, intent=replace(intent, **changes)
        )
    with pytest.raises(QualificationError, match="CANONICAL_CONTROL_OR_PARENT_DRIFT"):
        make(right_wing_control_id="LEFT")
    with pytest.raises(QualificationError, match="REQUIRES_TWO_DISTINCT_FK"):
        make(left_wing_control_id="C_IK")
    with pytest.raises(QualificationError, match="AXIS_ZERO"):
        make(left_local_axis=(0.,0.,0.))
    with pytest.raises(QualificationError, match="FRAME_BUDGET"):
        make(duration_seconds=8., sample_rate_hz=120)
    with pytest.raises(QualificationError, match="INTENT_NUMERIC_DOMAIN"):
        make(flap_amplitude_radians=math.nan)
    with pytest.raises(QualificationError, match="CANONICAL_CONTROL_OR_PARENT_DRIFT"):
        make(left_wing_control_id="no-learned-wing-joint")
