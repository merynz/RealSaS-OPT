from __future__ import annotations

"""One Compiler Motion -> actual editor Mechanics/XPBD -> eight-view native ABI.

The one-triangle fixture is a mechanical integration regression, NOT a wing,
garment, source-appearance or learned motion acceptance test.
"""

from dataclasses import replace

import pytest

from compiler.realsas_compiler_core.canonical_motion_ir_v2 import (
    mint_canonical_motion_v2,
)
from compiler.realsas_compiler_core.control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,
    ControlMotionTrackProposalIRV1,
    ControlMotionKeyProposalIRV1,
    qualify_control_motion_v1,
    seal_control_motion_proposal_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from compiler.rss_vnext.workers.rss_vnext_motion_xpbd_native_playback_v1 import (
    compile_canonical_motion_live_native_pose_v1,
)
from tests.compiler.test_mechanics_xpbd_surface_editor_v1 import _editor


def _motion(bundle):
    proposal = seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1(
        proposal_clip_id="TEST_DESCENT",
        display_name="Test controlled descent",
        intent="CONTROLLED_DESCENT",
        duration_seconds=1.0,
        loop=False,
        tracks=(ControlMotionTrackProposalIRV1(
            proposal_track_id="ROOT_DESCENT",
            canonical_control_id="C_ROOT",
            keys=(
                ControlMotionKeyProposalIRV1(
                    time_seconds=0.0,
                    translation=(0.0, 0.0, 0.0),
                ),
                ControlMotionKeyProposalIRV1(
                    time_seconds=1.0 / 60.0,
                    translation=(0.0, -0.1, 0.0),
                ),
                ControlMotionKeyProposalIRV1(
                    time_seconds=2.0 / 60.0,
                    translation=(0.0, -0.2, 0.0),
                ),
            ),
        ),),
        rig_lineage_hash=bundle.rig.rig_lineage_hash,
        control_program_hash=bundle.rig.control_program_hash,
        mechanics_lineage_hash=bundle.mechanics.mechanics_lineage_hash,
    ))
    qualified = qualify_control_motion_v1(
        proposal, rig=bundle.rig, mechanics=bundle.mechanics,
    )
    return mint_canonical_motion_v2(qualified)


def test_canonical_motion_controls_drive_same_surface_xpbd_and_eight_view_native():
    bundle, domain, policy = _editor()
    motion = _motion(bundle)
    timeline = (0.0, 1.0 / 60.0, 2.0 / 60.0)
    cameras = tuple(bundle.cameras_by_view[f"V{i}"] for i in range(8))
    kwargs = dict(
        bundle=bundle, motion=motion, frame_times_seconds=timeline,
        cameras=cameras, surface_domain=domain, surface_policy=policy,
    )
    native_a, receipt_a = compile_canonical_motion_live_native_pose_v1(**kwargs)
    native_b, receipt_b = compile_canonical_motion_live_native_pose_v1(**kwargs)
    assert native_a == native_b
    assert receipt_a == receipt_b
    assert native_a.startswith(b"RSPOSE02")
    assert receipt_a["view_count"] == 8
    assert receipt_a["frame_count"] == 3
    assert receipt_a["canonical_motion_lineage_hash"] == motion.motion_lineage_hash
    assert receipt_a["xpbd_surface_domain_requested"] is True
    assert receipt_a["runtime_physics_mode"] == "EXPLICIT_DECLARED_XPBD"
    assert receipt_a["product_release_admission"] is False
    assert receipt_a["source_motion_or_secondary_physics_qualified"] is False
    frames = receipt_a["frames"]
    assert len({
        x["final_world_vertex_positions_sha256"] for x in frames
    }) > 1
    assert all(x["xpbd_surface_state_hash"] is not None for x in frames)
    assert len(set(x["xpbd_surface_state_hash"] for x in frames)) == 3


def test_canonical_motion_primary_kinematics_only_without_xpbd():
    bundle, _, _ = _editor()
    motion = _motion(bundle)
    native, receipt = compile_canonical_motion_live_native_pose_v1(
        bundle=bundle, motion=motion, frame_times_seconds=(0.0, 1.0/60.0),
        cameras=bundle.cameras_by_view["V0"],
    )
    assert native.startswith(b"RSPOSE01")
    assert receipt["view_count"] == 1
    assert receipt["runtime_physics_mode"] == "PRIMARY_KINEMATICS_ONLY"
    assert receipt["frames"][0]["xpbd_surface_state_hash"] is None
    assert receipt["frames"][0]["final_world_vertex_positions_sha256"] != (
        receipt["frames"][1]["final_world_vertex_positions_sha256"]
    )


def test_live_motion_rejects_foreign_identity_and_implicit_xpbd():
    bundle, domain, policy = _editor()
    motion = _motion(bundle)
    args = dict(
        bundle=bundle, motion=motion,
        frame_times_seconds=(0.0, 1.0/60.0),
        cameras=bundle.cameras_by_view["V0"],
    )
    with pytest.raises(QualificationError, match="PARENT_OR_CLIP_DRIFT"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "motion": replace(motion, rig_lineage_hash="0"*64)}
        )
    with pytest.raises(QualificationError, match="DOMAIN_POLICY_PAIR_REQUIRED"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "surface_domain": domain}
        )
    with pytest.raises(QualificationError, match="TIMESTEP_SKIP_FORBIDDEN"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "frame_times_seconds": (0.0, 0.25),
               "surface_domain": domain, "surface_policy": policy}
        )
    with pytest.raises(QualificationError, match="TIMELINE_INVALID"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "frame_times_seconds": (0.0, 0.0)}
        )
    with pytest.raises(QualificationError, match="TIMELINE_INVALID"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "frame_times_seconds": (0.016, 0.032)}
        )
