from __future__ import annotations

"""Canonical Motion -> existing live Mechanics/XPBD -> eight-view native pose ABI.

This is a product-consumer bridge, NOT a new motion generator or rig authority.
It intentionally reuses the exact Compiler-issued M*/Rig/Skin/Mechanics,
ControllablePuppetSessionV1 and the existing RSPOSE02 native transport.

All secondary domains and simulation policies must be explicit and admitted by
the runtime. Neither semantic category nor an uploaded picture turns physics on.
The output is an ephemeral candidate stream, never a promoted .rss or proof of
learned wing motion, source contact, rendered appearance or physical accuracy.
"""

import math
from typing import Any, Mapping, Sequence

from compiler.realsas_compiler_core.canonical_motion_ir_v2 import (
    CanonicalMotionIRV2, canonical_motion_lineage_hash_v2,
)
from compiler.realsas_compiler_core.controllable_puppet_runtime_v1 import (
    ControllablePuppetBundleV1, ControllablePuppetSessionV1,
)
from compiler.realsas_compiler_core.control_motion_runtime_v2 import (
    sample_control_transforms_v2, prepare_control_motion_v2,
)
from compiler.realsas_compiler_core.mechanics_xpbd_domain_v1 import (
    XPBDSecondaryDomainV1,
)
from compiler.realsas_compiler_core.mechanics_xpbd_secondary_v1 import (
    XPBDSecondaryPolicyV1,
)
from compiler.realsas_compiler_core.mechanics_xpbd_surface_v1 import (
    XPBDSurfaceDomainV1, XPBDSurfacePolicyV1,
)
from compiler.realsas_compiler_core.types import QualificationError
from .rss_vnext_live_mechanics_native_pose_v1 import (
    encode_rss_vnext_live_mechanics_native_pose_v1, live_native_pose_layout_v1,
)

SCHEMA = "RealSaS.RSSvNext.CanonicalMotionLiveXPBDPreview.v1"
MAX_SIMULATION_FRAME_DT = 1.0 / 15.0


def compile_canonical_motion_live_native_pose_v1(
    *,
    bundle: ControllablePuppetBundleV1,
    motion: CanonicalMotionIRV2,
    frame_times_seconds: Sequence[float],
    cameras: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    secondary_domain: XPBDSecondaryDomainV1 | None = None,
    secondary_policy: XPBDSecondaryPolicyV1 | None = None,
    surface_domain: XPBDSurfaceDomainV1 | None = None,
    surface_policy: XPBDSurfacePolicyV1 | None = None,
    paged_texture_transport: bool = False,
    execution_diagnostics: dict | None = None,
) -> tuple[bytes, dict[str, Any]]:
    """Play one *qualified* control clip, optionally with declared XPBD.

    The first sample must be t=0. With XPBD, every subsequent time delta is
    simulated exactly once in the owning session. Skipped/duplicate/reversed
    frames are rejected rather than skipping integration or resetting cloth.
    Retargeting, motion generation, component ownership and policy inference
    remain separate explicit upstream tasks.
    """
    if execution_diagnostics is not None and type(execution_diagnostics) is not dict:
        raise QualificationError("MOTION_LIVE_EXECUTION_DIAGNOSTICS_INVALID")
    from time import perf_counter_ns
    profiling=execution_diagnostics is not None
    started=perf_counter_ns() if profiling else 0
    if not isinstance(bundle, ControllablePuppetBundleV1) or not isinstance(
        motion, CanonicalMotionIRV2
    ) or bundle.mechanics is None:
        raise QualificationError("MOTION_LIVE_CANONICAL_INPUTS_REQUIRED")
    if (
        motion.rig_lineage_hash != bundle.rig.rig_lineage_hash
        or motion.control_program_hash != bundle.rig.control_program_hash
        or motion.mechanics_lineage_hash != bundle.mechanics.mechanics_lineage_hash
        or motion.motion_lineage_hash != canonical_motion_lineage_hash_v2(motion)
        or bundle.mechanics.mesh_lineage_hash != bundle.mesh.mesh_lineage_hash
        or bundle.mechanics.skin_lineage_hash != bundle.skin.skin_lineage_hash
        or bundle.mechanics.rig_lineage_hash != bundle.rig.rig_lineage_hash
    ):
        raise QualificationError("MOTION_LIVE_CANONICAL_PARENT_OR_CLIP_DRIFT")
    if (
        (secondary_domain is None) != (secondary_policy is None)
        or (surface_domain is None) != (surface_policy is None)
    ):
        raise QualificationError("MOTION_LIVE_XPBD_DOMAIN_POLICY_PAIR_REQUIRED")
    if not isinstance(frame_times_seconds, (list, tuple)):
        raise QualificationError("MOTION_LIVE_TIME_SEQUENCE_REQUIRED")
    times = tuple(float(t) for t in frame_times_seconds)
    if (
        not 1 <= len(times) <= 512
        or times[0] != 0.0
        or not all(math.isfinite(t) and t >= 0.0 for t in times)
        or any(t2 <= t1 for t1, t2 in zip(times, times[1:]))
        or times[-1] > 86400.0
    ):
        raise QualificationError("MOTION_LIVE_TIMELINE_INVALID")
    has_physics = secondary_domain is not None or surface_domain is not None
    if has_physics and any(
        t2 - t1 > MAX_SIMULATION_FRAME_DT + 1.0e-10
        for t1, t2 in zip(times, times[1:])
    ):
        raise QualificationError("MOTION_LIVE_XPBD_TIMESTEP_SKIP_FORBIDDEN")

    # Fail before allocating session state or solving potentially hundreds
    # of frames if the requested native layout cannot be emitted.
    live_native_pose_layout_v1(vertex_count=len(bundle.mesh.vertices),
        face_count=len(bundle.mesh.faces),frame_count=len(times),cameras=cameras,
        paged_texture_transport=paged_texture_transport)
    prepared=prepare_control_motion_v2(motion,rig=bundle.rig,mechanics=bundle.mechanics)
    motion_prepared=perf_counter_ns() if profiling else 0
    session = ControllablePuppetSessionV1(bundle)
    if secondary_domain is not None:
        session.enable_declared_xpbd_secondary(secondary_domain, secondary_policy)
    if surface_domain is not None:
        session.enable_declared_xpbd_surface(surface_domain, surface_policy)

    session_prepared=perf_counter_ns() if profiling else 0
    frames = [];profile_rows=[]
    for index, t in enumerate(times):
        # A clip owns its sampled control state, never hidden editor overrides.
        # Clearing also ensures a rest-hold or partial clip does not retain
        # transforms from an earlier clip or previous playback session.
        sample_start=perf_counter_ns() if profiling else 0
        controls = sample_control_transforms_v2(
            motion, rig=bundle.rig, mechanics=bundle.mechanics, time_seconds=t,
            prepared=prepared,
        )
        sample_done=perf_counter_ns() if profiling else 0
        session.control_states.clear()
        for control in controls:
            session.set_control(control)
        dt = t - times[index - 1] if index else None
        apply_done=perf_counter_ns() if profiling else 0
        metrics={} if profiling else None
        frame = session.frame(dt_seconds=dt if has_physics else None,execution_diagnostics=metrics)
        if profiling:
            profile_rows.append({"frame_index":index,"time_seconds":t,
                "motion_sample_ns":sample_done-sample_start,"control_apply_ns":apply_done-sample_done,
                "sampled_control_count":len(controls),**metrics})
        if frame.product_revision_id != bundle.product_revision_id:
            raise QualificationError("MOTION_LIVE_PRODUCT_REVISION_DRIFT")
        frames.append(frame)

    encode_start=perf_counter_ns() if profiling else 0
    native, evidence = encode_rss_vnext_live_mechanics_native_pose_v1(
        mesh=bundle.mesh, rig=bundle.rig, skin=bundle.skin,
        frames=tuple(frames), frame_times_seconds=times, cameras=cameras,
        paged_texture_transport=paged_texture_transport,
    )
    receipt = {
        **evidence,
        "motion_playback_schema": SCHEMA,
        "canonical_motion_lineage_hash": motion.motion_lineage_hash,
        "canonical_control_program_hash": motion.control_program_hash,
        "runtime_motion_has_source_authority": False,
        "runtime_physics_mode": (
            "EXPLICIT_DECLARED_XPBD" if has_physics else "PRIMARY_KINEMATICS_ONLY"
        ),
        "xpbd_joint_domain_requested": secondary_domain is not None,
        "xpbd_surface_domain_requested": surface_domain is not None,
        "source_motion_or_secondary_physics_qualified": False,
        "product_release_admission": False,
    }
    if profiling:
        done=perf_counter_ns()
        execution_diagnostics.clear()
        execution_diagnostics.update({
            "schema":"RealSaS.RSSvNext.LiveMotionMechanicsExecutionDiagnostic.v1",
            "motion_preparation_and_admission_ns":motion_prepared-started,
            "session_and_physics_preparation_ns":session_prepared-motion_prepared,
            "native_pose_encode_ns":done-encode_start,"total_wall_ns":done-started,
            "native_pose_bytes_sha256":receipt["native_pose_bytes_sha256"],
            "canonical_motion_lineage_hash":motion.motion_lineage_hash,
            "mesh_lineage_hash":bundle.mesh.mesh_lineage_hash,
            "product_revision_id":bundle.product_revision_id,
            "vertex_count":len(bundle.mesh.vertices),"face_count":len(bundle.mesh.faces),
            "joint_count":len(bundle.rig.joints),"control_count":len(bundle.rig.controls),
            "frames":profile_rows,
            "canonical_receipt_modified":False,"native_raster_execution_measured":False,
            "source_visual_parity_proven":False,"product_release_admission":False,
        })
    return native, receipt


__all__ = [
    "SCHEMA", "MAX_SIMULATION_FRAME_DT",
    "compile_canonical_motion_live_native_pose_v1",
]
