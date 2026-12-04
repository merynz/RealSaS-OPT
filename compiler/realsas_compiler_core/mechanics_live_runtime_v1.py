from __future__ import annotations

"""Mechanics-first runtime intervention and independent behavioral diagnostics.

This interpreter does NOT learn rig/weights, synthesize control handles or own
Graphics. CanonicalRig and CanonicalSkin are immutable inputs, while Motion
supplies optional editable control tracks. Interactive overrides are ephemeral
and never mutate either control program or animation clips.

All solver paths call the SAME deterministic Mechanics executor. A successful
call does NOT certify genericity, physical simulation, or real-time frame rate.
"""

from dataclasses import dataclass, field
from typing import Mapping, Sequence
import math

import numpy as np

from .canonical_mesh_ir_v1 import CanonicalMeshIR
from .canonical_rig_ir_v2 import CanonicalRigIRV2
from .canonical_skin_ir_v2 import CanonicalSkinIRV2
from .canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1
from .canonical_motion_ir_v2 import CanonicalMotionIRV2
from .mechanics_prepared_skin_v1 import (
    PreparedMechanicsSkinDeformerV1,
    deform_prepared_mechanics_skin_v1,
)
from .mechanics_secondary_motion_v1 import (
    SecondaryMotionPolicyV1,
    SecondaryMotionStateV1,
    step_secondary_motion_v1,
)
from .mechanics_xpbd_domain_v1 import (
    XPBDSecondaryDomainV1, requalify_declared_xpbd_secondary_domain_v1,
)
from .mechanics_xpbd_secondary_v1 import (
    XPBDSecondaryPolicyV1,
    XPBDSecondaryStateV1,
    step_declared_xpbd_secondary_v1,
)
from .mechanics_physics_ownership_v1 import (
    qualify_mechanics_physics_domain_ownership_v1,
)
from .mechanics_xpbd_surface_v1 import (
    XPBDSurfaceDomainV1, XPBDSurfacePolicyV1, XPBDSurfaceStateV1,
    requalify_declared_xpbd_surface_domain_v1,
    step_declared_xpbd_surface_v1, PreparedXPBDSurfaceV1, prepare_xpbd_surface_v1,
    resolve_declared_xpbd_surface_joint_positions_v1,
)
from .mechanics_attachment_frames_v1 import (
    AttachmentWorldFrameCourtV1,
    evaluate_attachment_world_frames_v1,
)
from .mechanics_relative_attachment_bridge_v1 import (
    DeclaredRelativeAttachmentBridgeV1, RelativeAttachmentBridgeCourtV1,
    evaluate_declared_relative_attachment_bridges_v1,
)
from .control_motion_runtime_v2 import sample_control_transforms_v2
from .mechanics_control_solver_v1 import (
    ControlTransformIRV1, DeformedMeshIRV1, MechanicsPoseIRV1,
    deform_mesh_lbs_v1, solve_control_pose_v1,
    PreparedArticulationGraphV1, prepare_articulation_graph_v1,
)
from .rig_constraint_schema_v1 import RIG_CONSTRAINT_OPERATOR_IDS_V1
from .types import QualificationError


@dataclass(frozen=True)
class MechanicsInterventionFrameV1:
    pose: MechanicsPoseIRV1
    deformation: DeformedMeshIRV1
    active_control_ids: tuple[str, ...]
    overridden_control_ids: tuple[str, ...]
    max_constraint_residual: float
    max_segment_length_relative_error: float
    max_rest_vertex_displacement: float
    status: str
    failures: tuple[str, ...] = ()
    joint_parameter_solution_rad: tuple[tuple[str, str, float], ...] = ()
    rank_policy_candidate_keys: tuple[tuple[str, str], ...] = ()
    secondary_motion_state: SecondaryMotionStateV1 | None = None
    xpbd_secondary_state: XPBDSecondaryStateV1 | None = None
    xpbd_surface_state: XPBDSurfaceStateV1 | None = None
    attachment_frames: AttachmentWorldFrameCourtV1 | None = None
    relative_attachment_court: RelativeAttachmentBridgeCourtV1 | None = None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class MechanicsInterventionStepV1:
    time_seconds: float
    overrides: tuple[ControlTransformIRV1, ...] = ()
    attachment_world_positions: Mapping[str, Sequence[float]] | None = None
    attachment_world_orientations: Mapping[str, Sequence[Sequence[float]]] | None = None


@dataclass(frozen=True)
class MechanicsInterventionSequenceV1:
    frames: tuple[MechanicsInterventionFrameV1, ...]
    max_vertex_speed: float
    max_vertex_acceleration: float
    status: str
    metadata: dict = field(default_factory=dict)


def _strict_lineage(
    mesh: CanonicalMeshIR,
    rig: CanonicalRigIRV2,
    skin: CanonicalSkinIRV2,
    mechanics: CanonicalMechanicsIRV1,
) -> None:
    if (mesh.mesh_lineage_hash != rig.mesh_lineage_hash
            or mesh.mesh_lineage_hash != skin.mesh_lineage_hash
            or mesh.mesh_lineage_hash != mechanics.mesh_lineage_hash):
        raise QualificationError("LIVE_MECHANICS_MESH_LINEAGE_DRIFT")
    if (rig.rig_lineage_hash != mechanics.rig_lineage_hash
            or rig.deform_structure_hash != mechanics.deform_structure_hash
            or rig.deform_structure_hash != skin.deform_structure_hash
            or rig.control_program_hash != mechanics.control_program_hash
            or skin.skin_lineage_hash != mechanics.skin_lineage_hash):
        raise QualificationError("LIVE_MECHANICS_AUTHORITY_LINEAGE_DRIFT")
    declared_schedule = tuple(row.canonical_constraint_id for row in rig.constraints)
    if mechanics.constraint_schedule != declared_schedule:
        raise QualificationError("LIVE_MECHANICS_CONSTRAINT_SCHEDULE_DRIFT")
    unsupported = {
        row.operator_id for row in rig.constraints
    } - set(mechanics.executable_operator_ids).intersection(RIG_CONSTRAINT_OPERATOR_IDS_V1)
    if unsupported:
        raise QualificationError(
            "LIVE_MECHANICS_UNEXECUTABLE_OPERATOR:" + ",".join(sorted(unsupported))
        )


def _finite_tolerance(value: float, code: str) -> float:
    try:
        value = float(value)
    except (ValueError, TypeError) as exc:
        raise QualificationError(code) from exc
    if not math.isfinite(value) or value < 0.0:
        raise QualificationError(code)
    return value


def _behavioral_metrics(
    mesh: CanonicalMeshIR,
    rig: CanonicalRigIRV2,
    pose: MechanicsPoseIRV1,
    deformation: DeformedMeshIRV1,
    *,
    prepared_skin: PreparedMechanicsSkinDeformerV1 | None = None,
) -> tuple[float, float]:
    joint_rest = {r.canonical_joint_id: np.asarray(r.P, dtype=np.float64) for r in rig.joints}
    joint_solved = {r.canonical_joint_id: np.asarray(r.solved_P, dtype=np.float64) for r in pose.joints}
    if set(joint_rest) != set(joint_solved):
        raise QualificationError("LIVE_MECHANICS_JOINT_COVERAGE_DRIFT")

    strain = 0.0
    for joint in rig.joints:
        parent = joint.parent_canonical_joint_id
        if parent is None:
            continue
        if parent not in joint_rest:
            raise QualificationError("LIVE_MECHANICS_JOINT_PARENT_UNKNOWN")
        rest_length = float(np.linalg.norm(joint_rest[joint.canonical_joint_id] - joint_rest[parent]))
        solved_length = float(np.linalg.norm(joint_solved[joint.canonical_joint_id] - joint_solved[parent]))
        if rest_length <= 1.0e-12:
            if solved_length > 1.0e-10:
                raise QualificationError("LIVE_MECHANICS_DEGENERATE_SEGMENT")
            continue
        strain = max(strain, abs(solved_length / rest_length - 1.0))

    # Complete, finite vertex-displacement court. Vectorize the numerical
    # operation; do not relax coverage or topology authority for speed.
    ids = tuple(deformation.canonical_mesh_vertex_ids)
    if len(ids) != len(deformation.positions) or len(ids) != len(mesh.vertices):
        raise QualificationError("LIVE_MECHANICS_VERTEX_COVERAGE_DRIFT")
    positions = np.asarray(deformation.positions, dtype=np.float64)
    if positions.shape != (len(ids), 3) or not np.isfinite(positions).all():
        raise QualificationError("LIVE_MECHANICS_VERTEX_NONFINITE")
    if prepared_skin is not None:
        if (ids != prepared_skin.canonical_mesh_vertex_ids
                or len(mesh.vertices) != prepared_skin.vertex_count):
            raise QualificationError("LIVE_MECHANICS_PREPARED_VERTEX_ORDER_DRIFT")
        rest = prepared_skin.rest_vertex_positions
    else:
        mesh_ids = tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)
        if len(set(mesh_ids)) != len(mesh_ids) or len(set(ids)) != len(ids):
            raise QualificationError("LIVE_MECHANICS_VERTEX_COVERAGE_DRIFT")
        rest = np.asarray([r.P for r in mesh.vertices], dtype=np.float64)
        if mesh_ids != ids:
            id_to_index = {vid: i for i, vid in enumerate(mesh_ids)}
            try:
                rest = rest[[id_to_index[vid] for vid in ids]]
            except KeyError as exc:
                raise QualificationError("LIVE_MECHANICS_VERTEX_COVERAGE_DRIFT") from exc
    if rest.shape != positions.shape or not np.isfinite(rest).all():
        raise QualificationError("LIVE_MECHANICS_VERTEX_COVERAGE_DRIFT")
    displacement = float(np.max(np.linalg.norm(positions - rest, axis=1))) if len(ids) else 0.0
    return strain, displacement


def evaluate_mechanics_intervention_frame_v1(
    mesh: CanonicalMeshIR,
    rig: CanonicalRigIRV2,
    skin: CanonicalSkinIRV2,
    mechanics: CanonicalMechanicsIRV1,
    *,
    overrides: tuple[ControlTransformIRV1, ...] = (),
    motion: CanonicalMotionIRV2 | None = None,
    time_seconds: float | None = None,
    max_allowed_constraint_residual: float = 1.0e-4,
    max_allowed_segment_strain: float = 1.0e-3,
    solver_mode: str = "FABRIK_V1",
    pinned_contact_control_ids: tuple[str, ...] = (),
    pinned_world_targets: Mapping[str, Sequence[float]] | None = None,
    initial_parameters_rad: tuple[tuple[str, str, float], ...] | None = None,
    active_parameter_keys: tuple[tuple[str, str], ...] | None = None,
    active_parameter_policy: str = "EXPLICIT_OR_ALL",
    preferred_parameter_keys: tuple[tuple[str,str], ...] | None = None,
    singularity_recovery_mode: str = "DISABLED",
    required_attachment_world_orientations: Mapping[str, Sequence[Sequence[float]]] | None = None,
    required_attachment_world_positions: Mapping[str, Sequence[float]] | None = None,
    attachment_orientation_mode: str = "EVALUATE_ONLY",
    attachment_orientation_tolerance_rad: float = 1e-3,
    relative_attachment_bridges: tuple[DeclaredRelativeAttachmentBridgeV1, ...] = (),
    prepared_skin: PreparedMechanicsSkinDeformerV1 | None = None,
    prepared_articulation: PreparedArticulationGraphV1 | None = None,
    multi_goal_jacobian_mode: str = "NUMERIC_V1",
    secondary_motion_policy: SecondaryMotionPolicyV1 | None = None,
    secondary_motion_previous_state: SecondaryMotionStateV1 | None = None,
    secondary_motion_dt_seconds: float | None = None,
    xpbd_secondary_domain: XPBDSecondaryDomainV1 | None = None,
    xpbd_secondary_policy: XPBDSecondaryPolicyV1 | None = None,
    xpbd_secondary_previous_state: XPBDSecondaryStateV1 | None = None,
    xpbd_secondary_dt_seconds: float | None = None,
    xpbd_surface_domain: XPBDSurfaceDomainV1 | None = None,
    xpbd_surface_policy: XPBDSurfacePolicyV1 | None = None,
    prepared_xpbd_surface: PreparedXPBDSurfaceV1 | None = None,
    xpbd_surface_previous_state: XPBDSurfaceStateV1 | None = None,
    xpbd_surface_dt_seconds: float | None = None,
) -> MechanicsInterventionFrameV1:
    _strict_lineage(mesh, rig, skin, mechanics)
    # Pure domain preflight before primary IK or Physics stepping, including
    # oscillator + surface double-ownership absent from the prior live path.
    physics_ownership=qualify_mechanics_physics_domain_ownership_v1(
        rig,skin,
        secondary_motion_policy=secondary_motion_policy,
        xpbd_secondary_domain=xpbd_secondary_domain,
        xpbd_surface_domain=xpbd_surface_domain,
    )
    limit_residual = _finite_tolerance(
        max_allowed_constraint_residual, "LIVE_MECHANICS_RESIDUAL_POLICY_INVALID",
    )
    limit_strain = _finite_tolerance(
        max_allowed_segment_strain, "LIVE_MECHANICS_STRAIN_POLICY_INVALID",
    )
    if motion is None and time_seconds is not None:
        raise QualificationError("LIVE_MECHANICS_TIME_WITHOUT_MOTION")
    if motion is not None and time_seconds is None:
        raise QualificationError("LIVE_MECHANICS_MOTION_TIME_REQUIRED")

    if attachment_orientation_mode not in {
        "EVALUATE_ONLY","SOLVE_DECLARED_RESEARCH_V1"
    }:
        raise QualificationError("LIVE_MECHANICS_ATTACHMENT_ORIENTATION_MODE_UNSUPPORTED")
    solve_orientation = attachment_orientation_mode=="SOLVE_DECLARED_RESEARCH_V1"
    if relative_attachment_bridges and (
        solver_mode!="DECLARED_MULTI_GOAL_V1"
        or multi_goal_jacobian_mode!="ANALYTIC_RESEARCH_V1"
    ):
        raise QualificationError("LIVE_MECHANICS_RELATIVE_BRIDGE_REQUIRES_ANALYTIC_MULTI_GOAL")
    if solve_orientation and (
        solver_mode!="DECLARED_MULTI_GOAL_V1"
        or multi_goal_jacobian_mode!="ANALYTIC_RESEARCH_V1"
        or not (required_attachment_world_orientations
                or required_attachment_world_positions)
    ):
        raise QualificationError("LIVE_MECHANICS_ORIENTATION_SOLVE_REQUIRES_DECLARED_ANALYTIC_MULTI_GOAL")
    known_controls = {c.canonical_control_id for c in rig.controls}
    if len(known_controls) != len(rig.controls):
        raise QualificationError("LIVE_MECHANICS_DUPLICATE_RIG_CONTROLS")
    base = (
        sample_control_transforms_v2(
            motion, rig=rig, mechanics=mechanics, time_seconds=float(time_seconds),
        ) if motion is not None else ()
    )
    by_id = {r.canonical_control_id: r for r in base}
    if len(by_id) != len(base):
        raise QualificationError("LIVE_MECHANICS_DUPLICATE_MOTION_CONTROL")
    edited: set[str] = set()
    for edit in overrides:
        cid = edit.canonical_control_id
        if cid not in known_controls:
            raise QualificationError("LIVE_MECHANICS_EDIT_UNKNOWN_CONTROL")
        if cid in edited:
            raise QualificationError("LIVE_MECHANICS_EDIT_DUPLICATE_CONTROL")
        edited.add(cid)
        by_id[cid] = edit
    # Consistent authored-order events, irrespective of mouse event order.
    controls = tuple(by_id[row.canonical_control_id] for row in rig.controls
                     if row.canonical_control_id in by_id)
    multi_status: str | None = None
    solved_parameters: tuple[tuple[str, str, float], ...] = ()
    solved_rank_keys: tuple[tuple[str, str], ...] = ()
    prior_rank_reused = False
    prior_rank_span_error: float | None = None
    if solver_mode == "FABRIK_V1":
        if pinned_contact_control_ids or pinned_world_targets is not None:
            raise QualificationError("LIVE_MECHANICS_PINS_REQUIRE_MULTI_GOAL")
        if initial_parameters_rad is not None:
            raise QualificationError("LIVE_MECHANICS_WARM_START_REQUIRES_MULTI_GOAL")
        if multi_goal_jacobian_mode != "NUMERIC_V1":
            raise QualificationError("LIVE_MECHANICS_JACOBIAN_MODE_REQUIRES_MULTI_GOAL")
        if singularity_recovery_mode != "DISABLED":
            raise QualificationError("LIVE_MECHANICS_RECOVERY_MODE_REQUIRES_MULTI_GOAL")
        if (active_parameter_keys is not None
                or preferred_parameter_keys is not None
                or active_parameter_policy != "EXPLICIT_OR_ALL"):
            raise QualificationError("LIVE_MECHANICS_DOF_POLICY_REQUIRES_MULTI_GOAL")
        pose = solve_control_pose_v1(rig, controls, prepared_articulation=prepared_articulation)
    elif solver_mode == "DECLARED_MULTI_GOAL_V1":
        from .mechanics_multigoal_solver_v1 import solve_declared_multi_goal_v1
        solved = solve_declared_multi_goal_v1(
            rig, controls, pinned_contact_control_ids=pinned_contact_control_ids,
            pinned_world_targets=pinned_world_targets,
            goal_tolerance=limit_residual,
            initial_parameters_rad=initial_parameters_rad,
            active_parameter_keys=active_parameter_keys,
            active_parameter_policy=active_parameter_policy,
            preferred_parameter_keys=preferred_parameter_keys,
            singularity_recovery_mode=singularity_recovery_mode,
            attachment_orientation_targets=(
                required_attachment_world_orientations if solve_orientation else None
            ),
            attachment_position_targets=(
                required_attachment_world_positions if solve_orientation else None
            ),
            orientation_tolerance_rad=attachment_orientation_tolerance_rad,
            relative_attachment_bridges=relative_attachment_bridges,
            jacobian_mode=multi_goal_jacobian_mode,
        )
        pose = solved.pose
        multi_status = solved.status
        solved_parameters = solved.parameters_rad
        solved_rank_keys = solved.metadata.get(
            "rank_revealing_candidate_parameter_keys", ()
        )
        prior_rank_reused = bool(solved.metadata.get(
            "rank_revealing_prior_basis_reused", False
        ))
        prior_rank_span_error = solved.metadata.get(
            "rank_revealing_prior_span_relative_error"
        )
    else:
        raise QualificationError("LIVE_MECHANICS_SOLVER_MODE_UNSUPPORTED")
    attachment_result = evaluate_attachment_world_frames_v1(
        rig,pose,control_state=controls,
        required_world_orientations=required_attachment_world_orientations,
        required_world_positions=required_attachment_world_positions,
        angular_tolerance_rad=attachment_orientation_tolerance_rad,
        position_tolerance_world=limit_residual,
    )
    relative_result=(
        evaluate_declared_relative_attachment_bridges_v1(
            rig,pose,relative_attachment_bridges,
            position_tolerance_world=limit_residual,
            orientation_tolerance_rad=attachment_orientation_tolerance_rad,
        ) if relative_attachment_bridges else None
    )
    primary_constraint_residual = max(
        (abs(float(v)) for _,v in pose.constraint_residuals),default=0.0,
    )
    if secondary_motion_policy is not None and xpbd_secondary_policy is not None:
        raise QualificationError("LIVE_MECHANICS_SECONDARY_SOLVER_DOUBLE_OWNERSHIP")
    if (secondary_motion_policy is not None or xpbd_secondary_policy is not None
            or xpbd_surface_policy is not None) and (
        (multi_status is not None and multi_status != "PASS_MULTIGOAL_BEHAVIORAL_COURT")
        or primary_constraint_residual > limit_residual
        or attachment_result.status != "PASS_ATTACHMENT_FRAME_COURT"
        or (relative_result is not None and
            relative_result.status != "PASS_DECLARED_RELATIVE_BRIDGE_COURT")
    ):
        raise QualificationError("SECONDARY_REQUIRES_QUALIFIED_PRIMARY_MECHANICS")
    secondary_result = None
    if secondary_motion_policy is not None:
        secondary_result = step_secondary_motion_v1(
            rig, pose, secondary_motion_policy,
            previous_state=secondary_motion_previous_state,
            dt_seconds=secondary_motion_dt_seconds,
        )
        pose = secondary_result.pose
    elif secondary_motion_previous_state is not None or secondary_motion_dt_seconds is not None:
        raise QualificationError("LIVE_MECHANICS_SECONDARY_POLICY_REQUIRED")
    xpbd_result = None
    if xpbd_secondary_policy is not None:
        if xpbd_secondary_domain is None:
            raise QualificationError("LIVE_XPBD_SECONDARY_DOMAIN_REQUIRED")
        if (
            xpbd_secondary_domain.mesh_lineage_hash != mesh.mesh_lineage_hash
            or xpbd_secondary_domain.rig_lineage_hash != rig.rig_lineage_hash
            or xpbd_secondary_domain.skin_lineage_hash != skin.skin_lineage_hash
            or xpbd_secondary_domain.mechanics_lineage_hash != mechanics.mechanics_lineage_hash
            or xpbd_secondary_domain.deform_structure_hash != rig.deform_structure_hash
            or xpbd_secondary_domain.control_program_hash != rig.control_program_hash
        ):
            raise QualificationError("LIVE_XPBD_CANONICAL_DOMAIN_LINEAGE_DRIFT")
        requalify_declared_xpbd_secondary_domain_v1(
            mesh, rig, skin, mechanics, xpbd_secondary_domain,
        )
        xpbd_result = step_declared_xpbd_secondary_v1(
            rig, pose, xpbd_secondary_domain, xpbd_secondary_policy,
            previous_state=xpbd_secondary_previous_state,
            dt_seconds=xpbd_secondary_dt_seconds,
        )
        pose = xpbd_result.pose
    elif (
        xpbd_secondary_domain is not None
        or xpbd_secondary_previous_state is not None
        or xpbd_secondary_dt_seconds is not None
    ):
        raise QualificationError("LIVE_XPBD_SECONDARY_POLICY_REQUIRED")
    deformed = (
        deform_prepared_mechanics_skin_v1(
            prepared_skin, pose,
            expected_mesh_lineage_hash=mesh.mesh_lineage_hash,
            expected_skin_lineage_hash=skin.skin_lineage_hash,
            expected_deform_structure_hash=rig.deform_structure_hash,
        )
        if prepared_skin is not None
        else deform_mesh_lbs_v1(mesh, rig, skin, pose)
    )
    surface_result=None
    if xpbd_surface_policy is not None:
        if xpbd_surface_domain is None:
            raise QualificationError("LIVE_XPBD_SURFACE_DOMAIN_REQUIRED")
        requalify_declared_xpbd_surface_domain_v1(
            mesh,rig,skin,mechanics,xpbd_surface_domain,
        )
        surface_result=step_declared_xpbd_surface_v1(
            mesh,deformed,xpbd_surface_domain,xpbd_surface_policy,
            previous_state=xpbd_surface_previous_state,
            prepared=prepared_xpbd_surface,
            dt_seconds=xpbd_surface_dt_seconds,
            joint_world_positions=resolve_declared_xpbd_surface_joint_positions_v1(
                pose,xpbd_surface_policy,
            ),
        )
        deformed=surface_result.deformation
    elif (xpbd_surface_domain is not None
          or prepared_xpbd_surface is not None
          or xpbd_surface_previous_state is not None
          or xpbd_surface_dt_seconds is not None):
        raise QualificationError("LIVE_XPBD_SURFACE_POLICY_REQUIRED")
    # Primary checks gate entry to dynamics; a second court observes the
    # returned pose, so secondary motion cannot silently invalidate hard grips.
    final_attachment_result=attachment_result
    final_relative_result=relative_result
    if secondary_result is not None or xpbd_result is not None:
        final_attachment_result=evaluate_attachment_world_frames_v1(
            rig,pose,control_state=controls,
            required_world_orientations=required_attachment_world_orientations,
            required_world_positions=required_attachment_world_positions,
            angular_tolerance_rad=attachment_orientation_tolerance_rad,
            position_tolerance_world=limit_residual,
        )
        if relative_attachment_bridges:
            final_relative_result=evaluate_declared_relative_attachment_bridges_v1(
                rig,pose,relative_attachment_bridges,
                position_tolerance_world=limit_residual,
                orientation_tolerance_rad=attachment_orientation_tolerance_rad,
            )
    maximum_residual = max((abs(float(v)) for _, v in pose.constraint_residuals), default=0.0)
    if not math.isfinite(maximum_residual):
        raise QualificationError("LIVE_MECHANICS_RESIDUAL_NONFINITE")
    strain, displacement = _behavioral_metrics(mesh, rig, pose, deformed, prepared_skin=prepared_skin)
    failures: list[str] = []
    if maximum_residual > limit_residual:
        failures.append("CONSTRAINT_RESIDUAL_EXCEEDED")
    if strain > limit_strain:
        failures.append("SEGMENT_STRAIN_EXCEEDED")
    if multi_status is not None and multi_status != "PASS_MULTIGOAL_BEHAVIORAL_COURT":
        failures.append("MULTIGOAL_SOLVER_NOT_QUALIFIED")
    if secondary_result is not None and secondary_result.status != "PASS_SECONDARY_MOTION_BOUNDED":
        failures.append("SECONDARY_MOTION_BOUNDS_EXCEEDED")
    if (xpbd_result is not None and xpbd_result.status not in {
        "PASS_XPBD_SECONDARY_RUNTIME", "INITIALIZED_XPBD_UNSIMULATED",
        "SNAPSHOT_XPBD_NO_STEP",
    }):
        failures.append("XPBD_PENETRATION_OR_SEGMENT_RESIDUAL")
    if (surface_result is not None and surface_result.status not in {
        "PASS_XPBD_SURFACE_RUNTIME",
        "INITIALIZED_XPBD_SURFACE_UNSIMULATED",
        "SNAPSHOT_XPBD_SURFACE_NO_STEP",
    }):
        failures.append("XPBD_SURFACE_CONTACT_OR_MATERIAL_RESIDUAL")
    if attachment_result.status != "PASS_ATTACHMENT_FRAME_COURT":
        failures.append("ATTACHMENT_FRAME_NOT_QUALIFIED")
    if (relative_result is not None and
            relative_result.status != "PASS_DECLARED_RELATIVE_BRIDGE_COURT"):
        failures.append("RELATIVE_ATTACHMENT_BRIDGE_NOT_QUALIFIED")
    if final_attachment_result.status != "PASS_ATTACHMENT_FRAME_COURT":
        if "ATTACHMENT_FRAME_NOT_QUALIFIED" not in failures:
            failures.append("FINAL_ATTACHMENT_FRAME_NOT_QUALIFIED")
    if (final_relative_result is not None and
            final_relative_result.status != "PASS_DECLARED_RELATIVE_BRIDGE_COURT"):
        if "RELATIVE_ATTACHMENT_BRIDGE_NOT_QUALIFIED" not in failures:
            failures.append("FINAL_RELATIVE_ATTACHMENT_BRIDGE_NOT_QUALIFIED")
    return MechanicsInterventionFrameV1(
        pose=pose, deformation=deformed,
        active_control_ids=tuple(x.canonical_control_id for x in controls),
        overridden_control_ids=tuple(c.canonical_control_id for c in rig.controls
                                     if c.canonical_control_id in edited),
        max_constraint_residual=maximum_residual,
        max_segment_length_relative_error=strain,
        max_rest_vertex_displacement=displacement,
        status=("FAIL_MECHANICS_BEHAVIORAL_COURT" if failures
                else "PASS_MECHANICS_BEHAVIORAL_COURT"),
        failures=tuple(failures),
        joint_parameter_solution_rad=solved_parameters,
        rank_policy_candidate_keys=solved_rank_keys,
        secondary_motion_state=secondary_result.state if secondary_result is not None else None,
        xpbd_secondary_state=xpbd_result.state if xpbd_result is not None else None,
        xpbd_surface_state=surface_result.state if surface_result is not None else None,
        attachment_frames=final_attachment_result,
        relative_attachment_court=final_relative_result,
        metadata={
            "authority": "MECHANICS_RUNTIME_DIAGNOSTIC_ONLY",
            "physics_ownership_authority": physics_ownership.authority,
            "physics_secondary_joint_mode": physics_ownership.secondary_joint_mode,
            "physics_surface_mode": physics_ownership.surface_mode,
            "physics_domain_disjoint": physics_ownership.disjoint,
            "physics_source_material_truth_claimed": physics_ownership.source_material_truth_claimed,
            "control_synthesis_performed": False,
            "rig_or_skin_mutated": False,
            "model_inference_performed": False,
            "graphics_authority_claimed": False,
            "time_seconds": time_seconds,
            "solver_mode": solver_mode,
            "pinned_contact_control_ids": tuple(pinned_contact_control_ids),
            "explicit_contact_world_anchor_count": (
                len(pinned_world_targets) if pinned_world_targets is not None else 0
            ),
            "multi_goal_status": multi_status,
            "warm_start_used": initial_parameters_rad is not None,
            "multi_goal_jacobian_mode": multi_goal_jacobian_mode,
            "active_dof_is_runtime_policy_not_rig_truth": (
                active_parameter_keys is not None
                or active_parameter_policy != "EXPLICIT_OR_ALL"
            ),
            "active_parameter_policy": active_parameter_policy,
            "rank_policy_prior_basis_reused": prior_rank_reused,
            "rank_policy_prior_span_relative_error": prior_rank_span_error,
            "singularity_recovery_mode": singularity_recovery_mode,
            "attachment_frames_evaluated_before_secondary": True,
            "attachment_frames_rechecked_after_secondary": secondary_result is not None or xpbd_result is not None,
            "attachment_frame_count": len(attachment_result.frames),
            "relative_bridge_count": len(relative_attachment_bridges),
            "relative_bridge_status": (
                relative_result.status if relative_result is not None else "DISABLED"
            ),
            "relative_bridge_authored_runtime_only_not_source_truth": True,
            "attachment_target_orientation_status": attachment_result.status,
            "attachment_max_position_residual_world": attachment_result.max_target_position_residual_world,
            "attachment_orientation_mode": attachment_orientation_mode,
            "attachment_orientation_solver_is_opt_in": True,
            "xpbd_surface_status": (
                surface_result.status if surface_result is not None else "DISABLED"
            ),
            "xpbd_surface_contact_projections": (
                surface_result.contact_projections if surface_result is not None else 0
            ),
            "xpbd_surface_max_stretch_error": (
                surface_result.max_stretch_relative_error
                if surface_result is not None else None
            ),
            "xpbd_surface_max_area_error": (
                surface_result.max_area_relative_error
                if surface_result is not None else None
            ),
            "secondary_motion_mode": (
                "DECLARED_XPBD_SECONDARY_V1" if xpbd_result is not None
                else "CRITICALLY_DAMPED_DECLARED_CHAIN_RESEARCH"
                if secondary_result is not None else "DISABLED"
            ),
            "xpbd_status": xpbd_result.status if xpbd_result is not None else "DISABLED",
            "xpbd_contact_projections": (
                xpbd_result.applied_contact_projections
                if xpbd_result is not None else 0
            ),
            "xpbd_max_segment_relative_error": (
                xpbd_result.max_segment_relative_error
                if xpbd_result is not None else None
            ),
            "xpbd_max_contact_penetration": (
                xpbd_result.max_contact_penetration
                if xpbd_result is not None else None
            ),
            "xpbd_unsimulated_initialization": (
                xpbd_result is not None
                and xpbd_result.status == "INITIALIZED_XPBD_UNSIMULATED"
            ),
            "secondary_motion_max_segment_length_error": (
                secondary_result.max_secondary_segment_error
                if secondary_result is not None else None
            ),
            "secondary_motion_max_deviation_rad": (
                secondary_result.max_secondary_angular_deviation_rad
                if secondary_result is not None else None
            ),
            "deformer_kernel": (
                "PREPARED_SPARSE_NUMPY_RESEARCH_ONLY"
                if prepared_skin is not None else "LEGACY_LBS_V1"
            ),
        },
    )


def evaluate_mechanics_intervention_sequence_v1(
    mesh: CanonicalMeshIR,
    rig: CanonicalRigIRV2,
    skin: CanonicalSkinIRV2,
    mechanics: CanonicalMechanicsIRV1,
    steps: tuple[MechanicsInterventionStepV1, ...],
    *,
    motion: CanonicalMotionIRV2 | None = None,
    max_allowed_constraint_residual: float = 1.0e-4,
    max_allowed_segment_strain: float = 1.0e-3,
    solver_mode: str = "FABRIK_V1",
    pinned_contact_control_ids: tuple[str, ...] = (),
    pinned_world_targets: Mapping[str, Sequence[float]] | None = None,
    prepared_skin: PreparedMechanicsSkinDeformerV1 | None = None,
    multi_goal_jacobian_mode: str = "NUMERIC_V1",
    active_parameter_keys: tuple[tuple[str, str], ...] | None = None,
    active_parameter_policy: str = "EXPLICIT_OR_ALL",
    singularity_recovery_mode: str = "DISABLED",
    required_attachment_world_orientations: Mapping[str, Sequence[Sequence[float]]] | None = None,
    required_attachment_world_positions: Mapping[str, Sequence[float]] | None = None,
    attachment_orientation_mode: str = "EVALUATE_ONLY",
    attachment_orientation_tolerance_rad: float = 1e-3,
    relative_attachment_bridges: tuple[DeclaredRelativeAttachmentBridgeV1, ...] = (),
    secondary_motion_policy: SecondaryMotionPolicyV1 | None = None,
    xpbd_secondary_domain: XPBDSecondaryDomainV1 | None = None,
    xpbd_secondary_policy: XPBDSecondaryPolicyV1 | None = None,
    xpbd_surface_domain: XPBDSurfaceDomainV1 | None = None,
    xpbd_surface_policy: XPBDSurfacePolicyV1 | None = None,
) -> MechanicsInterventionSequenceV1:
    if not steps:
        raise QualificationError("LIVE_MECHANICS_SEQUENCE_EMPTY")
    if any(not math.isfinite(float(s.time_seconds)) for s in steps):
        raise QualificationError("LIVE_MECHANICS_SEQUENCE_TIME_NONFINITE")
    if any(b.time_seconds <= a.time_seconds for a, b in zip(steps, steps[1:])):
        raise QualificationError("LIVE_MECHANICS_SEQUENCE_TIME_NOT_STRICTLY_INCREASING")
    if (required_attachment_world_positions is not None and
            any(step.attachment_world_positions is not None for step in steps)):
        raise QualificationError("LIVE_MECHANICS_ATTACHMENT_POSITION_SCHEDULE_CONFLICT")
    if (required_attachment_world_orientations is not None and
            any(step.attachment_world_orientations is not None for step in steps)):
        raise QualificationError("LIVE_MECHANICS_ATTACHMENT_ORIENTATION_SCHEDULE_CONFLICT")
    frames: list[MechanicsInterventionFrameV1] = []
    maximum_speed = 0.0
    maximum_acceleration = 0.0
    prev_velocity: dict[str, np.ndarray] | None = None
    prev_dt: float | None = None
    prev_solution: tuple[tuple[str, str, float], ...] | None = None
    warm_start_frame_count = 0
    prev_secondary_state: SecondaryMotionStateV1 | None = None
    prev_xpbd_state: XPBDSecondaryStateV1 | None = None
    prev_surface_state: XPBDSurfaceStateV1 | None = None
    prev_rank_selection: tuple[tuple[str,str], ...] | None = None
    rank_selection_changes=0
    rank_selection_reused=0
    rank_selection_rank_changes=0
    rank_selection_unjustified_churn=0
    prepared_articulation=prepare_articulation_graph_v1(rig) if solver_mode=="FABRIK_V1" else None
    prepared_surface=(prepare_xpbd_surface_v1(xpbd_surface_domain,xpbd_surface_policy)
        if xpbd_surface_domain is not None and xpbd_surface_policy is not None else None)
    for index, step in enumerate(steps):
        frame = evaluate_mechanics_intervention_frame_v1(
            mesh, rig, skin, mechanics, overrides=step.overrides,
            motion=motion, time_seconds=(step.time_seconds if motion is not None else None),
            max_allowed_constraint_residual=max_allowed_constraint_residual,
            max_allowed_segment_strain=max_allowed_segment_strain,
            solver_mode=solver_mode,
            pinned_contact_control_ids=pinned_contact_control_ids,
            pinned_world_targets=pinned_world_targets,
            initial_parameters_rad=prev_solution if solver_mode == "DECLARED_MULTI_GOAL_V1" else None,
            prepared_skin=prepared_skin,
            prepared_articulation=prepared_articulation,
            multi_goal_jacobian_mode=multi_goal_jacobian_mode,
            active_parameter_keys=active_parameter_keys,
            active_parameter_policy=active_parameter_policy,
            preferred_parameter_keys=prev_rank_selection,
            singularity_recovery_mode=singularity_recovery_mode,
            required_attachment_world_orientations=(
                step.attachment_world_orientations
                if step.attachment_world_orientations is not None
                else required_attachment_world_orientations
            ),
            required_attachment_world_positions=(
                step.attachment_world_positions
                if step.attachment_world_positions is not None
                else required_attachment_world_positions
            ),
            attachment_orientation_mode=attachment_orientation_mode,
            attachment_orientation_tolerance_rad=attachment_orientation_tolerance_rad,
            relative_attachment_bridges=relative_attachment_bridges,
            secondary_motion_policy=secondary_motion_policy,
            secondary_motion_previous_state=prev_secondary_state,
            secondary_motion_dt_seconds=(
                float(step.time_seconds - steps[index-1].time_seconds)
                if secondary_motion_policy is not None and index else None
            ),
            xpbd_secondary_domain=xpbd_secondary_domain,
            xpbd_secondary_policy=xpbd_secondary_policy,
            xpbd_secondary_previous_state=prev_xpbd_state,
            xpbd_secondary_dt_seconds=(
                float(step.time_seconds - steps[index-1].time_seconds)
                if xpbd_secondary_policy is not None and index else None
            ),
            xpbd_surface_domain=xpbd_surface_domain,
            xpbd_surface_policy=xpbd_surface_policy,
            prepared_xpbd_surface=prepared_surface,
            xpbd_surface_previous_state=prev_surface_state,
            xpbd_surface_dt_seconds=(
                float(step.time_seconds - steps[index-1].time_seconds)
                if xpbd_surface_policy is not None and index else None
            ),
        )
        prev_surface_state = (
            frame.xpbd_surface_state
            if frame.status == "PASS_MECHANICS_BEHAVIORAL_COURT" else None
        )
        prev_xpbd_state = (
            frame.xpbd_secondary_state
            if frame.status == "PASS_MECHANICS_BEHAVIORAL_COURT" else None
        )
        prev_secondary_state = (
            frame.secondary_motion_state
            if frame.status == "PASS_MECHANICS_BEHAVIORAL_COURT" else None
        )
        if active_parameter_policy=="RANK_REVEALING_RESEARCH_V1":
            next_rank = (
                frame.rank_policy_candidate_keys
                if frame.status=="PASS_MECHANICS_BEHAVIORAL_COURT"
                else ()
            )
            if prev_rank_selection is not None and next_rank:
                changed=next_rank!=prev_rank_selection
                rank_selection_changes+=int(changed)
                rank_selection_rank_changes+=int(
                    changed and len(next_rank)!=len(prev_rank_selection)
                )
                prior_span=frame.metadata["rank_policy_prior_span_relative_error"]
                if (changed and len(next_rank)==len(prev_rank_selection)
                        and prior_span is not None and prior_span<=1e-4):
                    rank_selection_unjustified_churn+=1
                rank_selection_reused+=int(
                    bool(frame.metadata["rank_policy_prior_basis_reused"])
                )
            prev_rank_selection = next_rank if next_rank else None
        if prev_solution is not None and solver_mode == "DECLARED_MULTI_GOAL_V1":
            warm_start_frame_count += 1
        prev_solution = (
            frame.joint_parameter_solution_rad
            if frame.status == "PASS_MECHANICS_BEHAVIORAL_COURT"
               and solver_mode == "DECLARED_MULTI_GOAL_V1"
            else None
        )
        if frames:
            dt = float(step.time_seconds - steps[index - 1].time_seconds)
            old = {vid: np.asarray(p, dtype=np.float64) for vid, p in zip(
                frames[-1].deformation.canonical_mesh_vertex_ids,
                frames[-1].deformation.positions,
            )}
            new = {vid: np.asarray(p, dtype=np.float64) for vid, p in zip(
                frame.deformation.canonical_mesh_vertex_ids, frame.deformation.positions,
            )}
            if set(old) != set(new):
                raise QualificationError("LIVE_MECHANICS_SEQUENCE_VERTEX_ID_DRIFT")
            velocity = {vid: (new[vid] - old[vid]) / dt for vid in old}
            maximum_speed = max(maximum_speed, *(float(np.linalg.norm(v)) for v in velocity.values()))
            if prev_velocity is not None and prev_dt is not None:
                interval = 0.5 * (dt + prev_dt)
                maximum_acceleration = max(
                    maximum_acceleration, *(
                        float(np.linalg.norm((velocity[vid] - prev_velocity[vid]) / interval))
                        for vid in velocity
                    ),
                )
            prev_velocity, prev_dt = velocity, dt
        frames.append(frame)
    return MechanicsInterventionSequenceV1(
        frames=tuple(frames),
        max_vertex_speed=maximum_speed,
        max_vertex_acceleration=maximum_acceleration,
        status=("PASS_MECHANICS_SEQUENCE_DIAGNOSTIC" if all(
            f.status == "PASS_MECHANICS_BEHAVIORAL_COURT" for f in frames
        ) else "FAIL_MECHANICS_SEQUENCE_DIAGNOSTIC"),
        metadata={
            "authority": "MECHANICS_RUNTIME_DIAGNOSTIC_ONLY",
            "all_samples_are_stateless_overrides": solver_mode != "DECLARED_MULTI_GOAL_V1",
            "control_overrides_are_transient": True,
            "multi_goal_warm_start_frame_count": warm_start_frame_count,
            "deformer_kernel": (
                "PREPARED_SPARSE_NUMPY_RESEARCH_ONLY"
                if prepared_skin is not None else "LEGACY_LBS_V1"
            ),
            "motion_authority_unchanged": True,
            "secondary_motion_mode": (
                "CRITICALLY_DAMPED_DECLARED_CHAIN_RESEARCH"
                if secondary_motion_policy is not None else "DISABLED"
            ),
            "secondary_runtime_policy_is_not_source_physics_truth": True,
            "training_authorized": False,
            "multi_goal_jacobian_mode": multi_goal_jacobian_mode,
            "active_dof_is_runtime_policy_not_rig_truth": (
                active_parameter_keys is not None
                or active_parameter_policy != "EXPLICIT_OR_ALL"
            ),
            "active_parameter_policy": active_parameter_policy,
            "rank_policy_selection_changes": rank_selection_changes,
            "rank_policy_selection_rank_changes": rank_selection_rank_changes,
            "rank_policy_selection_unjustified_churn": rank_selection_unjustified_churn,
            "singularity_recovery_mode": singularity_recovery_mode,
            "attachment_orientation_mode": attachment_orientation_mode,
            "relative_bridge_count": len(relative_attachment_bridges),
            "relative_bridge_is_explicit_runtime_contract": True,
            "per_frame_attachment_pose_tracks_supported": True,
            "attachment_position_target_required_count": (
                len(required_attachment_world_positions)
                if required_attachment_world_positions is not None else 0
            ),
            "attachment_target_required_count": (
                len(required_attachment_world_orientations)
                if required_attachment_world_orientations is not None else 0
            ),
            "rank_policy_selection_reused_frames": rank_selection_reused,
            "solver_mode": solver_mode,
            "pinned_contact_control_ids": tuple(pinned_contact_control_ids),
            "explicit_contact_world_anchor_count": (
                len(pinned_world_targets) if pinned_world_targets is not None else 0
            ),
        },
    )


__all__ = [
    "MechanicsInterventionFrameV1", "MechanicsInterventionStepV1",
    "MechanicsInterventionSequenceV1",
    "evaluate_mechanics_intervention_frame_v1",
    "evaluate_mechanics_intervention_sequence_v1",
]
