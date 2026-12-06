from __future__ import annotations

from dataclasses import replace

import numpy as np

from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
    CanonicalMeshIR,
    CanonicalMeshVertexIR,
    canonical_mesh_lineage_hash_v1,
)
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    CanonicalDeformJointIRV2,
    CanonicalJointFrameIRV2,
    CanonicalRigChainIRV2,
    CanonicalRigConstraintIRV2,
    CanonicalRigControlIRV2,
    CanonicalRigIRV2,
)
from compiler.realsas_compiler_core.canonical_skin_ir_v2 import CanonicalSkinIRV2, CanonicalSkinRowIRV2
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    ControlTransformIRV1,
    deform_mesh_lbs_v1,
    solve_control_pose_v1,
)
from compiler.realsas_compiler_core.types import SurfaceSupportBinding


def _support(i: int):
    return SurfaceSupportBinding("EXACT_SURFACE_NODE", ((f"S:{i}", 1.0),), {})


def _mesh():
    value = CanonicalMeshIR(
        vertices=(
            CanonicalMeshVertexIR(
                canonical_mesh_vertex_id="MV:0",
                support_binding=_support(0),
                component_id="body",
                P=(0.0, 0.0, 0.0),
                source_candidate_vertex_id="CV:0",
            ),
            CanonicalMeshVertexIR(
                canonical_mesh_vertex_id="MV:1",
                support_binding=_support(1),
                component_id="body",
                P=(0.0, 1.0, 0.0),
                source_candidate_vertex_id="CV:1",
            ),
            CanonicalMeshVertexIR(
                canonical_mesh_vertex_id="MV:2",
                support_binding=_support(2),
                component_id="body",
                P=(0.0, 2.0, 0.0),
                source_candidate_vertex_id="CV:2",
            ),
        ),
        faces=(("MV:0", "MV:1", "MV:2"),),
        edges=(("MV:0", "MV:1"), ("MV:1", "MV:2"), ("MV:0", "MV:2")),
        source_evidence_binding_hash="1" * 64,
        partition_binding_hash="2" * 64,
        carrier_policy_binding_hash="3" * 64,
        static_qualification_hash="4" * 64,
        carrier_evidence_hash="5" * 64,
        carrier_topology_hash="6" * 64,
        carrier_geometry_hash="7" * 64,
        proposal_evidence_refs=("8" * 64,),
        source_candidate_lineage_hash="9" * 64,
        mesh_lineage_hash="",
        metadata={"authority": "COMPILER_CANONICAL_MESH"},
    )
    return replace(value, mesh_lineage_hash=canonical_mesh_lineage_hash_v1(value))


def _rig(mesh):
    I = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    return CanonicalRigIRV2(
        joints=(
            CanonicalDeformJointIRV2("J0", (0.0, 0.0, 0.0), None, "PJ0"),
            CanonicalDeformJointIRV2("J1", (0.0, 1.0, 0.0), "J0", "PJ1"),
            CanonicalDeformJointIRV2("J2", (0.0, 2.0, 0.0), "J1", "PJ2"),
        ),
        local_frames=(
            CanonicalJointFrameIRV2("J0", I, ("RX", "RY", "RZ")),
            CanonicalJointFrameIRV2("J1", I, ("RX", "RY", "RZ")),
            CanonicalJointFrameIRV2("J2", I, ("RX", "RY", "RZ")),
        ),
        controls=(
            CanonicalRigControlIRV2("C_ROOT", "ROOT", ("J0",), None, (0.0, 0.0, 0.0), "PC0"),
            CanonicalRigControlIRV2("C_IK", "IK_EFFECTOR", ("J2",), "C_ROOT", (0.0, 2.0, 0.0), "PC1"),
            CanonicalRigControlIRV2("C_POLE", "IK_POLE", (), "C_ROOT", (1.0, 1.0, 0.0), "PC2"),
        ),
        chains=(CanonicalRigChainIRV2("K0", ("J0", "J1", "J2"), "GENERIC_KINEMATIC_CHAIN", "PK0"),),
        constraints=(
            CanonicalRigConstraintIRV2(
                "Q0", "IK", ("C_IK", "C_POLE"), ("J2",), "K0",
                {"p0": 1.0, "p1": 1.0, "p2": 1.0}, "PQ0",
            ),
        ),
        attachment_anchors=(),
        deform_root_joint_ids=("J0",),
        mesh_lineage_hash=mesh.mesh_lineage_hash,
        feature_evidence_binding_hash="1" * 64,
        proposal_evidence_hash="a" * 64,
        rig_program_qualification_hash="b" * 64,
        deform_structure_hash="c" * 64,
        control_program_hash="d" * 64,
        rig_lineage_hash="e" * 64,
        metadata={"authority": "COMPILER_CANONICAL_RIG"},
    )


def _skin(mesh, rig):
    return CanonicalSkinIRV2(
        rows=(
            CanonicalSkinRowIRV2("MV:0", (("J0", 1.0),), "CV:0"),
            CanonicalSkinRowIRV2("MV:1", (("J1", 1.0),), "CV:1"),
            CanonicalSkinRowIRV2("MV:2", (("J2", 1.0),), "CV:2"),
        ),
        mesh_lineage_hash=mesh.mesh_lineage_hash,
        deform_structure_hash=rig.deform_structure_hash,
        mesh_carrier_evidence_hash=mesh.carrier_evidence_hash,
        mesh_carrier_topology_hash=mesh.carrier_topology_hash,
        mesh_carrier_geometry_hash=mesh.carrier_geometry_hash,
        carrier_skin_qualification_hash="f" * 64,
        skin_code_proposal_hash="1" * 64,
        skin_codec_architecture_id="codec",
        skin_codec_checkpoint_hash="2" * 64,
        skin_lineage_hash="3" * 64,
        metadata={"authority": "COMPILER_CANONICAL_SKIN"},
    )


def test_ik_effector_and_pole_drive_deform_chain_without_rig_mutation():
    mesh = _mesh()
    rig = _rig(mesh)
    target = (1.0, 1.5, 0.0)
    pole = (0.0, 1.0, 1.0)
    pose = solve_control_pose_v1(
        rig,
        (
            ControlTransformIRV1("C_IK", translation=(target[0], target[1] - 2.0, target[2])),
            ControlTransformIRV1("C_POLE", translation=(pole[0] - 1.0, pole[1] - 1.0, pole[2])),
        ),
    )
    by = {j.canonical_joint_id: np.asarray(j.solved_P) for j in pose.joints}
    assert np.linalg.norm(by["J2"] - np.asarray(target)) < 1e-4
    assert abs(np.linalg.norm(by["J1"] - by["J0"]) - 1.0) < 1e-4
    assert abs(np.linalg.norm(by["J2"] - by["J1"]) - 1.0) < 1e-4
    assert pose.metadata["rig_program_mutated"] is False
    assert pose.metadata["learned_inference_performed"] is False
    assert pose.constraint_residuals[0][1] < 1e-4


def test_lbs_consumes_canonical_skin_and_mechanics_pose():
    mesh = _mesh()
    rig = _rig(mesh)
    skin = _skin(mesh, rig)
    pose = solve_control_pose_v1(
        rig,
        (ControlTransformIRV1("C_ROOT", translation=(0.5, 0.0, 0.0)),),
    )
    deformed = deform_mesh_lbs_v1(mesh, rig, skin, pose)
    assert deformed.canonical_mesh_vertex_ids == ("MV:0", "MV:1", "MV:2")
    assert np.allclose(np.asarray(deformed.positions[0]), np.asarray((0.5, 0.0, 0.0)), atol=1e-6)
    assert deformed.metadata["deformation_method"] == "LINEAR_BLEND_SKINNING"
    assert deformed.metadata["visual_rebind_performed"] is False


def test_ik_residual_is_measured_after_weighted_pose_not_before_blending():
    mesh = _mesh()
    rig = _rig(mesh)
    weighted = replace(
        rig, constraints=(replace(
            rig.constraints[0], parameters={"p0": 0.25, "p1": 0.0, "p2": 1.0},
        ),),
    )
    target = np.asarray((1.0, 1.5, 0.0), dtype=np.float64)
    pose = solve_control_pose_v1(
        weighted,
        (ControlTransformIRV1("C_IK", translation=(1.0, -0.5, 0.0)),),
    )
    endpoint = next(j for j in pose.joints if j.canonical_joint_id == "J2")
    actual_error = float(np.linalg.norm(np.asarray(endpoint.solved_P) - target))
    assert actual_error > 0.1
    assert np.isclose(pose.constraint_residuals[0][1], actual_error, atol=1e-8)


def test_ik_residual_accounts_for_later_constraint_overwrite():
    rig = _rig(_mesh())
    overriding = CanonicalRigConstraintIRV2(
        "Q_COPY", "COPY_TRANSFORM", ("C_POLE",), ("J2",),
        None, {}, "P_Q_COPY",
    )
    rig = replace(rig, constraints=rig.constraints + (overriding,))
    target = np.asarray((1.0, 1.5, 0.0), dtype=np.float64)
    pose = solve_control_pose_v1(
        rig,
        (ControlTransformIRV1("C_IK", translation=(1.0, -0.5, 0.0)),),
    )
    endpoint = next(j for j in pose.joints if j.canonical_joint_id == "J2")
    actual_error = float(np.linalg.norm(np.asarray(endpoint.solved_P) - target))
    assert np.isclose(actual_error, 0.5, atol=1e-8)
    assert np.isclose(pose.constraint_residuals[0][1], actual_error, atol=1e-8)


def test_follow_zero_and_fractional_weights_preserve_so3_rotation_contract():
    mesh = _mesh()
    rig = _rig(mesh)
    follow = CanonicalRigConstraintIRV2(
        "Q_FOLLOW", "FOLLOW", ("C_POLE",), ("J1",),
        None, {"p0": 0.0}, "P_Q_FOLLOW",
    )
    q = (float(np.sqrt(0.5)), 0.0, 0.0, float(np.sqrt(0.5)))
    control = ControlTransformIRV1("C_POLE", rotation_quat_wxyz=q)
    baseline = solve_control_pose_v1(replace(rig, constraints=()), ())
    zero = solve_control_pose_v1(replace(rig, constraints=(follow,)), (control,))
    by_baseline = {row.canonical_joint_id: row for row in baseline.joints}
    by_zero = {row.canonical_joint_id: row for row in zero.joints}
    assert np.allclose(by_zero["J1"].solved_P, by_baseline["J1"].solved_P)
    assert np.allclose(by_zero["J1"].rotation_basis, by_baseline["J1"].rotation_basis)

    half = replace(follow, parameters={"p0": 0.5})
    blended = solve_control_pose_v1(replace(rig, constraints=(half,)), (control,))
    joint = next(row for row in blended.joints if row.canonical_joint_id == "J1")
    basis = np.asarray(joint.rotation_basis)
    assert np.allclose(joint.solved_P, (0.5, 1.0, 0.0), atol=1e-8)
    assert np.allclose(basis.T @ basis, np.eye(3), atol=1e-8)
    assert np.isclose(np.linalg.det(basis), 1.0, atol=1e-8)
    assert np.allclose(basis[:2, :2], (
        (np.sqrt(0.5), -np.sqrt(0.5)),
        (np.sqrt(0.5), np.sqrt(0.5)),
    ), atol=1e-7)


def test_aim_with_zero_weight_does_not_overwrite_derived_rotation():
    rig = _rig(_mesh())
    aim = CanonicalRigConstraintIRV2(
        "Q_AIM", "AIM", ("C_POLE",), ("J1",),
        None, {"p0": 0.0}, "P_Q_AIM",
    )
    baseline = solve_control_pose_v1(replace(rig, constraints=()), ())
    zero = solve_control_pose_v1(replace(rig, constraints=(aim,)), ())
    before = next(j for j in baseline.joints if j.canonical_joint_id == "J1")
    after = next(j for j in zero.joints if j.canonical_joint_id == "J1")
    assert np.allclose(after.rotation_basis, before.rotation_basis)


def test_root_nonuniform_scale_and_rotation_affect_actual_skinned_surface():
    mesh = _mesh()
    rig = replace(_rig(mesh), constraints=())
    skin = _skin(mesh, rig)
    # Skin to root so every vertex has a nonzero rest offset to transform.
    skin = replace(skin, rows=tuple(
        replace(row, influences=(("J0", 1.0),)) for row in skin.rows
    ))
    q = (float(np.sqrt(.5)), 0.0, 0.0, float(np.sqrt(.5)))
    pose = solve_control_pose_v1(
        rig,
        (ControlTransformIRV1(
            "C_ROOT", rotation_quat_wxyz=q, scale=(2.0, 3.0, 1.0),
        ),),
    )
    root = next(j for j in pose.joints if j.canonical_joint_id == "J0")
    assert root.scale == (2.0, 3.0, 1.0)
    deformed = deform_mesh_lbs_v1(mesh, rig, skin, pose)
    expected = np.asarray(((0.,0.,0.),(-3.,0.,0.),(-6.,0.,0.)))
    assert np.allclose(np.asarray(deformed.positions), expected, atol=1e-8)
    assert deformed.metadata["joint_scale_consumed"] is True


def test_copy_and_follow_scale_are_executed_and_zero_weight_is_noop():
    mesh = _mesh()
    rig = _rig(mesh)
    following = CanonicalRigConstraintIRV2(
        "Q_SCALE", "FOLLOW", ("C_POLE",), ("J1",), None,
        {"p0": 0.5}, "PQ_SCALE",
    )
    q = (float(np.sqrt(.5)),0.,0.,float(np.sqrt(.5)))
    target=ControlTransformIRV1(
        "C_POLE", rotation_quat_wxyz=q, scale=(2.,3.,4.),
    )
    half=solve_control_pose_v1(
        replace(rig, constraints=(following,)), (target,),
    )
    joint=next(j for j in half.joints if j.canonical_joint_id=="J1")
    assert np.allclose(joint.scale, (1.5,2.,2.5),atol=1e-9)

    zero=solve_control_pose_v1(
        replace(rig,constraints=(replace(following,parameters={"p0":0.0}),)),
        (target,),
    )
    joint_zero=next(j for j in zero.joints if j.canonical_joint_id=="J1")
    assert joint_zero.scale == (1.,1.,1.)


def test_lbs_refuses_invalid_pose_scale_without_silent_clamping():
    mesh=_mesh()
    rig=replace(_rig(mesh),constraints=())
    skin=_skin(mesh,rig)
    pose=solve_control_pose_v1(rig,())
    altered=replace(
        pose,
        joints=(
            replace(pose.joints[0],scale=(0.,1.,1.)),
        ) + pose.joints[1:],
    )
    import pytest
    from compiler.realsas_compiler_core.types import QualificationError
    with pytest.raises(QualificationError,match="MECHANICS_LBS_SCALE_NONPOSITIVE"):
        deform_mesh_lbs_v1(mesh,rig,skin,altered)


def test_stretch_weight_zero_is_strict_noop_even_when_target_changes_direction():
    """A disabled STRETCH operator may report a residual, never deform the limb."""
    rig = _rig(_mesh())
    stretch = CanonicalRigConstraintIRV2(
        "Q_STRETCH", "STRETCH", ("C_IK",), ("J0", "J1", "J2"),
        "K0", {"p0": 0.0, "p1": 1.5}, "PQ_STRETCH",
    )
    target = (ControlTransformIRV1("C_IK", translation=(1.0, 0.0, 0.0)),)
    baseline = solve_control_pose_v1(replace(rig, constraints=()), target)
    disabled = solve_control_pose_v1(replace(rig, constraints=(stretch,)), target)
    assert all(np.allclose(a.solved_P, b.solved_P, atol=1e-12)
               for a, b in zip(baseline.joints, disabled.joints))
    assert np.isclose(disabled.constraint_residuals[0][1], 1.0, atol=1e-8)


def test_stretch_fractional_weight_blends_positions_and_reports_achieved_endpoint():
    rig = _rig(_mesh())
    stretch = CanonicalRigConstraintIRV2(
        "Q_STRETCH", "STRETCH", ("C_IK",), ("J0", "J1", "J2"),
        "K0", {"p0": 0.5, "p1": 1.5}, "PQ_STRETCH",
    )
    control = (ControlTransformIRV1("C_IK", translation=(1.0, 0.0, 0.0)),)
    half = solve_control_pose_v1(replace(rig, constraints=(stretch,)), control)
    full = solve_control_pose_v1(replace(
        rig, constraints=(replace(stretch, parameters={"p0": 1.0, "p1": 1.5}),)
    ), control)
    j1, j2 = half.joints[1:3]
    assert np.allclose(j1.solved_P, (0.25, 1.0, 0.0), atol=1e-8)
    assert np.allclose(j2.solved_P, (0.5, 2.0, 0.0), atol=1e-8)
    assert np.allclose(full.joints[-1].solved_P, (1.0, 2.0, 0.0), atol=1e-8)
    actual = np.linalg.norm(np.asarray(j2.solved_P) - (1., 2., 0.))
    assert np.isclose(half.constraint_residuals[0][1], actual, atol=1e-8)


def test_ik_updates_root_fk_skin_rotation_and_transports_side_branch():
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import prepare_articulation_graph_v1
    rig=_rig(_mesh())
    # Side branch on elbow, independent second physical root. Both must
    # remain separate from the IK chain; only the elbow branch follows.
    side=CanonicalDeformJointIRV2("SIDE",(0.,1.,.4),"J1","PSIDE")
    other=CanonicalDeformJointIRV2("OTHER",(4.,0.,0.),None,"POTHER")
    rig=replace(rig,joints=rig.joints+(side,other),deform_root_joint_ids=("J0","OTHER"))
    q=(float(np.sqrt(.5)),0.,0.,float(np.sqrt(.5)))
    state=(ControlTransformIRV1("C_ROOT",rotation_quat_wxyz=q),
           ControlTransformIRV1("C_IK",translation=(1.,-.5,0.)))
    posed=solve_control_pose_v1(rig,state)
    fast=solve_control_pose_v1(rig,state,prepared_articulation=prepare_articulation_graph_v1(rig))
    assert posed.joints==fast.joints
    by={j.canonical_joint_id:j for j in posed.joints}
    for a,b in (("J0","J1"),("J1","J2")):
        j,k=by[a],by[b];R=np.asarray(j.rotation_basis)
        rest=np.asarray(k.rest_P)-j.rest_P
        actual=np.asarray(k.solved_P)-j.solved_P
        np.testing.assert_allclose(R@rest,actual,atol=2e-5)
        np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-9)
        assert np.linalg.det(R)>0
    elbow=by["J1"];R=np.asarray(elbow.rotation_basis)
    np.testing.assert_allclose(by["SIDE"].solved_P,np.asarray(elbow.solved_P)+R@np.array([0.,0.,.4]),atol=1e-9)
    np.testing.assert_allclose(by["OTHER"].solved_P,other.P,atol=1e-12)
    np.testing.assert_allclose(by["OTHER"].rotation_basis,np.eye(3),atol=1e-12)
    # Actual skinning, not just a reported joint direction: use a vertex
    # at the child pivot, with a parent-only skin row.
    mesh=_mesh();skin=_skin(mesh,rig)
    skin=replace(skin,rows=(skin.rows[0],replace(skin.rows[1],influences=(("J0",1.),)),skin.rows[2]))
    deform=deform_mesh_lbs_v1(mesh,rig,skin,posed)
    np.testing.assert_allclose(deform.positions[1],by["J1"].solved_P,atol=2e-5)


def test_long_chain_pole_preserves_every_segment_and_endpoints():
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import _apply_pole
    points=[np.asarray(p,dtype=np.float64) for p in ((0,0,0),(1,.3,0),(.4,1.2,.7),(-.5,2.1,.3),(0,3,0))]
    lengths=np.linalg.norm(np.diff(points,axis=0),axis=-1)
    for weight in (.2,1.):
        out=_apply_pole(points,np.array([0.,0.,2.]),weight)
        np.testing.assert_allclose(np.linalg.norm(np.diff(out,axis=0),axis=-1),lengths,atol=1e-12)
        np.testing.assert_array_equal(out[0],points[0])
        np.testing.assert_array_equal(out[-1],points[-1])
        assert not np.allclose(out[1],points[1])
    full=_apply_pole(points,np.array([0.,0.,2.]),1.)
    assert abs(full[1][0])<1e-12 and full[1][2]>0


def test_copy_overwrite_and_fractional_follow_measure_achieved_postconditions():
    rig=_rig(_mesh())
    copy=CanonicalRigConstraintIRV2("Q_COPY","COPY_TRANSFORM",("C_POLE",),("J1",),None,{},"P_COPY")
    later=replace(copy,canonical_constraint_id="Q_LATER",input_canonical_control_ids=("C_IK",))
    pose=solve_control_pose_v1(replace(rig,constraints=(copy,later)))
    rows=dict(pose.constraint_residuals)
    assert rows["Q_COPY"]>1. and rows["Q_LATER"]==0.
    e=pose.metadata["constraint_execution_evidence"]
    assert e[0]["committed_position_error_world"]==rows["Q_COPY"]
    follow=replace(copy,operator_id="FOLLOW",parameters={"p0":.5})
    half=solve_control_pose_v1(replace(rig,constraints=(follow,)))
    assert half.constraint_residuals[0][1]==0.
    np.testing.assert_allclose(half.joints[1].solved_P,(.5,1.,0.))


def test_aim_final_direction_is_measured_separately_from_world_length():
    rig=_rig(_mesh())
    aim=CanonicalRigConstraintIRV2("Q_AIM","AIM",("C_POLE",),("J1",),None,{"p0":1.},"P_AIM")
    copy=CanonicalRigConstraintIRV2("Q_COPY","COPY_TRANSFORM",("C_IK",),("J1",),None,{},"P_COPY")
    pose=solve_control_pose_v1(replace(rig,constraints=(aim,copy)))
    evidence=pose.metadata["constraint_execution_evidence"][0]
    assert evidence["aim_direction_defined"] is True
    assert evidence["aim_target_error_rad"]>0.5
    assert evidence["endpoint_or_position_residual_world"]==0.
