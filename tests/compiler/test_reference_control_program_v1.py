from dataclasses import replace
import numpy as np
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    control_world_transforms_v1,reconstruct_rigid_reference_control_state_v1,
    evaluate_rigid_reference_program_v1,
)
from tests.compiler.test_mechanics_multigoal_solver_v1 import _branched_rig


def test_nested_control_world_inverse_with_pi_rotation():
    rig=_branched_rig()
    rig=replace(rig,controls=(rig.controls[0],replace(rig.controls[1],
        parent_canonical_control_id="A_HANDLE")))
    R=np.diag([-1.,-1.,1.])
    S=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    world={"A_HANDLE":((3.,4.,1.),R),"B_HANDLE":((1.,2.,3.),S)}
    state=reconstruct_rigid_reference_control_state_v1(rig,world_frames=world,tolerance=1e-8)
    replay=control_world_transforms_v1(rig,state)
    for k,(p,r) in world.items():
        np.testing.assert_allclose(replay[k][0],p,atol=1e-12)
        np.testing.assert_allclose(replay[k][1],r,atol=1e-12)


def test_control_replay_does_not_imply_constraint_feasibility():
    rig=_branched_rig()
    joint={j.canonical_joint_id:(j.P,np.eye(3)) for j in rig.joints}
    world={c.canonical_control_id:(c.rest_P,np.eye(3)) for c in rig.controls}
    limits=dict(control_replay=1e-6,joint_position=1e-5,
        joint_rotation_frobenius=1e-5,constraint_residual=1e-5)
    rest=evaluate_rigid_reference_program_v1(rig,world_frames=world,joint_targets=joint,limits=limits)
    assert rest["status"]=="PASS_MEASURED_REFERENCE_PROGRAM"
    world["A_HANDLE"]=((20.,0.,0.),np.eye(3))
    bad=evaluate_rigid_reference_program_v1(rig,world_frames=world,joint_targets=joint,limits=limits)
    assert bad["status"]=="FAIL_MEASURED_REFERENCE_PROGRAM"
    assert bad["errors"]["constraint_residual"]>1.
    assert not bad["compiler_admission"] and not bad["global_ik_feasibility_certified"]


def test_declared_dof_audit_is_parent_relative_and_distinguishes_missing_limits():
    from compiler.realsas_compiler_core.mechanics_declared_dof_court_v1 import measure_rigid_declared_dof_v1
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import solve_control_pose_v1
    rig=_branched_rig();pose=solve_control_pose_v1(rig)
    angle=.4
    R=np.array([[np.cos(angle),-np.sin(angle),0.],[np.sin(angle),np.cos(angle),0.],[0.,0.,1.]])
    rotated=replace(pose,joints=tuple(replace(j,solved_P=tuple(R@np.array(j.rest_P)),
        rotation_basis=tuple(map(tuple,R))) for j in pose.joints))
    measure=lambda r,p:measure_rigid_declared_dof_v1(r,p,position_tolerance=1e-6,rotation_tolerance=1e-6)
    ok=measure(rig,rotated)
    assert ok["status"]=="PASS_MEASURED_RIGID_DECLARED_DOF"
    assert ok["source_limits_qualified"] is False
    # A locked child inherits world rotation but has no relative motion.
    assert next(x for x in ok["rows"] if x["joint_id"]=="A2")["status"]=="PASS_DECLARED_CHART"
    limited=replace(rig,local_frames=(replace(rig.local_frames[0],metadata={"rotation_limits_rad":{"RZ":[-.1,.1]}}),)+rig.local_frames[1:])
    bad=measure(limited,rotated)
    assert bad["status"]=="HOLD_RIGID_DECLARED_DOF"
    assert next(x for x in bad["rows"] if x["joint_id"]=="BASE")["status"]=="HOLD_ROTATION_CHART"
    moved=replace(rotated,joints=tuple(replace(j,solved_P=tuple(np.array(j.solved_P)+[0,0,.2]))
        if j.canonical_joint_id=="A2" else j for j in rotated.joints))
    assert measure(rig,moved)["status"]=="HOLD_RIGID_DECLARED_DOF"


def test_two_axis_chart_rejects_forbidden_rotation_and_nonidentity_basis():
    from compiler.realsas_compiler_core.mechanics_declared_dof_court_v1 import _rotation_chart
    from scipy.spatial.transform import Rotation
    R=Rotation.from_euler("XY",[.6,-.7]).as_matrix()
    assert _rotation_chart(R,("RX","RY"),{},1e-7)[0]
    assert not _rotation_chart(Rotation.from_euler("Z",.5).as_matrix(),("RX","RY"),{},1e-7)[0]
    assert not _rotation_chart(R,("RX","RY"),{"RX":[-.1,.1]},1e-7)[0]
