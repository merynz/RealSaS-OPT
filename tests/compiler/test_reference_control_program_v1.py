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
