from __future__ import annotations

"""Attachment world-frame and declared orientation (not IK orientation solving)."""

from dataclasses import replace

import numpy as np
import pytest

from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    CanonicalAttachmentAnchorIRV2,
)
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    ControlTransformIRV1, solve_control_pose_v1,
)
from compiler.realsas_compiler_core.mechanics_attachment_frames_v1 import (
    evaluate_attachment_world_frames_v1,
)
from compiler.realsas_compiler_core.mechanics_live_runtime_v1 import (
    evaluate_mechanics_intervention_frame_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_mechanics_live_multigoal_integration_v1 import _objects


I=((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))
RZ90=((0.,-1.,0.),(1.,0.,0.),(0.,0.,1.))


def _case():
    mesh,rig,skin,mechanics=_objects()
    anchor=CanonicalAttachmentAnchorIRV2(
        canonical_anchor_id="GRIP:0",
        parent_canonical_joint_id="BASE",
        local_P=(0.25,0.5,0.),
        source_proposal_anchor_id="fixture:grip",
        metadata={"local_basis":RZ90,
                  "source_orientation_proven":False,
                  "research_declared_grip":True},
    )
    rig=replace(rig,attachment_anchors=(anchor,))
    return mesh,rig,skin,mechanics


def test_declared_grip_orientation_tracks_joint_world_basis_and_offset():
    mesh,rig,skin,mechanics=_case()
    pose=solve_control_pose_v1(rig,(ControlTransformIRV1(
        "A_HANDLE",translation=(-0.2,0.2,0.),
    ),))
    root=next(j for j in pose.joints if j.canonical_joint_id=="BASE")
    R=np.asarray(root.rotation_basis)
    expected=R@np.asarray(RZ90)
    record=evaluate_attachment_world_frames_v1(
        rig,pose,required_world_orientations={"GRIP:0":expected.tolist()},
    )
    assert record.status=="PASS_ATTACHMENT_FRAME_COURT"
    assert record.max_target_angular_residual_rad<1e-6
    grip=record.frames[0]
    assert grip.orientation_authority=="DECLARED_LOCAL_GRIP_BASIS_RESEARCH_ONLY"
    assert np.allclose(grip.world_basis,expected,atol=1e-12)
    assert np.allclose(grip.world_P,
                       np.asarray(root.solved_P)+R@np.asarray((.25,.5,0.)))
    assert record.metadata["orientation_ik_solver_executed"] is False


def test_attachment_orientation_mismatch_not_minted_as_ik_success():
    _,rig,_,_= _case()
    pose=solve_control_pose_v1(rig,())
    result=evaluate_attachment_world_frames_v1(
        rig,pose,required_world_orientations={"GRIP:0":I},
        angular_tolerance_rad=.1,
    )
    assert result.status=="FAIL_ATTACHMENT_ORIENTATION_TARGET"
    assert result.max_target_angular_residual_rad>1.5


def test_unqualified_local_grip_orientation_cannot_be_used_as_target():
    _,rig,_,_=_case()
    anchor=replace(rig.attachment_anchors[0],metadata={})
    rig=replace(rig,attachment_anchors=(anchor,))
    pose=solve_control_pose_v1(rig,())
    observed=evaluate_attachment_world_frames_v1(rig,pose)
    assert observed.frames[0].orientation_authority=="PARENT_ORIENTATION_ONLY_NOT_AUTHORED_GRIP"
    with pytest.raises(QualificationError,match="ORIENTATION_NOT_AUTHORED"):
        evaluate_attachment_world_frames_v1(
            rig,pose,required_world_orientations={"GRIP:0":I},
        )


def test_bad_attachment_frames_and_parent_controls_fail_closed():
    _,rig,_,_=_case()
    pose=solve_control_pose_v1(rig,())
    with pytest.raises(QualificationError,match="TARGET_ANCHOR_UNKNOWN"):
        evaluate_attachment_world_frames_v1(
            rig,pose,required_world_orientations={"FAKE":I},
        )
    with pytest.raises(QualificationError,match="LOCAL_GRIP_BASIS_INVALID"):
        evaluate_attachment_world_frames_v1(
            replace(rig,attachment_anchors=(
                replace(rig.attachment_anchors[0],
                        metadata={"local_basis":((2.,0.,0.),(0.,1.,0.),(0.,0.,1.))}),
            )),pose,
        )
    with pytest.raises(QualificationError,match="CONTROL_PARENT_NOT_EXECUTABLE_V1"):
        evaluate_attachment_world_frames_v1(
            replace(rig,attachment_anchors=(
                replace(rig.attachment_anchors[0],
                        parent_canonical_joint_id=None,
                        parent_canonical_control_id="A_HANDLE"),
            )),pose,
        )
    with pytest.raises(QualificationError,match="POSE_LINEAGE_DRIFT"):
        evaluate_attachment_world_frames_v1(
            rig,replace(pose,control_program_hash="not-current"),
        )


def test_attachment_frame_is_evaluated_in_primary_mechanics_before_secondary():
    mesh,rig,skin,mechanics=_case()
    frame=evaluate_mechanics_intervention_frame_v1(
        mesh,rig,skin,mechanics,
        # Reachable arc with B pinned at full extension (A1 + unit link).
        overrides=(ControlTransformIRV1("A_HANDLE",translation=(-0.4,0.8,0.)),),
        solver_mode="DECLARED_MULTI_GOAL_V1",
        pinned_contact_control_ids=("B_HANDLE",),
        max_allowed_constraint_residual=1e-3,
    )
    assert frame.status=="PASS_MECHANICS_BEHAVIORAL_COURT",frame.failures
    assert frame.attachment_frames is not None
    assert len(frame.attachment_frames.frames)==1
    assert frame.metadata["attachment_frames_evaluated_before_secondary"] is True
    assert frame.metadata["attachment_frame_count"]==1
    assert frame.attachment_frames.frames[0].orientation_authority=="DECLARED_LOCAL_GRIP_BASIS_RESEARCH_ONLY"


def test_runtime_orientation_requirement_is_real_fail_not_automatically_rotated_grip():
    mesh,rig,skin,mechanics=_case()
    frame=evaluate_mechanics_intervention_frame_v1(
        mesh,rig,skin,mechanics,
        required_attachment_world_orientations={"GRIP:0":I},
    )
    assert frame.status=="FAIL_MECHANICS_BEHAVIORAL_COURT"
    assert "ATTACHMENT_FRAME_NOT_QUALIFIED" in frame.failures
    assert frame.metadata["attachment_target_orientation_status"]=="FAIL_ATTACHMENT_ORIENTATION_TARGET"
    assert frame.attachment_frames.max_target_angular_residual_rad>1.5
    # This is an evaluator, never a disguised IK orientation optimizer:
    assert frame.attachment_frames.metadata["orientation_ik_solver_executed"] is False


def test_control_parent_socket_frame_agrees_with_studio_position():
    from compiler.realsas_compiler_core.mechanics_attachment_socket_runtime_v1 import solve_attachment_socket_world_v1
    _,rig,_,_=_case()
    anchor=replace(rig.attachment_anchors[0],parent_canonical_joint_id=None,
                   parent_canonical_control_id="A_HANDLE",metadata={})
    rig=replace(rig,attachment_anchors=(anchor,))
    state=(ControlTransformIRV1("A_HANDLE",translation=(.2,.3,0.),
                               scale=(2.,1.,1.)),)
    pose=solve_control_pose_v1(rig,state)
    result=evaluate_attachment_world_frames_v1(rig,pose,control_state=state)
    studio=solve_attachment_socket_world_v1(rig,pose,state)
    assert result.frames[0].parent_canonical_control_id=="A_HANDLE"
    assert np.allclose(result.frames[0].world_P,studio["GRIP:0"])
    assert result.frames[0].orientation_authority=="PARENT_ORIENTATION_ONLY_NOT_AUTHORED_GRIP"


def test_scaled_joint_parent_socket_frame_agrees_with_studio_position():
    from compiler.realsas_compiler_core.mechanics_attachment_socket_runtime_v1 import solve_attachment_socket_world_v1
    _,rig,_,_=_case()
    rig=replace(rig,attachment_anchors=(replace(rig.attachment_anchors[0],metadata={}),))
    pose=solve_control_pose_v1(rig,())
    pose=replace(pose,joints=tuple(replace(j,scale=(2.,1.,1.))
        if j.canonical_joint_id=="BASE" else j for j in pose.joints))
    result=evaluate_attachment_world_frames_v1(rig,pose)
    assert np.allclose(result.frames[0].world_P,solve_attachment_socket_world_v1(rig,pose)["GRIP:0"])


def test_control_joint_transport_compares_bind_to_pose_not_parent_origins():
    from compiler.realsas_compiler_core.mechanics_attachment_socket_runtime_v1 import (
        verify_attachment_host_transport_v1,
    )
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import CanonicalRigControlIRV2
    _,rig,_,_=_case()
    host=next(j for j in rig.joints if j.canonical_joint_id=="BASE")
    origin=np.asarray(host.P)
    control=CanonicalRigControlIRV2("SOCKET","SOCKET_CONTROL",("BASE",),None,
                                   tuple(origin+np.asarray((.5,0.,0.))),"PC")
    anchor=replace(rig.attachment_anchors[0],parent_canonical_joint_id=None,
                   parent_canonical_control_id="SOCKET",local_P=(0.,.2,0.),metadata={})
    rig=replace(rig,controls=(control,),constraints=(),attachment_anchors=(anchor,))
    state=(ControlTransformIRV1("SOCKET",translation=(.2,.3,0.),
                               rotation_quat_wxyz=(2**-.5,0.,0.,2**-.5)),)
    pose=solve_control_pose_v1(rig,state)
    args=dict(anchor_id="GRIP:0",host_joint_id="BASE",length_tolerance=1.e-6)
    bind=verify_attachment_host_transport_v1(rig,pose,control_state=state,**args)
    np.testing.assert_allclose(bind,origin+(.5,.2,0.))
    with pytest.raises(QualificationError,match="CONTROL_STATE_REQUIRED"):
        verify_attachment_host_transport_v1(rig,pose,control_state=None,**args)
    drift=replace(pose,joints=tuple(replace(j,solved_P=tuple(np.asarray(j.solved_P)+(.01,0.,0.)))
                if j.canonical_joint_id=="BASE" else j for j in pose.joints))
    with pytest.raises(QualificationError,match="CONTROL_JOINT_DRIFT"):
        verify_attachment_host_transport_v1(rig,drift,control_state=state,**args)
    # A joint rotating around the coincident socket point can preserve that
    # point but not the rigid transport. Basis disagreement still rejects.
    drift=replace(pose,joints=tuple(replace(j,rotation_basis=I)
                if j.canonical_joint_id=="BASE" else j for j in pose.joints))
    with pytest.raises(QualificationError,match="CONTROL_JOINT_DRIFT"):
        verify_attachment_host_transport_v1(rig,drift,control_state=state,**args)


def test_sequential_shared_root_ik_does_not_certify_overwritten_target():
    mesh,rig,skin,mechanics=_case()
    frame=evaluate_mechanics_intervention_frame_v1(mesh,rig,skin,mechanics,
        overrides=(ControlTransformIRV1("A_HANDLE",translation=(-.2,.2,0.)),))
    # A chain's side-branch transport can invalidate another ordered goal
    # at their shared BASE. Never discard that measured residual to keep
    # the attachment frame test green.
    assert frame.status=="FAIL_MECHANICS_BEHAVIORAL_COURT"
    assert "CONSTRAINT_RESIDUAL_EXCEEDED" in frame.failures
    assert frame.max_constraint_residual>1e-4
