from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from compiler.realsas_compiler_core.motion_control_frame_adaptation_v1 import POLICY
from compiler.realsas_compiler_core.source_motion_to_controls_v1 import retarget_source_motion_to_canonical_controls_v1
from compiler.realsas_compiler_core.control_motion_ir_v1 import qualify_control_motion_v1
from compiler.realsas_compiler_core.canonical_motion_ir_v2 import mint_canonical_motion_v2
from compiler.realsas_compiler_core.control_motion_runtime_v2 import solve_motion_pose_v2
from compiler.realsas_compiler_core.joint_frames_v1 import derive_joint_frames_from_rows
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_motion_chain_twist_distribution_v1 import _parents


def _source():
    rows=[dict(source_joint_id="root",parent_source_joint_id=None,rest_position=[0.,0.,0.]),
          dict(source_joint_id="end",parent_source_joint_id="root",rest_position=[2.,0.,0.])]
    frames=derive_joint_frames_from_rows(rows,joint_id_key="source_joint_id",
        parent_id_key="parent_source_joint_id",position_key="rest_position")
    tracks=[]
    for sid,f in frames.items():
        F=np.asarray(f.rotation_matrix)
        keys=[]
        for t in (0.,1.):
            R=Rotation.from_rotvec([0.,0.,.6*t] if sid=="root" else [.8*t,0.,0.]).as_matrix()
            keys.append(dict(time_seconds=t,
                local_rotation_quat_xyzw=Rotation.from_matrix(F.T@R@F).as_quat().tolist(),
                local_translation_xyz=[0.,0.,0.],local_scale_xyz=[1.,1.,1.]))
        tracks.append(dict(source_joint_id=sid,keyframes=keys))
    return dict(source_skeleton=rows,tracks=tracks,metadata=dict(source_body_scale=2.))


@pytest.mark.parametrize("helper_count",[1,3,5])
def test_joint_basis_to_actual_parent_control_chart_preserves_target_anchor(helper_count):
    rig,mechanics=_parents(helper_count)
    F=Rotation.from_euler("y",43.,degrees=True).as_matrix()
    rig=replace(rig,local_frames=tuple(replace(f,basis=tuple(map(tuple,F)))
        for f in rig.local_frames))
    args=dict(rig=rig,mechanics=mechanics,
        target_joint_to_source={"J0":"root","E":"end"},
        target_joint_to_control={"J0":"C:J0","E":"C:E"},
        object_rotation=np.eye(3),target_body_scale=helper_count+1.,
        clip_id="chart",display_name="Chart",intent="IMPORT",loop=False)
    proposal=retarget_source_motion_to_canonical_controls_v1(_source(),
        **args,control_frame_policy=POLICY)
    report=proposal.metadata["control_frame_adaptation_report"]
    assert report["max_anchor_position_error"]<1e-8
    assert report["max_anchor_rotation_matrix_error"]<1e-8
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(proposal,rig=rig,mechanics=mechanics))
    pose=solve_motion_pose_v2(motion,rig=rig,mechanics=mechanics,time_seconds=1.)
    by={j.canonical_joint_id:j for j in pose.joints}
    R=Rotation.from_rotvec([0.,0.,.6]).as_matrix()
    X=Rotation.from_rotvec([.8,0.,0.]).as_matrix()
    np.testing.assert_allclose(by["J0"].rotation_basis,R,atol=1e-9)
    np.testing.assert_allclose(by["E"].solved_P,R@np.array([helper_count+1.,0.,0.]),atol=1e-9)
    np.testing.assert_allclose(by["E"].rotation_basis,R@X,atol=1e-9)
    # Legacy policy must not silently change.
    legacy=retarget_source_motion_to_canonical_controls_v1(_source(),**args)
    assert "control_frame_adaptation_report" not in legacy.metadata
    assert legacy.tracks!=proposal.tracks
    with pytest.raises(QualificationError,match="POLICY_UNSUPPORTED"):
        retarget_source_motion_to_canonical_controls_v1(_source(),**args,control_frame_policy="UNKNOWN")
