from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from compiler.realsas_compiler_core.motion_retarget_frames_v3 import SEGMENT_PROPORTION_POLICY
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
          dict(source_joint_id="mid",parent_source_joint_id="root",rest_position=[1.,0.,0.]),
          dict(source_joint_id="end",parent_source_joint_id="mid",rest_position=[2.,0.,0.])]
    frames=derive_joint_frames_from_rows(rows,joint_id_key="source_joint_id",
        parent_id_key="parent_source_joint_id",position_key="rest_position")
    tracks=[]
    for sid,f in frames.items():
        F=np.asarray(f.rotation_matrix)
        keys=[]
        for t in (0.,1.):
            R=Rotation.from_rotvec([0.,0.,np.pi*.5*t if sid=="mid" else 0.]).as_matrix()
            # Root travels .5 object units at the final key. Source translations
            # are normalized by source_body_scale before the rest-frame operator.
            tr=F.T@np.array([.5*t if sid=="root" else 0.,0.,0.])/2.
            keys.append(dict(time_seconds=t,
                local_rotation_quat_xyzw=Rotation.from_matrix(F.T@R@F).as_quat().tolist(),
                local_translation_xyz=tr.tolist(),local_scale_xyz=[1.,1.,1.]))
        tracks.append(dict(source_joint_id=sid,keyframes=keys))
    return dict(source_skeleton=rows,tracks=tracks,metadata=dict(source_body_scale=2.))


def _args(rig,mechanics):
    return dict(rig=rig,mechanics=mechanics,target_joint_to_source={"J0":"root","E":"end"},
        target_joint_to_control={"J0":"C:J0","E":"C:E"},object_rotation=np.eye(3),
        target_body_scale=3.,clip_id="proportion",display_name="Proportion",intent="IMPORT",
        loop=False,control_frame_policy=POLICY)


@pytest.mark.parametrize("helpers",[1,3,5])
def test_segment_proportions_adapt_orbit_without_rescaling_root_motion(helpers):
    rig,mechanics=_parents(helpers)
    args=_args(rig,mechanics)
    p=retarget_source_motion_to_canonical_controls_v1(_source(),**args,
        segment_proportion_policy=SEGMENT_PROPORTION_POLICY)
    report=p.metadata["segment_proportion_report"]
    segments={r["target_joint_id"]:r for r in report["segments"]}
    ratio=(helpers+1)/2.
    assert segments["E"]["translation_scale"]==ratio
    assert segments["J0"]["translation_scale"]==1.5
    assert report["contact_preservation_proven"] is False
    assert p.metadata["control_frame_adaptation_report"]["max_anchor_position_error"]<1e-8
    m=mint_canonical_motion_v2(qualify_control_motion_v1(p,rig=rig,mechanics=mechanics))
    pose=solve_motion_pose_v2(m,rig=rig,mechanics=mechanics,time_seconds=1.)
    by={j.canonical_joint_id:j for j in pose.joints}
    np.testing.assert_allclose(by["J0"].solved_P,[.75,0.,0.],atol=1e-8)
    np.testing.assert_allclose(by["E"].solved_P,[.75+ratio,ratio,0.],atol=1e-8)
    np.testing.assert_allclose(by["E"].rotation_basis,
        Rotation.from_rotvec([0.,0.,np.pi/2]).as_matrix(),atol=1e-8)
    legacy=retarget_source_motion_to_canonical_controls_v1(_source(),**args)
    assert "segment_proportion_report" not in legacy.metadata


def test_proportion_requires_control_lowering_and_aligned_anchor_chords():
    rig,mechanics=_parents(1)
    args=_args(rig,mechanics)
    with pytest.raises(QualificationError,match="SEGMENT_REQUIRES_CONTROL_FRAME"):
        retarget_source_motion_to_canonical_controls_v1(_source(),
            **{**args,"control_frame_policy":None},segment_proportion_policy=SEGMENT_PROPORTION_POLICY)
    wrong=replace(rig,joints=tuple(replace(j,P=(2.,1.,0.)) if j.canonical_joint_id=="E" else j
        for j in rig.joints))
    with pytest.raises(QualificationError,match="SEGMENT_ALIGNMENT_UNSUPPORTED"):
        retarget_source_motion_to_canonical_controls_v1(_source(),
            **_args(wrong,mechanics),segment_proportion_policy=SEGMENT_PROPORTION_POLICY)
