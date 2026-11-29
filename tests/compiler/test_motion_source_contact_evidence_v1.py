import copy
import numpy as np
import pytest

from compiler.realsas_compiler_core.motion_source_contact_evidence_v1 import POLICY
from compiler.realsas_compiler_core.motion_control_frame_adaptation_v1 import POLICY as FRAME_POLICY
from compiler.realsas_compiler_core.motion_retarget_frames_v3 import SEGMENT_PROPORTION_POLICY
from compiler.realsas_compiler_core.source_motion_to_controls_v1 import retarget_source_motion_to_canonical_controls_v1
from compiler.realsas_compiler_core.hashing import content_sha256
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_motion_chain_twist_distribution_v1 import _parents
from tests.compiler.test_motion_segment_proportion_v1 import _source


def _request():
    return dict(policy=POLICY,target_joint_ids=["E"],source_plane_point=[0.,0.,0.],
        source_plane_normal=[0.,1.,0.],maximum_height=.01,maximum_speed=.02,
        maximum_drift=.02,minimum_duration_seconds=.5,maximum_sample_gap_seconds=1.1)


def _args(rig,mechanics):
    return dict(rig=rig,mechanics=mechanics,target_joint_to_source={"J0":"root","E":"end"},
        target_joint_to_control={"J0":"C:J0","E":"C:E"},object_rotation=np.eye(3),
        target_body_scale=3.,clip_id="contact-source",display_name="Contact source",
        intent="IMPORT",loop=False,control_frame_policy=FRAME_POLICY,
        segment_proportion_policy=SEGMENT_PROPORTION_POLICY)


def test_actual_retarget_fk_source_contact_evidence_is_bound_but_does_not_modify_tracks():
    rig,mechanics=_parents(2)
    source=_source()
    for track in source["tracks"]:
        for k in track["keyframes"]:
            k["local_rotation_quat_xyzw"]=[0.,0.,0.,1.]
            k["local_translation_xyz"]=[0.,0.,0.]
    args=_args(rig,mechanics)
    baseline=retarget_source_motion_to_canonical_controls_v1(source,**args)
    result=retarget_source_motion_to_canonical_controls_v1(source,**args,
        source_contact_request=_request())
    assert result.tracks==baseline.tracks
    assert result.metadata["segment_proportion_report"]==baseline.metadata["segment_proportion_report"]
    report=result.metadata["source_contact_evidence_report"]
    assert report["source_clip_content_sha256"]==content_sha256(source)
    assert report["report_sha256"]==content_sha256({k:v for k,v in report.items() if k!="report_sha256"})
    assert report["target_contact_activated"] is False
    assert report["source_contact_truth_qualified"] is False
    row,=report["candidate_intervals"]
    assert row["target_joint_id"]=="E" and row["source_joint_id"]=="end"
    assert row["start_seconds"]==0. and row["end_seconds"]==1.
    np.testing.assert_allclose(row["source_anchor_position"],[2.,0.,0.],atol=1e-9)
    assert row["maximum_sampled_speed"]<1e-9

    moving=copy.deepcopy(source)
    moving["tracks"][0]["keyframes"][-1]["local_translation_xyz"]=[.25,0.,0.]
    # Translation along any source-local axis moves the source joint center.
    moving_report=retarget_source_motion_to_canonical_controls_v1(moving,**args,
        source_contact_request=_request()).metadata["source_contact_evidence_report"]
    assert moving_report["candidate_intervals"]==[]
    for patch in ({"maximum_sample_gap_seconds":.1},{"source_plane_point":[0.,1.,0.]}):
        report=retarget_source_motion_to_canonical_controls_v1(source,**args,
            source_contact_request={**_request(),**patch}).metadata["source_contact_evidence_report"]
        assert report["candidate_intervals"]==[]
    with pytest.raises(QualificationError,match="PLANE_NORMAL_NOT_UNIT"):
        retarget_source_motion_to_canonical_controls_v1(source,**args,
            source_contact_request={**_request(),"source_plane_normal":[0.,2.,0.]})
