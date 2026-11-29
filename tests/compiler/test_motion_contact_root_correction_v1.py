from dataclasses import replace
import numpy as np
import pytest

from compiler.realsas_compiler_core.motion_contact_root_correction_v1 import POLICY, correct_planted_anchor_root_v1
from compiler.realsas_compiler_core.control_motion_ir_v1 import qualify_control_motion_v1, seal_control_motion_proposal_v1
from compiler.realsas_compiler_core.canonical_motion_ir_v2 import mint_canonical_motion_v2
from compiler.realsas_compiler_core.control_motion_runtime_v2 import solve_motion_pose_v2
from compiler.realsas_compiler_core.source_motion_to_controls_v1 import retarget_source_motion_to_canonical_controls_v1
from compiler.realsas_compiler_core.motion_control_frame_adaptation_v1 import POLICY as FRAME_POLICY
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_motion_chain_twist_distribution_v1 import _parents, _proposal
from tests.compiler.test_motion_segment_proportion_v1 import _source


def _request(*contacts):
    return dict(policy=POLICY,root_control_id="C:J0",
        contacts=list(contacts),position_tolerance=1.e-7,maximum_root_correction=5.)


def _pin(jid,p):
    return dict(joint_id=jid,start_seconds=0.,end_seconds=1.,world_position=p)


def _linear(rig,mechanics):
    p=_proposal(rig,mechanics)
    tracks=[]
    for track in p.tracks:
        keys=tuple(replace(k,translation=(k.time_seconds,0.,0.) if track.canonical_control_id=="C:J0" else (0.,0.,0.),
            rotation_quat_wxyz=(1.,0.,0.,0.)) for k in track.keys)
        tracks.append(replace(track,keys=keys))
    return seal_control_motion_proposal_v1(replace(p,tracks=tuple(tracks),loop=False))


def _pose(p,rig,mechanics,t):
    clip=mint_canonical_motion_v2(qualify_control_motion_v1(p,rig=rig,mechanics=mechanics))
    return {j.canonical_joint_id:j for j in solve_motion_pose_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t).joints}


def test_two_compatible_planted_anchors_remove_shared_root_sliding_without_deformation():
    rig,mechanics=_parents(2)
    p=_linear(rig,mechanics)
    base=_pose(p,rig,mechanics,0.)
    req=_request(_pin("E",list(base["E"].solved_P)),_pin("tip",list(base["tip"].solved_P)))
    got=correct_planted_anchor_root_v1(p,rig=rig,mechanics=mechanics,request=req)
    report=got.metadata["contact_root_correction_report"]
    assert report["maximum_authored_key_contact_error_before"]==pytest.approx(1.)
    assert report["maximum_sampled_contact_error_after"]<1.e-8
    assert report["contact_probe_count"]==6
    assert report["continuous_contact_proven"] is False
    for t in (0.,.25,.5,.75,1.):
        pose=_pose(got,rig,mechanics,t)
        for jid in pose:
            np.testing.assert_allclose(pose[jid].solved_P,base[jid].solved_P,atol=1.e-9)
    with pytest.raises(QualificationError,match="INCOMPATIBLE_SIMULTANEOUS_CONTACTS"):
        correct_planted_anchor_root_v1(p,rig=rig,mechanics=mechanics,
            request=_request(_pin("E",list(base["E"].solved_P)),_pin("tip",[0.,0.,0.])))
    with pytest.raises(QualificationError,match="CORRECTION_BOUND"):
        correct_planted_anchor_root_v1(p,rig=rig,mechanics=mechanics,
            request={**req,"maximum_root_correction":.1})


def test_source_retarget_contact_policy_produces_root_correction_receipt():
    rig,mechanics=_parents(2)
    source=_source()
    # Preserve only linear root travel; remove source middle rotation.
    for tr in source["tracks"]:
        for k in tr["keyframes"]:
            k["local_rotation_quat_xyzw"]=[0.,0.,0.,1.]
    p=retarget_source_motion_to_canonical_controls_v1(source,rig=rig,mechanics=mechanics,
        target_joint_to_source={"J0":"root","E":"end"},
        target_joint_to_control={"J0":"C:J0","E":"C:E"},object_rotation=np.eye(3),
        target_body_scale=3.,clip_id="plant",display_name="Plant",intent="IMPORT",loop=False,
        control_frame_policy=FRAME_POLICY,contact_root_correction=_request(_pin("E",[3.,0.,0.])))
    assert p.metadata["contact_root_correction_report"]["maximum_sampled_contact_error_after"]<1.e-8
    np.testing.assert_allclose(_pose(p,rig,mechanics,1.)["E"].solved_P,[3.,0.,0.],atol=1.e-8)


def test_contact_transition_preserves_hard_interval_and_bounds_free_gap_velocity():
    from compiler.realsas_compiler_core.control_motion_ir_v1 import ControlMotionKeyProposalIRV1
    rig,mechanics=_parents(2)
    p=_linear(rig,mechanics)
    times=tuple(i/8. for i in range(9))
    p=seal_control_motion_proposal_v1(replace(p,tracks=tuple(
        replace(t,keys=tuple(ControlMotionKeyProposalIRV1(time_seconds=s,
            translation=(s,0.,0.) if t.canonical_control_id=="C:J0" else (0.,0.,0.))
            for s in times)) for t in p.tracks)))
    pin={**_pin("E",[3.,0.,0.]),"start_seconds":.375,"end_seconds":.625}
    req={**_request(pin),"transition":{"duration_seconds":.25,
        "maximum_correction_speed":10.,"maximum_correction_velocity_jump":10.}}
    got=correct_planted_anchor_root_v1(p,rig=rig,mechanics=mechanics,request=req)
    report=got.metadata["contact_root_correction_report"]["transition_report"]
    assert report["free_keys_adjusted"]==2
    assert report["continuous_derivative_proven"] is False
    for t in (.375,.4375,.5,.5625,.625):
        np.testing.assert_allclose(_pose(got,rig,mechanics,t)["E"].solved_P,[3.,0.,0.],atol=1e-8)
    for t in (0.,.125,.875,1.):
        np.testing.assert_allclose(_pose(got,rig,mechanics,t)["J0"].solved_P,[t,0.,0.],atol=1e-8)
    np.testing.assert_allclose(_pose(got,rig,mechanics,.25)["J0"].solved_P,[.0625,0.,0.],atol=1e-8)
    with pytest.raises(QualificationError,match="TRANSITION_VELOCITY_BOUND"):
        correct_planted_anchor_root_v1(p,rig=rig,mechanics=mechanics,request={
            **req,"transition":{**req["transition"],"maximum_correction_speed":.1}})
    with pytest.raises(QualificationError,match="LOOP_TRANSITION_UNSUPPORTED"):
        correct_planted_anchor_root_v1(seal_control_motion_proposal_v1(replace(p,loop=True)),
            rig=rig,mechanics=mechanics,request=req)
