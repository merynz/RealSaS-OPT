from dataclasses import replace
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from compiler.realsas_compiler_core.motion_contact_fk_ik_v1 import POLICY, correct_planted_anchor_fk_ik_v1
from compiler.realsas_compiler_core.control_motion_ir_v1 import seal_control_motion_proposal_v1
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_motion_chain_twist_distribution_v1 import _parents
from tests.compiler.test_motion_contact_root_correction_v1 import _linear, _pose, _pin


def _stationary(rig,mechanics):
    p=_linear(rig,mechanics)
    return seal_control_motion_proposal_v1(replace(p,tracks=tuple(
        replace(t,keys=tuple(replace(k,translation=(0.,0.,0.)) for k in t.keys))
        for t in p.tracks)))


def _request(*contacts):
    return dict(policy=POLICY,fk_control_ids=["C:H0"],contacts=list(contacts),
        position_tolerance=1.e-7,maximum_rotation_correction_rad=1.)


def test_two_planted_goals_solved_in_fk_chart_without_touching_root_or_segment_lengths():
    rig,mechanics=_parents(2)
    p=_stationary(rig,mechanics)
    base=_pose(p,rig,mechanics,0.)
    pivot=np.asarray(base["H0"].solved_P)
    rot=Rotation.from_rotvec([0.,0.,.25])
    goals={jid:pivot+rot.apply(np.asarray(base[jid].solved_P)-pivot) for jid in ("E","tip")}
    req=_request(*(_pin(jid,x.tolist()) for jid,x in goals.items()))
    got=correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,request=req)
    report=got.metadata["contact_fk_ik_report"]
    assert report["maximum_sampled_contact_error_after"]<1.e-7
    assert report["maximum_baseline_segment_length_drift"]<1.e-8
    assert report["maximum_key_contact_error_before"]>.1
    assert report["contact_probe_count"]==6
    assert report["root_track_modified"] is False
    assert report["continuous_contact_proven"] is False
    assert all(t in got.tracks for t in p.tracks)
    assert len(got.tracks)==len(p.tracks)+1
    for t in (0.,.25,.5,.75,1.):
        solved=_pose(got,rig,mechanics,t)
        for jid,x in goals.items():
            np.testing.assert_allclose(solved[jid].solved_P,x,atol=1.e-7)
        np.testing.assert_allclose(solved["J0"].solved_P,base["J0"].solved_P,atol=1.e-9)


def test_fk_contact_rejects_unreachable_target_and_declared_joint_limits():
    rig,mechanics=_parents(2)
    p=_stationary(rig,mechanics)
    with pytest.raises(QualificationError,match="CONTACT_TARGET_UNREACHABLE"):
        correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,
            request=_request(_pin("E",[100.,0.,0.])))
    limited=replace(rig,local_frames=tuple(
        replace(f,metadata={"rotation_limits_rad":{"RZ":[-.2,.2]}}) if f.canonical_joint_id=="H0" else f
        for f in rig.local_frames))
    with pytest.raises(QualificationError,match="UNLIMITED_SPHERICAL_NONROOT"):
        correct_planted_anchor_fk_ik_v1(p,rig=limited,mechanics=mechanics,
            request=_request(_pin("E",[3.,0.,0.])))


def test_single_axis_contact_ik_respects_rotated_canonical_hinge_and_absolute_limits():
    rig,mechanics=_parents(2)
    F=Rotation.from_euler("x",30.,degrees=True).as_matrix()
    axis=F[:,2]
    rig=replace(rig,local_frames=tuple(replace(f,basis=tuple(map(tuple,F)),
        dof_labels=("RZ",),metadata={"rotation_limits_rad":{"RZ":[-.1,.4]}})
        if f.canonical_joint_id=="H0" else f for f in rig.local_frames))
    p=_stationary(rig,mechanics)
    base=_pose(p,rig,mechanics,0.)
    pivot=np.asarray(base["H0"].solved_P)
    def goal(angle):
        return pivot+Rotation.from_rotvec(axis*angle).apply(np.asarray(base["E"].solved_P)-pivot)
    got=correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,
        request=_request(_pin("E",goal(.25).tolist())))
    report=got.metadata["contact_fk_ik_report"]
    assert report["optimization_dof_count"]==1
    hinge,=report["limited_hinge_controls"]
    assert hinge["limits_rad"]==[-.1,.4]
    np.testing.assert_allclose(hinge["axis_rest_object"],axis,atol=1e-10)
    for t in (0.,.5,1.):
        solved=_pose(got,rig,mechanics,t)
        np.testing.assert_allclose(solved["E"].solved_P,goal(.25),atol=1e-7)
        np.testing.assert_allclose(solved["H0"].rotation_basis,
            Rotation.from_rotvec(axis*.25).as_matrix(),atol=1e-7)
    with pytest.raises(QualificationError,match="CONTACT_TARGET_UNREACHABLE"):
        correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,
            request=_request(_pin("E",goal(.6).tolist())))
    narrowed=replace(rig,local_frames=tuple(replace(f,
        metadata={"rotation_limits_rad":{"RZ":[-.1,.1]}}) if f.canonical_joint_id=="H0" else f
        for f in rig.local_frames))
    with pytest.raises(QualificationError,match="HINGE_BASELINE_OR_REPLAY_LIMIT_DRIFT"):
        correct_planted_anchor_fk_ik_v1(got,rig=narrowed,mechanics=mechanics,
            request=_request(_pin("E",goal(.05).tolist())))


def test_joint_root_and_fk_contact_fit_goals_neither_operator_can_solve_alone():
    rig,mechanics=_parents(2)
    p=_stationary(rig,mechanics)
    base=_pose(p,rig,mechanics,0.)
    shift=np.array([.2,.1,0.])
    pivot=np.asarray(base["H0"].solved_P)
    rot=Rotation.from_rotvec([0.,0.,.25])
    targets={"J0":np.asarray(base["J0"].solved_P)+shift}
    targets.update({j:pivot+shift+rot.apply(np.asarray(base[j].solved_P)-pivot)
        for j in ("E","tip")})
    req=_request(*(_pin(j,x.tolist()) for j,x in targets.items()))
    with pytest.raises(QualificationError,match="CONTACT_DOMAIN"):
        correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,request=req)
    req["root_translation"]={"root_control_id":"C:J0","maximum_root_correction":.6}
    result=correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,request=req)
    report=result.metadata["contact_fk_ik_report"]
    assert report["joint_root_fk_optimization"] is True
    assert report["optimization_dof_count"]==6
    assert report["maximum_sampled_root_correction"]==pytest.approx(np.linalg.norm(shift),abs=1e-7)
    assert report["maximum_sampled_root_rotation_drift"]<1e-8
    assert report["maximum_baseline_segment_length_drift"]<1e-8
    assert report["maximum_protected_position_drift"]<1e-8
    for t in (0.,.5,1.):
        actual=_pose(result,rig,mechanics,t)
        for j,x in targets.items():np.testing.assert_allclose(actual[j].solved_P,x,atol=1e-7)
    with pytest.raises(QualificationError,match="CONTACT_TARGET_UNREACHABLE"):
        correct_planted_anchor_fk_ik_v1(p,rig=rig,mechanics=mechanics,request={
            **req,"root_translation":{"root_control_id":"C:J0","maximum_root_correction":.05}})
