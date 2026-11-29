from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import CanonicalMechanicsIRV1
from compiler.realsas_compiler_core.canonical_motion_ir_v2 import (
    canonical_motion_from_dict_v2,
    mint_canonical_motion_v2,
)
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    CanonicalDeformJointIRV2,
    CanonicalJointFrameIRV2,
    CanonicalRigControlIRV2,
    CanonicalRigIRV2,
)
from compiler.realsas_compiler_core.control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,
    ControlMotionKeyProposalIRV1,
    ControlMotionTrackProposalIRV1,
    qualify_control_motion_v1,
    seal_control_motion_proposal_v1,
)
from compiler.realsas_compiler_core.control_motion_runtime_v2 import (
    sample_control_transforms_v2,
    solve_motion_pose_v2,
)
from compiler.realsas_compiler_core.types import QualificationError


def _rig():
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    return CanonicalRigIRV2(
        joints=(CanonicalDeformJointIRV2("J0", (0.0, 0.0, 0.0), None, "PJ0"),),
        local_frames=(CanonicalJointFrameIRV2("J0", identity, ("RX", "RY", "RZ")),),
        controls=(CanonicalRigControlIRV2("C0", "ROOT", ("J0",), None, (0.0, 0.0, 0.0), "PC0"),),
        chains=(), constraints=(), attachment_anchors=(), deform_root_joint_ids=("J0",),
        mesh_lineage_hash="1" * 64,
        feature_evidence_binding_hash="2" * 64,
        proposal_evidence_hash="3" * 64,
        rig_program_qualification_hash="4" * 64,
        deform_structure_hash="5" * 64,
        control_program_hash="6" * 64,
        rig_lineage_hash="7" * 64,
        metadata={"authority": "COMPILER_CANONICAL_RIG"},
    )


def _mechanics(rig):
    return CanonicalMechanicsIRV1(
        mesh_lineage_hash=rig.mesh_lineage_hash,
        rig_lineage_hash=rig.rig_lineage_hash,
        deform_structure_hash=rig.deform_structure_hash,
        control_program_hash=rig.control_program_hash,
        skin_lineage_hash="8" * 64,
        constraint_schedule=(),
        executable_operator_ids=(),
        rest_pose_hash="9" * 64,
        qualification_hash="a" * 64,
        mechanics_lineage_hash="b" * 64,
        metadata={"authority": "COMPILER_CANONICAL_MECHANICS"},
    )


def _proposal(rig, mechanics):
    return seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1(
        proposal_clip_id="run",
        display_name="Run",
        intent="RUN",
        duration_seconds=1.0,
        loop=True,
        tracks=(ControlMotionTrackProposalIRV1(
            proposal_track_id="root-track",
            canonical_control_id="C0",
            keys=(
                ControlMotionKeyProposalIRV1(0.0, translation=(0.0, 0.0, 0.0)),
                ControlMotionKeyProposalIRV1(1.0, translation=(2.0, 0.0, 0.0)),
            ),
        ),),
        rig_lineage_hash=rig.rig_lineage_hash,
        control_program_hash=rig.control_program_hash,
        mechanics_lineage_hash=mechanics.mechanics_lineage_hash,
    ))


def test_control_motion_is_canonicalized_without_joint_track_authority():
    rig = _rig()
    mechanics = _mechanics(rig)
    qualified = qualify_control_motion_v1(_proposal(rig, mechanics), rig=rig, mechanics=mechanics)
    motion = mint_canonical_motion_v2(qualified)
    assert motion.metadata["editable_motion_space"] == "ANIMATOR_CONTROLS"
    assert motion.metadata["direct_joint_track_authority"] is False
    assert motion.metadata["constraint_execution_owner"] == "MECHANICS"
    assert canonical_motion_from_dict_v2(motion.to_dict()) == motion


def test_control_motion_sampling_drives_mechanics_controls_not_joint_tracks():
    rig = _rig()
    mechanics = _mechanics(rig)
    motion = mint_canonical_motion_v2(
        qualify_control_motion_v1(_proposal(rig, mechanics), rig=rig, mechanics=mechanics)
    )
    controls = sample_control_transforms_v2(motion, rig=rig, mechanics=mechanics, time_seconds=0.5)
    assert len(controls) == 1
    assert controls[0].canonical_control_id == "C0"
    assert np.allclose(controls[0].translation, (1.0, 0.0, 0.0))
    pose = solve_motion_pose_v2(motion, rig=rig, mechanics=mechanics, time_seconds=0.5)
    assert np.allclose(pose.joints[0].solved_P, (1.0, 0.0, 0.0))


def test_motion_rejects_unknown_control_without_retargeting():
    rig = _rig()
    mechanics = _mechanics(rig)
    proposal = _proposal(rig, mechanics)
    bad_track = replace(proposal.tracks[0], canonical_control_id="C_MISSING")
    bad = seal_control_motion_proposal_v1(replace(proposal, tracks=(bad_track,), proposal_lineage_hash=""))
    with pytest.raises(QualificationError, match="MOTION_V2_CONTROL_UNKNOWN"):
        qualify_control_motion_v1(bad, rig=rig, mechanics=mechanics)


def test_motion_rejects_non_unit_quaternion_instead_of_repairing_it():
    rig = _rig()
    mechanics = _mechanics(rig)
    proposal = _proposal(rig, mechanics)
    keys = list(proposal.tracks[0].keys)
    keys[0] = replace(keys[0], rotation_quat_wxyz=(2.0, 0.0, 0.0, 0.0))
    bad_track = replace(proposal.tracks[0], keys=tuple(keys))
    bad = seal_control_motion_proposal_v1(replace(proposal, tracks=(bad_track,), proposal_lineage_hash=""))
    with pytest.raises(QualificationError, match="MOTION_V2_ROTATION_NOT_UNIT"):
        qualify_control_motion_v1(bad, rig=rig, mechanics=mechanics)


@pytest.mark.parametrize("loop",[True,False])
def test_prepared_motion_matches_reference_at_keys_interiors_and_loop_boundaries(loop):
    from compiler.realsas_compiler_core.control_motion_runtime_v2 import prepare_control_motion_v2
    rig=_rig();mechanics=_mechanics(rig)
    p=_proposal(rig,mechanics)
    rng=np.random.default_rng(441)
    times=np.r_[0.,np.sort(rng.uniform(.001,.999,1022)),1.]
    keys=[]
    for t in times:
        q=rng.normal(size=4);q/=np.linalg.norm(q)
        keys.append(ControlMotionKeyProposalIRV1(float(t),
            translation=tuple(rng.normal(size=3)),
            rotation_quat_wxyz=tuple(q),scale=tuple(rng.uniform(.5,2.,size=3))))
    p=seal_control_motion_proposal_v1(replace(p,loop=loop,
        tracks=(replace(p.tracks[0],keys=tuple(keys)),)))
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(p,rig=rig,mechanics=mechanics))
    prepared=prepare_control_motion_v2(motion,rig=rig,mechanics=mechanics)
    probes=[-2.1,-.1,0.,1.,1.1,2.,*times[::13],*rng.uniform(-.5,1.5,100)]
    for t in probes:
        ref=sample_control_transforms_v2(motion,rig=rig,mechanics=mechanics,time_seconds=t)
        got=sample_control_transforms_v2(motion,rig=rig,mechanics=mechanics,time_seconds=t,prepared=prepared)
        assert got==ref
    with pytest.raises(QualificationError,match="PREPARED_PARENT_OR_CLIP_DRIFT"):
        sample_control_transforms_v2(replace(motion),rig=rig,mechanics=mechanics,
            time_seconds=.5,prepared=prepared)


def test_prepared_motion_rejects_rehashed_unordered_keys_and_handles_rest_hold():
    from compiler.realsas_compiler_core.control_motion_runtime_v2 import prepare_control_motion_v2
    from compiler.realsas_compiler_core.canonical_motion_ir_v2 import canonical_motion_lineage_hash_v2
    rig=_rig();mechanics=_mechanics(rig)
    p=_proposal(rig,mechanics)
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(p,rig=rig,mechanics=mechanics))
    track=motion.control_tracks[0]
    wrong=replace(motion,control_tracks=(replace(track,keys=tuple(reversed(track.keys))),))
    wrong=replace(wrong,motion_lineage_hash=canonical_motion_lineage_hash_v2(wrong))
    with pytest.raises(QualificationError,match="KEY_ORDER_DRIFT"):
        prepare_control_motion_v2(wrong,rig=rig,mechanics=mechanics)
    rest=seal_control_motion_proposal_v1(replace(p,tracks=()))
    rest=mint_canonical_motion_v2(qualify_control_motion_v1(rest,rig=rig,mechanics=mechanics))
    prepared=prepare_control_motion_v2(rest,rig=rig,mechanics=mechanics)
    assert sample_control_transforms_v2(rest,rig=rig,mechanics=mechanics,
        time_seconds=.5,prepared=prepared)==()


def test_canonical_crossfade_derives_editable_clip_and_replays_actual_pose():
    from compiler.realsas_compiler_core.motion_canonical_crossfade_v1 import POLICY,compile_control_crossfade_v1
    from scipy.spatial.transform import Rotation
    rig=_rig();mechanics=_mechanics(rig)
    p=_proposal(rig,mechanics)
    def constant(name,translation,rotation):
        return mint_canonical_motion_v2(qualify_control_motion_v1(
            seal_control_motion_proposal_v1(replace(p,proposal_clip_id=name,
                tracks=(replace(p.tracks[0],keys=tuple(
                    ControlMotionKeyProposalIRV1(t,translation=translation,
                        rotation_quat_wxyz=rotation) for t in (0.,1.))),))),
            rig=rig,mechanics=mechanics))
    left=constant("idle",(0.,0.,0.),(1.,0.,0.,0.))
    right=constant("step",(2.,0.,0.),(np.cos(.2),0.,0.,np.sin(.2)))
    req=dict(policy=POLICY,clip_id="transition",display_name="Transition",
        left_start_seconds=0.,right_start_seconds=0.,duration_seconds=1.,
        sample_times_seconds=[i/16. for i in range(17)],
        position_tolerance=.01,rotation_matrix_tolerance=.01)
    proposal,clip=compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,request=req)
    report=proposal.metadata["crossfade_report"]
    assert report["left_motion_lineage_hash"]==left.motion_lineage_hash
    assert report["right_motion_lineage_hash"]==right.motion_lineage_hash
    assert report["replay_probe_count"]==33
    assert report["continuous_time_equivalence_proven"] is False
    assert report["contact_preservation_proven"] is False
    assert clip.loop is False and len(clip.control_tracks)==1
    assert clip.source_proposal_hash==proposal.proposal_lineage_hash
    for t,x,angle in ((0.,0.,0.),(.5,1.,.2),(1.,2.,.4)):
        j=solve_motion_pose_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t).joints[0]
        np.testing.assert_allclose(j.solved_P,[x,0.,0.],atol=1e-9)
        np.testing.assert_allclose(j.rotation_basis,Rotation.from_rotvec([0.,0.,angle]).as_matrix(),atol=1e-9)
    assert compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,request=req)==(proposal,clip)
    with pytest.raises(QualificationError,match="SAMPLED_BLEND_REPLAY_TOLERANCE"):
        compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,
            request={**req,"sample_times_seconds":[0.,.25,1.],"position_tolerance":1e-6})
    with pytest.raises(QualificationError,match="WINDOW_OR_TOLERANCE_DOMAIN"):
        compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,
            request={**req,"right_start_seconds":.1})
    with pytest.raises(QualificationError,match="PARENT_OR_CLIP_DRIFT"):
        compile_control_crossfade_v1(left,replace(right,motion_lineage_hash="0"*64),
            rig=rig,mechanics=mechanics,request=req)


def test_crossfade_root_alignment_preserves_incoming_displacement_and_bounds_offset():
    from compiler.realsas_compiler_core.motion_canonical_crossfade_v1 import POLICY,compile_control_crossfade_v1
    rig=_rig();mechanics=_mechanics(rig)
    p=_proposal(rig,mechanics)
    def motion(name,offset):
        q=seal_control_motion_proposal_v1(replace(p,proposal_clip_id=name,
            tracks=(replace(p.tracks[0],keys=tuple(replace(k,
                translation=(k.translation[0]+offset,0.,0.)) for k in p.tracks[0].keys)),)))
        return mint_canonical_motion_v2(qualify_control_motion_v1(q,rig=rig,mechanics=mechanics))
    left=motion("outgoing",10.);right=motion("incoming",0.)
    req=dict(policy=POLICY,clip_id="aligned-transition",display_name="Aligned transition",
        left_start_seconds=0.,right_start_seconds=0.,duration_seconds=1.,
        sample_times_seconds=[0.,.25,.5,.75,1.],position_tolerance=1e-7,
        rotation_matrix_tolerance=1e-7,
        root_alignment={"policy":"MATCH_ENTRY_ROOT_TRANSLATION_V1",
            "root_control_id":"C0","maximum_offset":11.})
    proposal,clip=compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,request=req)
    receipt=proposal.metadata["crossfade_report"]
    assert receipt["root_alignment_performed"] is True
    alignment=receipt["root_alignment_report"]
    assert alignment["translation_offset"]==[10.,0.,0.]
    assert alignment["entry_root_position_error"]<1e-8
    assert alignment["maximum_sampled_rigid_translation_drift"]<1e-8
    assert alignment["root_orientation_alignment_performed"] is False
    for t in (0.,.125,.5,.875,1.):
        pose=solve_motion_pose_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t)
        np.testing.assert_allclose(pose.joints[0].solved_P,[10.+2.*t,0.,0.],atol=1e-8)
    assert right.control_tracks[0].keys[0].translation==(0.,0.,0.)
    with pytest.raises(QualificationError,match="ROOT_ALIGNMENT_OFFSET_BOUND"):
        compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,
            request={**req,"root_alignment":{**req["root_alignment"],"maximum_offset":1.}})


def test_crossfade_rigid_alignment_rotates_incoming_path_and_matches_root_orientation():
    from compiler.realsas_compiler_core.motion_canonical_crossfade_v1 import POLICY,compile_control_crossfade_v1
    from scipy.spatial.transform import Rotation
    rig=_rig();mechanics=_mechanics(rig)
    p=_proposal(rig,mechanics)
    def motion(name,points,q):
        clip=seal_control_motion_proposal_v1(replace(p,proposal_clip_id=name,
            tracks=(replace(p.tracks[0],keys=tuple(ControlMotionKeyProposalIRV1(t,
                translation=x,rotation_quat_wxyz=q) for t,x in zip((0.,1.),points))),)))
        return mint_canonical_motion_v2(qualify_control_motion_v1(clip,rig=rig,mechanics=mechanics))
    q=(float(np.sqrt(.5)),0.,0.,float(np.sqrt(.5)))
    left=motion("outgoing",((10.,0.,0.),(10.,2.,0.)),q)
    right=motion("incoming",((3.,0.,0.),(5.,0.,0.)),(1.,0.,0.,0.))
    req=dict(policy=POLICY,clip_id="rigid-transition",display_name="Rigid transition",
        left_start_seconds=0.,right_start_seconds=0.,duration_seconds=1.,
        sample_times_seconds=[0.,.25,.5,.75,1.],position_tolerance=1e-7,
        rotation_matrix_tolerance=1e-7,
        root_alignment={"policy":"MATCH_ENTRY_ROOT_RIGID_V1",
            "root_control_id":"C0","maximum_offset":8.,"maximum_rotation_rad":2.})
    proposal,clip=compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,request=req)
    report=proposal.metadata["crossfade_report"]["root_alignment_report"]
    assert report["root_orientation_alignment_performed"] is True
    assert report["rotation_angle_rad"]==pytest.approx(np.pi/2.)
    assert report["maximum_sampled_rigid_transform_position_drift"]<1e-8
    for t in (0.,.125,.5,.875,1.):
        j=solve_motion_pose_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t).joints[0]
        np.testing.assert_allclose(j.solved_P,[10.,2.*t,0.],atol=1e-8)
        np.testing.assert_allclose(j.rotation_basis,Rotation.from_euler("z",90,degrees=True).as_matrix(),atol=1e-8)
    with pytest.raises(QualificationError,match="ROOT_ALIGNMENT_ROTATION_BOUND"):
        compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,
            request={**req,"root_alignment":{**req["root_alignment"],"maximum_rotation_rad":.1}})


def test_crossfade_explicit_contact_correction_preserves_entry_and_exit():
    from compiler.realsas_compiler_core.motion_canonical_crossfade_v1 import POLICY,compile_control_crossfade_v1
    from compiler.realsas_compiler_core.motion_contact_root_correction_v1 import POLICY as CONTACT
    rig=_rig();mechanics=_mechanics(rig)
    p=_proposal(rig,mechanics)
    keys=tuple(ControlMotionKeyProposalIRV1(t,translation=(x,0.,0.))
        for t,x in ((0.,0.),(.25,.1),(.5,.2),(.75,.1),(1.,0.)))
    p=seal_control_motion_proposal_v1(replace(p,loop=False,tracks=(replace(p.tracks[0],keys=keys),)))
    clip=mint_canonical_motion_v2(qualify_control_motion_v1(p,rig=rig,mechanics=mechanics))
    req=dict(policy=POLICY,clip_id="planted-transition",display_name="Planted transition",
        left_start_seconds=0.,right_start_seconds=0.,duration_seconds=1.,
        sample_times_seconds=[0.,.25,.5,.75,1.],position_tolerance=1e-7,
        rotation_matrix_tolerance=1e-7)
    baseline,raw=compile_control_crossfade_v1(clip,clip,rig=rig,mechanics=mechanics,request=req)
    assert solve_motion_pose_v2(raw,rig=rig,mechanics=mechanics,time_seconds=.5).joints[0].solved_P[0]==pytest.approx(.2)
    contact=dict(policy=CONTACT,root_control_id="C0",position_tolerance=1e-7,
        maximum_root_correction=.5,
        contacts=[dict(joint_id="J0",start_seconds=0.,end_seconds=1.,world_position=[0.,0.,0.])])
    proposal,corrected=compile_control_crossfade_v1(clip,clip,rig=rig,mechanics=mechanics,
        request={**req,"contact_correction":contact})
    receipt=proposal.metadata["contact_crossfade_report"]
    assert receipt["explicit_contact_sampled_pass"] is True
    assert receipt["continuous_contact_proven"] is False
    assert receipt["maximum_sampled_contact_error_after"]<=1e-7
    assert receipt["maximum_boundary_position_drift"]<=1e-7
    assert receipt["maximum_sampled_position_change_from_baseline"]==pytest.approx(.2)
    for t in (0.,.125,.5,.875,1.):
        pose=solve_motion_pose_v2(corrected,rig=rig,mechanics=mechanics,time_seconds=t)
        np.testing.assert_allclose(pose.joints[0].solved_P,[0.,0.,0.],atol=1e-9)
    with pytest.raises(QualificationError,match="CONTACT_TRANSITION_BOUNDARY_DRIFT"):
        compile_control_crossfade_v1(clip,clip,rig=rig,mechanics=mechanics,request={
            **req,"contact_correction":{**contact,"contacts":[{**contact["contacts"][0],
                "world_position":[.01,0.,0.]}]}})


def test_crossfade_phase_map_synchronizes_explicit_events_on_different_time_scales():
    from compiler.realsas_compiler_core.motion_canonical_crossfade_v1 import POLICY,compile_control_crossfade_v1
    rig=_rig();mechanics=_mechanics(rig)
    p=_proposal(rig,mechanics)
    def motion(name,distance):
        q=seal_control_motion_proposal_v1(replace(p,proposal_clip_id=name,loop=False,
            tracks=(replace(p.tracks[0],keys=tuple(ControlMotionKeyProposalIRV1(t,
                translation=(distance*t,0.,0.)) for t in (0.,1.))),)))
        return mint_canonical_motion_v2(qualify_control_motion_v1(q,rig=rig,mechanics=mechanics))
    left=motion("left",0.);right=motion("right",2.)
    anchors=[dict(event_id="entry",output_seconds=0.,left_seconds=0.,right_seconds=0.),
        dict(event_id="mid-step",output_seconds=.25,left_seconds=.25,right_seconds=.5),
        dict(event_id="exit",output_seconds=.5,left_seconds=.5,right_seconds=.75)]
    req=dict(policy=POLICY,clip_id="phase-transition",display_name="Phase transition",
        left_start_seconds=0.,right_start_seconds=0.,duration_seconds=.5,
        sample_times_seconds=[i/128. for i in range(65)],position_tolerance=.01,
        rotation_matrix_tolerance=1e-7,
        phase_map=dict(policy="EXPLICIT_PAIRED_PHASE_EVENTS_V1",anchors=anchors,
            minimum_rate=.5,maximum_rate=3.))
    proposal,clip=compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,request=req)
    report=proposal.metadata["crossfade_report"]["phase_map_report"]
    assert report["event_ids"]==["entry","mid-step","exit"]
    assert report["left_interval_rates"]==[1.,1.]
    assert report["right_interval_rates"]==[2.,1.]
    assert report["phase_semantics_inferred"] is False
    for t,x in ((0.,0.),(.25,.5),(.5,1.5)):
        pose=solve_motion_pose_v2(clip,rig=rig,mechanics=mechanics,time_seconds=t)
        np.testing.assert_allclose(pose.joints[0].solved_P,[x,0.,0.],atol=1e-9)
    with pytest.raises(QualificationError,match="PHASE_RATE_BOUND"):
        compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,request={
            **req,"phase_map":{**req["phase_map"],"maximum_rate":1.5}})
    with pytest.raises(QualificationError,match="PHASE_ANCHOR_DOMAIN"):
        compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,request={
            **req,"sample_times_seconds":[0.,.125,.375,.5]})
    with pytest.raises(QualificationError,match="PHASE_ANCHOR_DOMAIN"):
        compile_control_crossfade_v1(left,right,rig=rig,mechanics=mechanics,request={
            **req,"phase_map":{**req["phase_map"],"anchors":[anchors[0],
                {**anchors[1],"right_seconds":.8},anchors[2]]}})
