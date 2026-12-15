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


def test_procedural_walk_compiles_alternating_stance_swing_into_editable_controls(monkeypatch):
    from compiler.realsas_compiler_core.motion_procedural_walk_v1 import POLICY,compile_procedural_walk_v1
    rig=_rig()
    root=rig.joints[0];frame=rig.local_frames[0];control=rig.controls[0]
    js=[root];fs=[frame];cs=[control];legs=[]
    for name,x in (("L",-.2),("R",.2)):
        parent="J0";pc="C0";selected=[]
        for label,y,z in (("hip",0.,0.),("knee",-.45,.2),("foot",-.9,0.)):
            jid=name+":"+label;cid="C:"+jid;point=(x,y,z)
            js.append(CanonicalDeformJointIRV2(jid,point,parent,"PJ:"+jid))
            fs.append(CanonicalJointFrameIRV2(jid,frame.basis,("RX","RY","RZ")))
            cs.append(CanonicalRigControlIRV2(cid,"FK",(jid,),pc,point,"PC:"+jid))
            if label!="foot":selected.append(cid)
            parent=jid;pc=cid
        legs.append({"foot_joint_id":parent,"fk_control_ids":selected})
    rig=replace(rig,joints=tuple(js),local_frames=tuple(fs),controls=tuple(cs))
    mech=_mechanics(rig)
    seed=mint_canonical_motion_v2(qualify_control_motion_v1(_proposal(rig,mech),rig=rig,mechanics=mech))
    req=dict(policy=POLICY,clip_id="walk",display_name="Walk",root_control_id="C0",legs=legs,
        forward=[0.,0.,1.],up=[0.,1.,0.],stride_distance=.15,swing_height=.05,
        duration_seconds=1.,interval_count=32,position_tolerance=.005,maximum_rotation_correction_rad=1.5)
    proposal,motion=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request=req)
    receipt=proposal.metadata["procedural_walk_report"]
    assert motion.loop is False and motion.intent=="PROCEDURAL_WALK"
    assert receipt["maximum_sampled_foot_target_error"]<=.005
    assert receipt["maximum_sampled_segment_length_drift"]<1e-6
    assert receipt["dynamic_balance_proven"] is False
    # Force an anatomically planned crouch without changing the authored
    # world foot targets or weakening the final IK replay gate.
    planned,planned_clip=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request={
        **req,"root_height_plan":{"policy":"UNIFORM_ROOT_DROP_V1","maximum_drop":.15,"reach_margin":.09}})
    height=planned.metadata["procedural_walk_report"]["root_height_report"]
    assert height["uniform_root_drop"]>0.
    assert height["piecewise_linear_reach_envelope_pass"] is True
    assert height["seed_root_height_preserved"] is False
    knee_request={**req,"root_height_plan":{"policy":"UNIFORM_ROOT_DROP_V1",
        "maximum_drop":.15,"reach_margin":.09},
        "knee_plane_plan":{"policy":"FIXED_SEED_KNEE_PLANE_V1","maximum_key_rotation_step_rad":.6}}
    knee_proposal,knee_clip=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request=knee_request)
    knee_receipt=knee_proposal.metadata["procedural_walk_report"]["knee_plane_report"]
    assert knee_receipt["maximum_sampled_control_key_rotation_step_rad"]<=.6
    assert knee_receipt["maximum_sampled_combined_knee_and_foot_target_error"]<=.005
    assert len(knee_receipt["legs"])==2
    for t in (0.,.25,.5,.75,1.):
        pose={j.canonical_joint_id:j for j in solve_motion_pose_v2(knee_clip,
            rig=rig,mechanics=mech,time_seconds=t).joints}
        for side,(name,x) in enumerate((("L",-.2),("R",.2))):
            u=min(1.,max(0.,2.*t-side))
            np.testing.assert_allclose(pose[name+":foot"].solved_P,
                [x,-.9+.05*16*u*u*(1-u)*(1-u),.15*u*u*(3.-2*u)],atol=.005)
    with pytest.raises(QualificationError,match="KNEE_PLANE_ROTATION_STEP_BOUND"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request={
            **knee_request,"knee_plane_plan":{**knee_request["knee_plane_plan"],
                "maximum_key_rotation_step_rad":1e-5}})

    for t in (0.,.25,.5,.75,1.):
        actual={j.canonical_joint_id:j for j in solve_motion_pose_v2(planned_clip,rig=rig,mechanics=mech,time_seconds=t).joints}
        np.testing.assert_allclose(actual["J0"].solved_P,[0.,-height["uniform_root_drop"],.15*t],atol=1e-8)
        for side,(name,x) in enumerate((("L",-.2),("R",.2))):
            u=min(1.,max(0.,2.*t-side))
            np.testing.assert_allclose(actual[name+":foot"].solved_P,
                [x,-.9+.05*16*u*u*(1-u)*(1-u),.15*u*u*(3.-2*u)],atol=.005)
    with pytest.raises(QualificationError,match="WALK_REACH_DROP_INFEASIBLE"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request={
            **req,"root_height_plan":{"policy":"UNIFORM_ROOT_DROP_V1","maximum_drop":0.,"reach_margin":.09}})

    for t in (0.,.25,.5,.75,1.):
        p={j.canonical_joint_id:j for j in solve_motion_pose_v2(motion,rig=rig,mechanics=mech,time_seconds=t).joints}
        np.testing.assert_allclose(p["J0"].solved_P,[0.,0.,.15*t],atol=1e-8)
        for side,(name,x) in enumerate((("L",-.2),("R",.2))):
            u=min(1.,max(0.,2.*t-side))
            expected=[x,-.9+.05*16*u*u*(1-u)*(1-u),.15*u*u*(3.-2*u)]
            np.testing.assert_allclose(p[name+":foot"].solved_P,expected,atol=.005)
    with pytest.raises(QualificationError,match="CONTACT_TARGET_UNREACHABLE"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request={**req,"stride_distance":10.})
    with pytest.raises(QualificationError,match="LEG_DOMAIN|LEG_CONTROL_ANCESTRY"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request={
            **req,"legs":[legs[0],{**legs[1],"fk_control_ids":legs[0]["fk_control_ids"]}]})


    from compiler.realsas_compiler_core.motion_walk_foot_orientation_v1 import POLICY as FOOT_POLICY
    from scipy.spatial.transform import Rotation
    foot_plan={"policy":FOOT_POLICY,"foot_control_ids":["C:L:foot","C:R:foot"],
        "swing_pitch_rad":.2,"orientation_tolerance_rad":.04,
        "maximum_local_correction_rad":2.,"maximum_key_rotation_step_rad":.6}
    oriented,oriented_motion=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
        request={**knee_request,"foot_orientation_plan":foot_plan})
    foot_report=oriented.metadata["foot_orientation_report"]
    assert foot_report["maximum_orientation_error_rad"]<=.04
    assert foot_report["maximum_ankle_position_drift"]<1e-6
    assert foot_report["maximum_protected_pose_drift"]<1e-6
    assert foot_report["ground_clearance_proven"] is False
    assert foot_report["materialized_default_foot_control_tracks"]==["C:L:foot","C:R:foot"]
    for t in (0.,.25,.5,.75,1.):
        a={j.canonical_joint_id:j for j in solve_motion_pose_v2(knee_clip,
            rig=rig,mechanics=mech,time_seconds=t).joints}
        b={j.canonical_joint_id:j for j in solve_motion_pose_v2(oriented_motion,
            rig=rig,mechanics=mech,time_seconds=t).joints}
        for side,name in enumerate(("L","R")):
            foot=name+":foot"
            u=min(1.,max(0.,2.*t-side))
            expected=Rotation.from_rotvec([.2*16.*u*u*(1.-u)*(1.-u),0.,0.]).as_matrix()
            np.testing.assert_allclose(b[foot].rotation_basis,expected,atol=1e-7)
            np.testing.assert_allclose(b[foot].solved_P,a[foot].solved_P,atol=1e-8)
            np.testing.assert_allclose(b[name+":knee"].rotation_basis,a[name+":knee"].rotation_basis,atol=1e-8)
    with pytest.raises(QualificationError,match="FOOT_ORIENTATION_EXACT_UNLIMITED_ANKLE_CONTROL_REQUIRED"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request={**knee_request,
            "foot_orientation_plan":{**foot_plan,"foot_control_ids":["C:L:knee","C:R:foot"]}})
    with pytest.raises(QualificationError,match="FOOT_ORIENTATION_KEY_ROTATION_STEP_BOUND"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,request={**knee_request,
            "foot_orientation_plan":{**foot_plan,"maximum_key_rotation_step_rad":1e-6}})

    # Exercise the actual compiler, reach planner, knee solver and output
    # replay with a controlled deformation scoring oracle. Real LBS metric
    # evaluation is covered independently by test_motion_sampled_deformation_gate_v1.
    from compiler.realsas_compiler_core import motion_sampled_deformation_gate_v1 as gate_module
    from compiler.realsas_compiler_core.motion_procedural_walk_v1 import DEFORMATION_SEARCH_POLICY
    def controlled_gate(clip,*,mesh,rig,skin,mechanics,request):
        root=next(j for j in solve_motion_pose_v2(clip,rig=rig,mechanics=mechanics,time_seconds=0.).joints
            if j.canonical_joint_id=="J0")
        drop=-root.solved_P[1]
        if drop<.06:
            raise QualificationError("MOTION_DEFORMATION_SAMPLED_LIMIT:controlled")
        edge=abs(.11-drop)
        return {"maximum_edge_relative_change":edge,"maximum_frame_edge_p95":edge,
            "minimum_area_ratio":1.,"maximum_area_ratio":1.,"report_sha256":"a"*64}
    # Exercise the actual deformation consumer on a canonical-addressed
    # mixed-weight triangle before replacing it with a controlled oracle.
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import CanonicalSkinRowIRV2
    from tests.compiler.test_mechanics_xpbd_product_bridge_v1 import _editor_bundle
    fixture,_,_=_editor_bundle()
    vids=("DV0","DV1","DV2")
    points=((-0.2,-.2,.1),(-.12,-.4,.2),(-.28,-.5,.15))
    mesh=replace(fixture.mesh,mesh_lineage_hash=rig.mesh_lineage_hash,
        vertices=tuple(replace(fixture.mesh.vertices[0],canonical_mesh_vertex_id=v,
            source_candidate_vertex_id=v,P=p) for v,p in zip(vids,points)),
        faces=(vids,),edges=((vids[0],vids[1]),(vids[1],vids[2]),(vids[0],vids[2])))
    skin=replace(fixture.skin,mesh_lineage_hash=rig.mesh_lineage_hash,
        deform_structure_hash=rig.deform_structure_hash,skin_lineage_hash=mech.skin_lineage_hash,
        rows=tuple(CanonicalSkinRowIRV2(v,(("L:hip",1.-w),("L:knee",w)),v)
            for v,w in zip(vids,(.05,.1,.15))))
    # Two explicitly addressed, rigidly skinned sole triangles. This
    # exercises the real canonical LBS, rather than joint-center proxies.
    from compiler.realsas_compiler_core.motion_walk_ground_contact_v1 import (
        POLICY as GROUND_POLICY,evaluate_walk_ground_contact_v1)
    sole_ids=("LH","LT","LS","RH","RT","RS")
    sole_points=tuple((x+dx,-.95,z) for x in (-.2,.2)
        for dx,z in ((0.,-.04),(0.,.04),(.02,0.)))
    sole_mesh=replace(mesh,vertices=tuple(replace(fixture.mesh.vertices[0],
        canonical_mesh_vertex_id=v,source_candidate_vertex_id=v,P=p)
        for v,p in zip(sole_ids,sole_points)),
        faces=(sole_ids[:3],sole_ids[3:]),
        edges=tuple((sole_ids[i+a],sole_ids[i+b]) for i in (0,3) for a,b in ((0,1),(1,2),(0,2))))
    sole_skin=replace(skin,rows=tuple(CanonicalSkinRowIRV2(v,
        ((("L" if i<3 else "R")+":foot",1.),),v) for i,v in enumerate(sole_ids)))
    ground={"policy":GROUND_POLICY,"plane_offset":-.95,
        "feet":[{"heel_vertex_id":"LH","toe_vertex_id":"LT"},
                {"heel_vertex_id":"RH","toe_vertex_id":"RT"}],
        "maximum_penetration":.006,"maximum_stance_gap":.006,
        "maximum_stance_slip":.011,"minimum_mid_swing_clearance":.025}
    grounded,grounded_motion=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
        request={**knee_request,"foot_orientation_plan":foot_plan,"ground_contact_gate":ground},
        mesh=sole_mesh,skin=sole_skin)
    ground_report=grounded.metadata["procedural_walk_report"]["ground_contact_gate_report"]
    assert ground_report["maximum_mesh_penetration"]<=.006
    assert min(ground_report["mid_swing_clearance_by_foot"])>=.025
    assert ground_report["heel_to_toe_roll_proven"] is False
    def ground_check(req):
        return evaluate_walk_ground_contact_v1(grounded_motion,mesh=sole_mesh,rig=rig,
            skin=sole_skin,mechanics=mech,up=[0.,1.,0.],request=req)
    with pytest.raises(QualificationError,match="GROUND_SAMPLED_PENETRATION"):
        ground_check({**ground,"plane_offset":-.90})
    with pytest.raises(QualificationError,match="GROUND_MID_SWING_CLEARANCE"):
        ground_check({**ground,"minimum_mid_swing_clearance":.2})
    with pytest.raises(QualificationError,match="GROUND_SOLE_ADDRESS_DOMAIN"):
        ground_check({**ground,"feet":[ground["feet"][0],ground["feet"][0]]})

    actual_request={**knee_request,"foot_orientation_plan":foot_plan,"deformation_gate":{
        "policy":gate_module.POLICY,"maximum_edge_relative_change":10.,
        "maximum_frame_edge_p95":10.,"minimum_area_ratio":.001,"maximum_area_ratio":10.},
        "deformation_optimization":{"policy":DEFORMATION_SEARCH_POLICY,
            "minimum_drop_candidates":[0.,.08]}}
    actual_proposal,actual_motion=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
        request=actual_request,mesh=mesh,skin=skin)
    actual_selection=actual_proposal.metadata["deformation_optimization_report"]
    passed=[r for r in actual_selection["candidate_evidence"] if r["status"]=="PASS"]
    assert len(passed)==2
    assert actual_selection["selected_minimum_drop"]==min(passed,key=lambda r:r["score"])["minimum_drop"]
    actual_gate=gate_module.evaluate_motion_deformation_v1(actual_motion,mesh=mesh,rig=rig,
        skin=skin,mechanics=mech,request=actual_request["deformation_gate"])
    assert actual_gate["maximum_edge_relative_change"]==pytest.approx(min(passed,key=lambda r:r["score"])["score"][0])

    from compiler.realsas_compiler_core.walk_adaptive_root_height_v1 import POLICY as ADAPTIVE_POLICY
    adaptive_height={"policy":ADAPTIVE_POLICY,"maximum_drop":.15,"reach_margin":.09,
        "maximum_vertical_speed":.5,"maximum_key_acceleration":5.}
    adaptive,adaptive_motion=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
        request={**knee_request,"root_height_plan":adaptive_height,"foot_orientation_plan":foot_plan,
            "ground_contact_gate":ground,"deformation_gate":actual_request["deformation_gate"]},
        mesh=sole_mesh,skin=sole_skin)
    adaptive_report=adaptive.metadata["procedural_walk_report"]
    height_path=adaptive_report["root_height_report"]
    drops=np.asarray(height_path["root_drop_by_key"])
    assert np.ptp(drops)>1e-4
    assert height_path["maximum_actual_drop"]<=height["uniform_root_drop"]+1e-8
    assert height_path["maximum_vertical_speed"]<=.5+1e-8
    assert height_path["maximum_key_acceleration"]<=5.+1e-8
    assert adaptive_report["ground_contact_gate_report"]["maximum_mesh_penetration"]<=.006
    assert adaptive_report["deformation_gate_report"]["status"]=="PASS_EXPLICIT_SAMPLED_DEFORMATION_LIMITS"
    for t in (0.,.125,.25,.5,.75,.875,1.):
        p={j.canonical_joint_id:j for j in solve_motion_pose_v2(adaptive_motion,
            rig=rig,mechanics=mech,time_seconds=t).joints}
        np.testing.assert_allclose(p["J0"].solved_P,
            [0.,-np.interp(t,height_path["sample_times_seconds"],drops),.15*t],atol=1e-8)
        for side,(name,x) in enumerate((("L",-.2),("R",.2))):
            u=min(1.,max(0.,2.*t-side))
            np.testing.assert_allclose(p[name+":foot"].solved_P,
                [x,-.9+.05*16*u*u*(1-u)*(1-u),.15*u*u*(3.-2*u)],atol=.005)
    from compiler.realsas_compiler_core.walk_sole_roll_v1 import POLICY as ROLL_POLICY
    roll={"policy":ROLL_POLICY,"toe_off_rad":.12,"heel_strike_rad":.12,"maximum_pivot_error":.008}
    roll_request={**knee_request,"root_height_plan":adaptive_height,
        "foot_orientation_plan":{**foot_plan,"swing_pitch_rad":0.},
        "ground_contact_gate":ground,"sole_roll_plan":roll,
        "deformation_gate":actual_request["deformation_gate"]}
    rolled,rolled_motion=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
        request=roll_request,mesh=sole_mesh,skin=sole_skin)
    rolled_report=rolled.metadata["procedural_walk_report"]
    assert rolled_report["ground_contact_gate_report"]["sampled_sole_pivot_pass"]
    assert max(rolled_report["ground_contact_gate_report"]["maximum_sole_pivot_error_by_foot"])<=.008
    assert rolled_report["ground_contact_gate_report"]["maximum_mesh_penetration"]<=.006
    assert rolled_report["foot_orientation_report"]["orientation_profile"]=="EXPLICIT_SOLE_PIVOT_ROLL"
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import deform_mesh_lbs_v1
    for side,name in enumerate(("L","R")):
        for phase,angle,pivot_idx in ((.25,.12,1),(.75,-.12,0)):
            t=(side+phase)/2.
            pose=solve_motion_pose_v2(rolled_motion,rig=rig,mechanics=mech,time_seconds=t)
            b={j.canonical_joint_id:j for j in pose.joints}
            np.testing.assert_allclose(b[name+":foot"].rotation_basis,
                Rotation.from_rotvec([angle,0.,0.]).as_matrix(),atol=1e-7)
            vertex_idx=side*3+pivot_idx
            expected=np.array(sole_points[vertex_idx])+([0.,0.,.15] if phase==.75 else [0.,0.,0.])
            deformed=deform_mesh_lbs_v1(sole_mesh,rig,sole_skin,pose)
            np.testing.assert_allclose(deformed.positions[vertex_idx],expected,atol=.008)
    bad_skin=replace(sole_skin,rows=(replace(sole_skin.rows[0],
        influences=(("L:foot",.5),("L:knee",.5))),*sole_skin.rows[1:]))
    with pytest.raises(QualificationError,match="SOLE_ROLL_RIGID_FOOT_WEIGHT_REQUIRED"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
            request=roll_request,mesh=sole_mesh,skin=bad_skin)
    with pytest.raises(QualificationError,match="SOLE_ROLL_PITCH_CONFLICT"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
            request={**roll_request,"foot_orientation_plan":foot_plan},mesh=sole_mesh,skin=sole_skin)

    # Add an actual torso and arm subtree, including unedited elbow
    # descendants. The existing sole roll and skin courts still execute.
    from compiler.realsas_compiler_core.motion_walk_upper_body_v1 import POLICY as UPPER_POLICY
    upper_joints=[];upper_frames=[];upper_controls=[]
    for jid,parent,point in (("spine","J0",(0.,.25,0.)),
        ("L:shoulder","spine",(-.25,.5,0.)),("R:shoulder","spine",(.25,.5,0.)),
        ("L:elbow","L:shoulder",(-.25,.25,0.)),("R:elbow","R:shoulder",(.25,.25,0.))):
        cid="C:"+jid;pc="C0" if parent=="J0" else "C:"+parent
        upper_joints.append(CanonicalDeformJointIRV2(jid,point,parent,"PJ:"+jid))
        upper_frames.append(CanonicalJointFrameIRV2(jid,frame.basis,("RX","RY","RZ")))
        upper_controls.append(CanonicalRigControlIRV2(cid,"FK",(jid,),pc,point,"PC:"+jid))
    upper_rig=replace(rig,joints=rig.joints+tuple(upper_joints),
        local_frames=rig.local_frames+tuple(upper_frames),controls=rig.controls+tuple(upper_controls))
    upper_mech=_mechanics(upper_rig)
    upper_seed=mint_canonical_motion_v2(qualify_control_motion_v1(_proposal(upper_rig,upper_mech),
        rig=upper_rig,mechanics=upper_mech))
    upper_vids=("UV0","UV1","UV2")
    upper_points=((-0.1,.35,.02),(-.22,.45,.04),(-.27,.32,.06))
    upper_mesh=replace(sole_mesh,vertices=sole_mesh.vertices+tuple(replace(fixture.mesh.vertices[0],
        canonical_mesh_vertex_id=v,source_candidate_vertex_id=v,P=p)
        for v,p in zip(upper_vids,upper_points)),faces=sole_mesh.faces+(upper_vids,),
        edges=sole_mesh.edges+((upper_vids[0],upper_vids[1]),(upper_vids[1],upper_vids[2]),(upper_vids[0],upper_vids[2])))
    upper_skin=replace(sole_skin,rows=sole_skin.rows+tuple(CanonicalSkinRowIRV2(v,
        (("spine",1.-w),("L:shoulder",w)),v) for v,w in zip(upper_vids,(.1,.5,.8))))
    upper_plan={"policy":UPPER_POLICY,"torso_control_id":"C:spine",
        "arm_control_ids":["C:L:shoulder","C:R:shoulder"],"torso_yaw_rad":.15,"arm_swing_rad":.3,
        "maximum_key_rotation_step_rad":.2,"maximum_profile_error_rad":.01}
    lower_only,lower_clip=compile_procedural_walk_v1(upper_seed,rig=upper_rig,mechanics=upper_mech,
        request=roll_request,mesh=upper_mesh,skin=upper_skin)
    upper,upper_clip=compile_procedural_walk_v1(upper_seed,rig=upper_rig,mechanics=upper_mech,
        request={**roll_request,"upper_body_plan":upper_plan},mesh=upper_mesh,skin=upper_skin)
    upper_report=upper.metadata["procedural_walk_report"]
    counter=upper_report["upper_body_counter_motion_report"]
    assert counter["materialized_default_control_tracks"]==["C:spine","C:L:shoulder","C:R:shoulder"]
    assert counter["maximum_protected_position_drift"]<=1e-6
    assert counter["maximum_protected_rotation_drift"]<=1e-6
    assert counter["maximum_segment_length_drift"]<=1e-6
    assert counter["maximum_sampled_profile_error_rad"]<=.01
    assert upper_report["ground_contact_gate_report"]["sampled_sole_pivot_pass"]
    assert upper_report["deformation_gate_report"]["status"]=="PASS_EXPLICIT_SAMPLED_DEFORMATION_LIMITS"
    for t in (0.,.125,.25,.5,.75,1.):
        before=solve_motion_pose_v2(lower_clip,rig=upper_rig,mechanics=upper_mech,time_seconds=t)
        after=solve_motion_pose_v2(upper_clip,rig=upper_rig,mechanics=upper_mech,time_seconds=t)
        a={j.canonical_joint_id:j for j in before.joints};b={j.canonical_joint_id:j for j in after.joints}
        phase=np.sin(2.*np.pi*t)
        for jid in counter["protected_joint_ids"]:
            np.testing.assert_allclose(b[jid].solved_P,a[jid].solved_P,atol=1e-8)
            np.testing.assert_allclose(b[jid].rotation_basis,a[jid].rotation_basis,atol=1e-8)
        for jid,parent,axis in (("spine","J0",[0.,-.15,0.]),
            ("L:shoulder","spine",[.3,0.,0.]),("R:shoulder","spine",[-.3,0.,0.])):
            local=np.asarray(b[parent].rotation_basis).T@np.asarray(b[jid].rotation_basis)
            np.testing.assert_allclose(local,Rotation.from_rotvec(np.asarray(axis)*phase).as_matrix(),atol=1e-8)
        if t==.25:
            assert np.linalg.norm(np.asarray(b["L:elbow"].solved_P)-a["L:elbow"].solved_P)>.01
            p0=np.asarray(deform_mesh_lbs_v1(upper_mesh,upper_rig,upper_skin,before).positions)
            p1=np.asarray(deform_mesh_lbs_v1(upper_mesh,upper_rig,upper_skin,after).positions)
            np.testing.assert_allclose(p0[:6],p1[:6],atol=1e-8)
            assert np.max(np.linalg.norm(p0[6:]-p1[6:],axis=1))>.01
    with pytest.raises(QualificationError,match="UPPER_BODY_ARM_FOOT_SIDE_ORDER_DOMAIN"):
        compile_procedural_walk_v1(upper_seed,rig=upper_rig,mechanics=upper_mech,
            request={**roll_request,"upper_body_plan":{**upper_plan,"arm_control_ids":list(reversed(upper_plan["arm_control_ids"]))}},
            mesh=upper_mesh,skin=upper_skin)
    with pytest.raises(QualificationError,match="UPPER_BODY_KEY_ROTATION_STEP_BOUND"):
        compile_procedural_walk_v1(upper_seed,rig=upper_rig,mechanics=upper_mech,
            request={**roll_request,"upper_body_plan":{**upper_plan,"maximum_key_rotation_step_rad":1e-6}},
            mesh=upper_mesh,skin=upper_skin)

    adapt_selected,_=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
        request={**actual_request,"root_height_plan":adaptive_height},mesh=mesh,skin=skin)
    selection=adapt_selected.metadata["deformation_optimization_report"]
    assert selection["root_height_policy"]==ADAPTIVE_POLICY
    assert selection["actual_drop_metric"]=="MAXIMUM_KEY_DROP"
    assert selection["selected_actual_drop"]==pytest.approx(
        adapt_selected.metadata["procedural_walk_report"]["root_height_report"]["maximum_actual_drop"])

    monkeypatch.setattr(gate_module,"evaluate_motion_deformation_v1",controlled_gate)
    search={**knee_request,"deformation_gate":{"policy":gate_module.POLICY},
        "deformation_optimization":{"policy":DEFORMATION_SEARCH_POLICY,
            "minimum_drop_candidates":[0.,.08,.11]}}
    optimized,optimized_clip=compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,
        request=search,mesh=object(),skin=object())
    selection=optimized.metadata["deformation_optimization_report"]
    assert selection["selected_minimum_drop"]==.11
    assert selection["selected_actual_drop"]==pytest.approx(.11)
    assert [r["status"] for r in selection["candidate_evidence"]]==["REJECTED","PASS","PASS"]
    assert selection["global_optimum_proven"] is False
    for t in (0.,.25,.5,.75,1.):
        pose={j.canonical_joint_id:j for j in solve_motion_pose_v2(optimized_clip,
            rig=rig,mechanics=mech,time_seconds=t).joints}
        for side,(name,x) in enumerate((("L",-.2),("R",.2))):
            u=min(1.,max(0.,2.*t-side))
            np.testing.assert_allclose(pose[name+":foot"].solved_P,
                [x,-.9+.05*16*u*u*(1-u)*(1-u),.15*u*u*(3.-2*u)],atol=.005)
    with pytest.raises(QualificationError,match="DEFORMATION_SEARCH_CANDIDATE_DOMAIN"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,mesh=object(),skin=object(),
            request={**search,"deformation_optimization":{**search["deformation_optimization"],
                "minimum_drop_candidates":[0.,.08,.08]}})
    def reject_all(*args,**kwargs):
        raise QualificationError("MOTION_DEFORMATION_SAMPLED_LIMIT:controlled")
    monkeypatch.setattr(gate_module,"evaluate_motion_deformation_v1",reject_all)
    with pytest.raises(QualificationError,match="DEFORMATION_SEARCH_NO_ADMISSIBLE_CANDIDATE"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,mesh=object(),skin=object(),
            request={**search,"deformation_optimization":{**search["deformation_optimization"],
                "minimum_drop_candidates":[0.,.08]}})
    def reject_lineage(*args,**kwargs):
        raise QualificationError("MOTION_DEFORMATION_PARENT_DRIFT")
    monkeypatch.setattr(gate_module,"evaluate_motion_deformation_v1",reject_lineage)
    with pytest.raises(QualificationError,match="MOTION_DEFORMATION_PARENT_DRIFT"):
        compile_procedural_walk_v1(seed,rig=rig,mechanics=mech,mesh=object(),skin=object(),request=search)


def test_uniform_root_drop_rejects_hidden_lower_reach_violation_between_keys():
    from compiler.realsas_compiler_core.walk_reach_envelope_v1 import plan_uniform_root_drop_v1
    hips=np.array([[[-.8,.1,0.],[.8,.1,0.]]]*2)
    feet=np.zeros_like(hips)
    with pytest.raises(ValueError,match="WALK_REACH_ANNULUS_INFEASIBLE"):
        plan_uniform_root_drop_v1(hips,feet,[[.8,.2],[.8,.2]],[0.,1.,0.],
            maximum_drop=.1,reach_margin=0.)


def test_fixed_seed_knee_plane_retains_segment_lengths_through_near_extension():
    from compiler.realsas_compiler_core.walk_reach_envelope_v1 import plan_fixed_seed_knee_targets_v1
    seed=np.array([[0.,1.,0.],[0.,.5,.05],[0.,0.,0.]])
    hips=np.array([[0.,.97,t] for t in np.linspace(-.12,.12,33)])
    feet=np.zeros_like(hips)
    knees,evidence=plan_fixed_seed_knee_targets_v1(seed,hips,feet,[0.,0.,1.])
    L1,L2=np.linalg.norm(np.diff(seed,axis=0),axis=1)
    np.testing.assert_allclose(np.linalg.norm(knees-hips,axis=1),L1,rtol=0.,atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(feet-knees,axis=1),L2,rtol=0.,atol=1e-12)
    assert evidence["forward_fallback"] is False
    assert np.max(np.linalg.norm(np.diff(knees,axis=0),axis=1))<.02
    with pytest.raises(ValueError,match="TARGET_SINGULAR_OR_UNREACHABLE"):
        plan_fixed_seed_knee_targets_v1(seed,hips+np.array([0.,2.,0.]),feet,[0.,0.,1.])


def test_uniform_root_drop_floor_keeps_original_reach_margin_and_limits():
    from compiler.realsas_compiler_core.walk_reach_envelope_v1 import plan_uniform_root_drop_v1
    hips=np.array([[[0.,.9,0.],[0.,.9,.1]]]*2)
    feet=np.zeros_like(hips)
    base=plan_uniform_root_drop_v1(hips,feet,[[.5,.5],[.5,.5]],[0.,1.,0.],
        maximum_drop=.2,reach_margin=.05)
    deeper=plan_uniform_root_drop_v1(hips,feet,[[.5,.5],[.5,.5]],[0.,1.,0.],
        maximum_drop=.2,reach_margin=.05,minimum_drop=.1)
    assert base["uniform_root_drop"]==0.
    assert deeper["uniform_root_drop"]==pytest.approx(.1)
    assert deeper["upper_reach"]==base["upper_reach"]
    assert deeper["lower_reach"]==base["lower_reach"]
    with pytest.raises(ValueError,match="WALK_REACH_DOMAIN"):
        plan_uniform_root_drop_v1(hips,feet,[[.5,.5],[.5,.5]],[0.,1.,0.],
            maximum_drop=.2,reach_margin=.05,minimum_drop=.3)


def test_adaptive_root_drop_reach_and_temporal_bounds():
    from compiler.realsas_compiler_core.walk_adaptive_root_height_v1 import plan_adaptive_root_drop_v1
    hips=np.array([[[0.,.9,0.],[0.,1.1,0.],[0.,.9,0.]]]*2)
    feet=np.zeros_like(hips)
    config=dict(times=[0.,.5,1.],maximum_drop=.3,reach_margin=.05,
        maximum_vertical_speed=.5,maximum_key_acceleration=2.)
    result=plan_adaptive_root_drop_v1(hips,feet,[[.5,.5]]*2,[0.,1.,0.],**config)
    np.testing.assert_allclose(result["root_drop_by_key"],[0.,.15,0.],atol=1e-8)
    assert result["piecewise_linear_reach_envelope_pass"]
    assert result["continuous_acceleration_or_balance_proven"] is False
    slower=plan_adaptive_root_drop_v1(hips,feet,[[.5,.5]]*2,[0.,1.,0.],
        **{**config,"maximum_vertical_speed":.1})
    np.testing.assert_allclose(slower["root_drop_by_key"],[.10,.15,.10],atol=1e-8)
    accel=plan_adaptive_root_drop_v1(hips,feet,[[.5,.5]]*2,[0.,1.,0.],
        **{**config,"maximum_key_acceleration":.2})
    assert accel["maximum_key_acceleration"]<=.2+1e-8
    # The LP may have several equally optimal endpoint distributions.
    assert sum(accel["root_drop_by_key"])==pytest.approx(.40)
    with pytest.raises(ValueError,match="TRAJECTORY_INFEASIBLE"):
        steep=np.array([[[0.,1.3,0.],[0.,.7,0.],[0.,.7,0.]]]*2)
        plan_adaptive_root_drop_v1(steep,np.zeros_like(steep),[[.8,.2]]*2,[0.,1.,0.],
            **{**config,"maximum_drop":.5,"maximum_vertical_speed":.01,"reach_margin":0.})
    with pytest.raises(ValueError,match="ANNULUS_INFEASIBLE"):
        crossing=np.array([[[-.8,.1,0.],[.8,.1,0.],[.8,.1,0.]]]*2)
        plan_adaptive_root_drop_v1(crossing,np.zeros_like(crossing),[[.8,.2]]*2,[0.,1.,0.],
            **{**config,"maximum_drop":.05,"reach_margin":0.})


def test_surface_relation_retarget_refines_actual_lbs_across_different_geometry():
    from scipy.spatial.transform import Rotation
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import CanonicalSkinRowIRV2
    from compiler.realsas_compiler_core.motion_surface_relation_retarget_v1 import (
        POLICY,measure_source_surface_relations_v1,refine_surface_relation_motion_v1)
    from tests.compiler.test_mechanics_xpbd_product_bridge_v1 import _editor_bundle
    fixture,_,_=_editor_bundle()
    times=[0.,.25,.5,.75,1.]
    def make_subject(prefix,length,angles):
        rig=_rig();frame=rig.local_frames[0]
        joints=list(rig.joints);frames=list(rig.local_frames);controls=list(rig.controls)
        for jid,parent,p in (("shoulder","J0",(0.,.2,0.)),
                ("elbow","shoulder",(length*.5,.2,0.)),
                ("foot","J0",(0.,-.5,0.))):
            cid="C:"+jid;pc="C0" if parent=="J0" else "C:"+parent
            joints.append(CanonicalDeformJointIRV2(jid,p,parent,"PJ:"+jid))
            frames.append(CanonicalJointFrameIRV2(jid,frame.basis,("RX","RY","RZ")))
            controls.append(CanonicalRigControlIRV2(cid,"FK",(jid,),pc,p,"PC:"+jid))
        rig=replace(rig,joints=tuple(joints),local_frames=tuple(frames),controls=tuple(controls))
        mech=_mechanics(rig)
        ids=(prefix+"A",prefix+"B",prefix+"C")
        pts=((0.,.2,0.),(length,.2,0.),(0.,-.5,0.))
        mesh=replace(fixture.mesh,mesh_lineage_hash=rig.mesh_lineage_hash,
            vertices=tuple(replace(fixture.mesh.vertices[0],canonical_mesh_vertex_id=v,
                source_candidate_vertex_id=v,P=p) for v,p in zip(ids,pts)),faces=(ids,),edges=())
        skin=replace(fixture.skin,mesh_lineage_hash=rig.mesh_lineage_hash,
            deform_structure_hash=rig.deform_structure_hash,skin_lineage_hash=mech.skin_lineage_hash,
            rows=(CanonicalSkinRowIRV2(ids[0],(("J0",1.),),ids[0]),
                CanonicalSkinRowIRV2(ids[1],(("shoulder",.4),("elbow",.6)),ids[1]),
                CanonicalSkinRowIRV2(ids[2],(("foot",1.),),ids[2])))
        base=_proposal(rig,mech)
        root=replace(base.tracks[0],keys=tuple(ControlMotionKeyProposalIRV1(t) for t in times))
        tracks=(root,)
        if angles is not None:
            keys=[]
            for t,angle in zip(times,angles):
                q=Rotation.from_rotvec([0.,0.,angle]).as_quat()
                keys.append(ControlMotionKeyProposalIRV1(t,rotation_quat_wxyz=(q[3],*q[:3])))
            tracks+=(ControlMotionTrackProposalIRV1("shoulder","C:shoulder",tuple(keys)),)
        proposal=seal_control_motion_proposal_v1(replace(base,loop=False,tracks=tracks))
        relation={"relation_id":"hand_to_head_proxy","vertex_a":ids[0],"vertex_b":ids[1],
            "reference_joint_id":"J0"}
        return rig,mech,mesh,skin,proposal,relation
    sr,sm,smesh,sskin,source,srel=make_subject("source",1.,[0.,.2,.4,.2,0.])
    clip=mint_canonical_motion_v2(qualify_control_motion_v1(source,rig=sr,mechanics=sm))
    trace=measure_source_surface_relations_v1(clip,mesh=smesh,rig=sr,skin=sskin,mechanics=sm,
        times=times,relations=[srel],reference_scale=1.)
    np.testing.assert_allclose(trace["normalized_reference_frame_vectors"][2][0],
        [np.cos(.4),np.sin(.4),0.],atol=1e-8)
    rig,mech,mesh,skin,baseline,rel=make_subject("target",.6,None)
    request={"policy":POLICY,"relations":[rel],"reference_scale":.6,"fk_control_ids":["C:shoulder"],
        "protected_joint_ids":["foot"],"maximum_rotation_correction_rad":1.,
        "maximum_correction_step_rad":.3,"maximum_relation_error":.02,"pose_weight":.0001,
        "temporal_weight":.0001,"relation_weights":[1.]}
    result=refine_surface_relation_motion_v1(baseline,mesh=mesh,rig=rig,skin=skin,
        mechanics=mech,source_trace=trace,request=request)
    report=result.metadata["surface_relation_retarget_report"]
    assert report["after_key_relation_rms"]<.01*report["before_key_relation_rms"]
    assert report["maximum_sampled_relation_error"]<=.02
    assert report["maximum_protected_pose_drift"]<=1e-6
    assert report["maximum_segment_length_drift"]<=1e-6
    assert len(result.tracks)==2 and len(baseline.tracks)==1
    motion=mint_canonical_motion_v2(qualify_control_motion_v1(result,rig=rig,mechanics=mech))
    for t in times:
        pose={j.canonical_joint_id:j for j in solve_motion_pose_v2(motion,
            rig=rig,mechanics=mech,time_seconds=t).joints}
        np.testing.assert_allclose(pose["foot"].solved_P,[0.,-.5,0.],atol=1e-9)
    with pytest.raises(QualificationError,match="TRACE_HASH_DRIFT"):
        refine_surface_relation_motion_v1(baseline,mesh=mesh,rig=rig,skin=skin,mechanics=mech,
            source_trace={**trace,"reference_scale":2.},request=request)
    with pytest.raises(QualificationError,match="PROTECTED_SUBTREE_OVERLAP"):
        refine_surface_relation_motion_v1(baseline,mesh=mesh,rig=rig,skin=skin,mechanics=mech,
            source_trace=trace,request={**request,"protected_joint_ids":["elbow"]})
    with pytest.raises(QualificationError,match="SAMPLED_REPLAY_BOUND"):
        refine_surface_relation_motion_v1(baseline,mesh=mesh,rig=rig,skin=skin,mechanics=mech,
            source_trace=trace,request={**request,"maximum_rotation_correction_rad":.01})
