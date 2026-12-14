from __future__ import annotations

"""One Compiler Motion -> actual editor Mechanics/XPBD -> eight-view native ABI.

The one-triangle fixture is a mechanical integration regression, NOT a wing,
garment, source-appearance or learned motion acceptance test.
"""

from dataclasses import replace

import pytest

from compiler.realsas_compiler_core.canonical_motion_ir_v2 import (
    mint_canonical_motion_v2,
)
from compiler.realsas_compiler_core.control_motion_ir_v1 import (
    ControlMotionClipProposalIRV1,
    ControlMotionTrackProposalIRV1,
    ControlMotionKeyProposalIRV1,
    qualify_control_motion_v1,
    seal_control_motion_proposal_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from compiler.rss_vnext.workers.rss_vnext_motion_xpbd_native_playback_v1 import (
    compile_canonical_motion_live_native_pose_v1,
)
from tests.compiler.test_mechanics_xpbd_surface_editor_v1 import _editor


def _motion(bundle):
    proposal = seal_control_motion_proposal_v1(ControlMotionClipProposalIRV1(
        proposal_clip_id="TEST_DESCENT",
        display_name="Test controlled descent",
        intent="CONTROLLED_DESCENT",
        duration_seconds=1.0,
        loop=False,
        tracks=(ControlMotionTrackProposalIRV1(
            proposal_track_id="ROOT_DESCENT",
            canonical_control_id="C_ROOT",
            keys=(
                ControlMotionKeyProposalIRV1(
                    time_seconds=0.0,
                    translation=(0.0, 0.0, 0.0),
                ),
                ControlMotionKeyProposalIRV1(
                    time_seconds=1.0 / 60.0,
                    translation=(0.0, -0.1, 0.0),
                ),
                ControlMotionKeyProposalIRV1(
                    time_seconds=2.0 / 60.0,
                    translation=(0.0, -0.2, 0.0),
                ),
            ),
        ),),
        rig_lineage_hash=bundle.rig.rig_lineage_hash,
        control_program_hash=bundle.rig.control_program_hash,
        mechanics_lineage_hash=bundle.mechanics.mechanics_lineage_hash,
    ))
    qualified = qualify_control_motion_v1(
        proposal, rig=bundle.rig, mechanics=bundle.mechanics,
    )
    return mint_canonical_motion_v2(qualified)


def test_canonical_motion_controls_drive_same_surface_xpbd_and_eight_view_native():
    bundle, domain, policy = _editor()
    motion = _motion(bundle)
    timeline = (0.0, 1.0 / 60.0, 2.0 / 60.0)
    cameras = tuple(bundle.cameras_by_view[f"V{i}"] for i in range(8))
    kwargs = dict(
        bundle=bundle, motion=motion, frame_times_seconds=timeline,
        cameras=cameras, surface_domain=domain, surface_policy=policy,
    )
    native_a, receipt_a = compile_canonical_motion_live_native_pose_v1(**kwargs)
    native_b, receipt_b = compile_canonical_motion_live_native_pose_v1(**kwargs)
    assert native_a == native_b
    assert receipt_a == receipt_b
    assert native_a.startswith(b"RSPOSE02")
    assert receipt_a["view_count"] == 8
    assert receipt_a["frame_count"] == 3
    assert receipt_a["canonical_motion_lineage_hash"] == motion.motion_lineage_hash
    assert receipt_a["xpbd_surface_domain_requested"] is True
    assert receipt_a["runtime_physics_mode"] == "EXPLICIT_DECLARED_XPBD"
    assert receipt_a["product_release_admission"] is False
    assert receipt_a["source_motion_or_secondary_physics_qualified"] is False
    frames = receipt_a["frames"]
    assert len({
        x["final_world_vertex_positions_sha256"] for x in frames
    }) > 1
    assert all(x["xpbd_surface_state_hash"] is not None for x in frames)
    assert len(set(x["xpbd_surface_state_hash"] for x in frames)) == 3


def test_canonical_motion_primary_kinematics_only_without_xpbd():
    bundle, _, _ = _editor()
    motion = _motion(bundle)
    native, receipt = compile_canonical_motion_live_native_pose_v1(
        bundle=bundle, motion=motion, frame_times_seconds=(0.0, 1.0/60.0),
        cameras=bundle.cameras_by_view["V0"],
    )
    assert native.startswith(b"RSPOSE01")
    assert receipt["view_count"] == 1
    assert receipt["runtime_physics_mode"] == "PRIMARY_KINEMATICS_ONLY"
    assert receipt["frames"][0]["xpbd_surface_state_hash"] is None
    assert receipt["frames"][0]["final_world_vertex_positions_sha256"] != (
        receipt["frames"][1]["final_world_vertex_positions_sha256"]
    )


def test_live_motion_rejects_foreign_identity_and_implicit_xpbd():
    bundle, domain, policy = _editor()
    motion = _motion(bundle)
    args = dict(
        bundle=bundle, motion=motion,
        frame_times_seconds=(0.0, 1.0/60.0),
        cameras=bundle.cameras_by_view["V0"],
    )
    with pytest.raises(QualificationError, match="PARENT_OR_CLIP_DRIFT"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "motion": replace(motion, rig_lineage_hash="0"*64)}
        )
    with pytest.raises(QualificationError, match="DOMAIN_POLICY_PAIR_REQUIRED"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "surface_domain": domain}
        )
    with pytest.raises(QualificationError, match="TIMESTEP_SKIP_FORBIDDEN"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "frame_times_seconds": (0.0, 0.25),
               "surface_domain": domain, "surface_policy": policy}
        )
    with pytest.raises(QualificationError, match="TIMELINE_INVALID"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "frame_times_seconds": (0.0, 0.0)}
        )
    with pytest.raises(QualificationError, match="TIMELINE_INVALID"):
        compile_canonical_motion_live_native_pose_v1(
            **{**args, "frame_times_seconds": (0.016, 0.032)}
        )


def test_live_motion_profile_is_separate_from_canonical_receipt_and_measures_actual_physics():
    bundle,domain,policy=_editor()
    args=dict(bundle=bundle,motion=_motion(bundle),
        frame_times_seconds=(0.,1./60.,2./60.),
        cameras=tuple(bundle.cameras_by_view[f"V{i}"] for i in range(8)),
        surface_domain=domain,surface_policy=policy)
    baseline=compile_canonical_motion_live_native_pose_v1(**args)
    metrics={}
    got=compile_canonical_motion_live_native_pose_v1(**args,execution_diagnostics=metrics)
    assert got==baseline
    assert metrics["native_pose_bytes_sha256"]==got[1]["native_pose_bytes_sha256"]
    assert metrics["canonical_receipt_modified"] is False
    assert metrics["native_raster_execution_measured"] is False
    assert metrics["face_count"]==len(bundle.mesh.faces)
    assert len(metrics["frames"])==3
    for i,row in enumerate(metrics["frames"]):
        assert row["motion_sample_ns"]>=0 and row["control_apply_ns"]>=0
        assert row["session_frame_ns"]==sum(row[k] for k in (
            "primary_kinematics_lbs_ns","secondary_joint_physics_lbs_ns",
            "surface_physics_ns","attachment_and_presentation_ns"))
        assert row["surface"]["state_hash"]==got[1]["frames"][i]["xpbd_surface_state_hash"]
        assert row["surface"]["substeps"]==(0 if i==0 else 2)
        assert row["surface"]["max_stretch_relative_error"]>=0
    assert metrics["total_wall_ns"]>=metrics["native_pose_encode_ns"]


def test_live_layout_preflight_runs_before_session_construction(monkeypatch):
    from compiler.rss_vnext.workers import rss_vnext_motion_xpbd_native_playback_v1 as worker
    bundle,_,_=_editor()
    def reject(*args,**kwargs):
        pytest.fail("invalid camera layout must not create a session")
    monkeypatch.setattr(worker,"ControllablePuppetSessionV1",reject)
    with pytest.raises(ValueError,match="CAMERA_CARDINALITY"):
        worker.compile_canonical_motion_live_native_pose_v1(bundle=bundle,motion=_motion(bundle),
            frame_times_seconds=(0.,1./60.),cameras=({},{}))


def test_explicit_native_affine_session_reuses_live_projection_and_rejects_legacy_pose():
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
        bind_native_affine_rig_v2,canonical_rig_from_dict_v2)
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
        NativeAffineMechanicsPoseIRV1,solve_control_pose_v1)
    from compiler.realsas_compiler_core.types import QualificationError
    from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
    import torch
    import numpy as np
    from compiler.realsas_compiler_core.controllable_puppet_runtime_v1 import ControllablePuppetSessionV1
    from compiler.realsas_compiler_core.playback_full_surface_v3 import qualify_camera_v3,project_points_xyz_v3
    from compiler.rss_vnext.workers.rss_vnext_live_mechanics_native_pose_v1 import encode_rss_vnext_live_mechanics_native_pose_v1
    from tests.compiler.test_rss_vnext_live_mechanics_native_pose_v1 import _decode_positions
    bundle,_,_=_editor()
    from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
    # A second exact face for goal evaluation. The original playback view
    # remains a valid subset; native RSPOSE transports both canonical faces.
    v=replace(bundle.mesh.vertices[0],canonical_mesh_vertex_id="MV:3",
        source_candidate_vertex_id="CV:3",P=(.4,0.,0.))
    mesh=replace(bundle.mesh,vertices=(*bundle.mesh.vertices,v),
        faces=(*bundle.mesh.faces,("MV:0","MV:1","MV:3")),
        edges=(*bundle.mesh.edges,("MV:0","MV:3"),("MV:1","MV:3")))
    mesh=replace(mesh,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(mesh))
    row=replace(bundle.skin.rows[0],canonical_mesh_vertex_id="MV:3",source_carrier_vertex_id="CV:3")
    bundle=replace(bundle,mesh=mesh,rig=replace(bundle.rig,mesh_lineage_hash=mesh.mesh_lineage_hash),
        skin=replace(bundle.skin,mesh_lineage_hash=mesh.mesh_lineage_hash,rows=(*bundle.skin.rows,row)))
    # This regression is numeric only: no claim the arbitrary affine bind
    # is source truth. Preserve graph IDs, strip unsupported legacy operators
    # only in fixture and re-seal the fixture's control/rig identities.
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
        _hash_control_program,_hash_deform_structure,canonical_rig_lineage_hash_v2)
    base=replace(bundle.rig,constraints=(),attachment_anchors=())
    base=replace(base,deform_structure_hash=_hash_deform_structure(base))
    base=replace(base,control_program_hash=_hash_control_program(base))
    base=replace(base,rig_lineage_hash=canonical_rig_lineage_hash_v2(base))
    ids=tuple(j.canonical_joint_id for j in base.joints)
    by={k:i for i,k in enumerate(ids)}
    parents=tuple(-1 if j.parent_canonical_joint_id is None else by[j.parent_canonical_joint_id] for j in base.joints)
    d=torch.float64;j=len(ids)
    T=torch.zeros((j,3),dtype=d);T[:,1]=.1
    R=torch.tensor([[1.,0.,0.,0.,1.,0.]]*j,dtype=d)
    S=torch.zeros((j,3),dtype=d);S[0]=torch.tensor([2.,.7,1.4],dtype=d).log()
    # Distinct native bind chart and reference surface: an exact translation
    # of X_bind compensated by inverse bind, not a second vertex identity.
    delta=torch.tensor([.23,-.19,.11],dtype=d)
    x=torch.tensor([v.P for v in mesh.vertices],dtype=d)+delta
    chart=torch.eye(4,dtype=d);chart[:3,3]=-delta
    ib=torch.linalg.inv(native_local_trs_worlds_v1(parents,T,R,S))@chart
    vi=tuple(v.canonical_mesh_vertex_id for v in mesh.vertices)
    with pytest.raises(QualificationError,match="VERTEX_ADDRESS"):
        bind_native_affine_rig_v2(base,mesh=mesh,joint_ids=ids,inverse_bind=ib.numpy(),
            vertex_ids=tuple(reversed(vi)),bind_xyz=x.numpy(),output_origin_offset=[0.,0.,0.],
            evidence_sha256="a"*64,expected_rig_lineage_hash=base.rig_lineage_hash)
    rig=bind_native_affine_rig_v2(base,mesh=mesh,joint_ids=ids,inverse_bind=ib.numpy(),
        vertex_ids=vi,bind_xyz=x.numpy(),output_origin_offset=[0.,0.,0.],
        evidence_sha256="a"*64,expected_rig_lineage_hash=base.rig_lineage_hash)
    assert rig.deform_structure_hash!=base.deform_structure_hash
    assert canonical_rig_from_dict_v2(rig.to_dict())==rig
    with pytest.raises(QualificationError,match="SKIN_RIG_LINEAGE_DRIFT"):
        ControllablePuppetSessionV1(replace(bundle,rig=rig,mechanics=None))
    # Fixture rehash only; real compiler must independently rebind Skin.
    skin=replace(bundle.skin,deform_structure_hash=rig.deform_structure_hash)
    skin=replace(skin,skin_lineage_hash=canonical_skin_lineage_hash_v2(skin))
    b=replace(bundle,rig=rig,skin=skin,mechanics=None)
    session=ControllablePuppetSessionV1(b)
    with pytest.raises(QualificationError,match="EXPLICIT_POSE_REQUIRED"):
        session.frame()
    with pytest.raises(QualificationError,match="EXPLICIT_POSE_REQUIRED"):
        solve_control_pose_v1(rig)
    def pose(r):
        return NativeAffineMechanicsPoseIRV1(ids,tuple(map(tuple,T.tolist())),
            tuple(map(tuple,r.tolist())),tuple(map(tuple,S.tolist())),rig.rig_lineage_hash,rig.control_program_hash)
    p=pose(R);f0=session.frame(native_affine_pose=p)
    assert session.frame()==f0
    np.testing.assert_allclose(f0.deformed.positions,[v.P for v in b.mesh.vertices],rtol=0,atol=1e-9)
    R2=R.clone();a=.18
    R2[-1]=torch.tensor([np.cos(a),np.sin(a),0.,-np.sin(a),np.cos(a),0.],dtype=d)
    p2=pose(R2);f1=session.frame(native_affine_pose=p2)
    blob,receipt=encode_rss_vnext_live_mechanics_native_pose_v1(mesh=b.mesh,rig=rig,skin=skin,
        frames=(f0,f1),frame_times_seconds=(0.,1.),cameras=tuple(b.cameras_by_view[f"V{i}"] for i in range(8)))
    got=_decode_positions(blob,faces=len(b.mesh.faces),vertices=len(b.mesh.vertices),views=8)
    for i in range(8):
        expected=project_points_xyz_v3(np.asarray(f1.deformed.positions),
            qualify_camera_v3(b.cameras_by_view[f"V{i}"],view_id=f"V{i}",view_index=i))
        np.testing.assert_allclose(got[1,i],expected,rtol=0,atol=0)
    assert receipt["frames"][0]["native_affine_bind_sha256"]==receipt["frames"][1]["native_affine_bind_sha256"]
    assert receipt["frames"][0]["native_affine_pose_sha256"]!=receipt["frames"][1]["native_affine_pose_sha256"]
    with pytest.raises(QualificationError,match="ACTION_ORDER"):
        session.frame(native_affine_pose=replace(p,joint_ids=tuple(reversed(ids))))
    with pytest.raises(QualificationError,match="LEGACY_OPERATOR_HOLD"):
        session.frame(native_affine_pose=p,dt_seconds=1./60.)
    assert session.frame()==f1
    tampered=replace(f1,deformed=replace(f1.deformed,positions=tuple((x+.1,y,z) for x,y,z in f1.deformed.positions)))
    with pytest.raises(ValueError,match="LBS_REPLAY_DRIFT"):
        encode_rss_vnext_live_mechanics_native_pose_v1(mesh=b.mesh,rig=rig,skin=skin,
            frames=(tampered,),frame_times_seconds=(0.,),cameras=b.cameras_by_view["V0"])

    from compiler.realsas_compiler_core.mechanics_relative_attachment_bridge_v1 import (
        NativeAffineGoalIRV1,NativeAffineGoalProgramIRV1,native_affine_goal_program_sha256_v1)
    anchor=native_local_trs_worlds_v1(parents,T,R,S)[0,:3,:3].numpy()
    def local_gap(frame):
        xyz=np.asarray(frame.deformed.positions)
        return tuple(float(v) for v in np.linalg.solve(anchor,xyz[2]-xyz[3]))
    goal=NativeAffineGoalIRV1("fixture-grip",(0,1),((0.,0.,1.),(0.,0.,1.)),
        ids[0],local_gap(f0),0,1)
    program=NativeAffineGoalProgramIRV1(b.mesh.mesh_lineage_hash,rig.rig_lineage_hash,
        skin.skin_lineage_hash,(goal,),(),1e-8)
    pin=native_affine_goal_program_sha256_v1(program)
    with pytest.raises(QualificationError,match="PROGRAM_LINEAGE_DRIFT"):
        session.enable_declared_native_affine_goals(program,expected_program_sha256="0"*64)
    session.enable_declared_native_affine_goals(program,expected_program_sha256=pin)
    active=session.frame(native_affine_pose=p,native_goal_state_index=0)
    assert active.native_affine_goal_receipt["active_goal_ids"]==("fixture-grip",)
    with pytest.raises(QualificationError,match="NATIVE_AFFINE_EDITOR_GOAL_HOLD"):
        session.frame(native_affine_pose=p2,native_goal_state_index=0)
    assert session.frame()==active
    release=session.frame(native_affine_pose=p2,native_goal_state_index=1)
    assert release.pose==p2 and release.deformed==f1.deformed
    assert release.native_affine_goal_receipt["active_goal_ids"]==()
    assert release.native_affine_goal_receipt["indexed_program_sha256"]==active.native_affine_goal_receipt["indexed_program_sha256"]
    session.disable_declared_native_affine_goals()
    # Reachable correction of a real material-point goal, using the existing
    # native solver and a single explicit candidate hinge; no source label.
    corrected_goal=replace(goal,target_local_gap=local_gap(f1))
    correction=replace(program,goals=(corrected_goal,),
        free_rows=((ids[-1],(0.,0.,1.,1.,0.,0.),-.3,.3),))
    session.enable_declared_native_affine_goals(correction,
        expected_program_sha256=native_affine_goal_program_sha256_v1(correction))
    corrected=session.frame(native_affine_pose=p,native_goal_state_index=0)
    np.testing.assert_allclose(corrected.deformed.positions,f1.deformed.positions,rtol=0,atol=1e-7)
    assert session.frame()==corrected
    cblob,creceipt=encode_rss_vnext_live_mechanics_native_pose_v1(mesh=b.mesh,rig=rig,skin=skin,
        frames=(corrected,),frame_times_seconds=(0.,),cameras=b.cameras_by_view["V0"])
    assert cblob.startswith(b"RSPOSE01")
    assert creceipt["frames"][0]["native_affine_goal_receipt"]["active_goal_ids"]==("fixture-grip",)
    free=session.frame(native_affine_pose=p,native_goal_state_index=1)
    assert free.pose==p and free.deformed==f0.deformed
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import ControlTransformIRV1
    with pytest.raises(QualificationError,match="LEGACY_CONTROL_HOLD"):
        session.set_control(ControlTransformIRV1("C_ROOT"))
    assert session.frame()==free
