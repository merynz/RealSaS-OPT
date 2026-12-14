from __future__ import annotations

"""Actual editor XPBD final positions -> native RSPOSE bytes (not product proof)."""

from dataclasses import replace
import struct

import numpy as np
import pytest

from compiler.realsas_compiler_core.controllable_puppet_runtime_v1 import (
    ControllablePuppetSessionV1,
)
from compiler.realsas_compiler_core.playback_full_surface_v3 import (
    qualify_camera_v3, project_points_xyz_v3,
)
from compiler.rss_vnext.workers.rss_vnext_live_mechanics_native_pose_v1 import (
    encode_rss_vnext_live_mechanics_native_pose_v1,
)
from tests.compiler.test_mechanics_xpbd_surface_editor_v1 import _editor


def _decode_positions(blob, *, faces, vertices, frames=2, views=1):
    assert blob[:8] == (b"RSPOSE01" if views == 1 else b"RSPOSE02")
    prefix = 32 if views == 1 else 36
    assert len(blob) == prefix + 12 * faces + 24 * frames * views * vertices
    return np.frombuffer(blob[prefix+12*faces:], dtype="<f8").reshape(
        frames, views, vertices, 3,
    )


def test_live_xpbd_last_surface_reaches_native_graphics_pose_bytes():
    bundle, domain, policy = _editor()
    session = ControllablePuppetSessionV1(bundle)
    session.enable_declared_xpbd_surface(domain, policy)
    initial = session.frame()
    final = session.frame(dt_seconds=1. / 60.)
    assert final.deformed.positions != initial.deformed.positions
    blob, receipt = encode_rss_vnext_live_mechanics_native_pose_v1(
        mesh=bundle.mesh, rig=bundle.rig, skin=bundle.skin,
        frames=(initial, final),
        frame_times_seconds=(0.,1./60.),
        cameras=bundle.cameras_by_view["V0"],
    )
    nverts=len(bundle.mesh.vertices)
    xyz=_decode_positions(blob,faces=len(bundle.mesh.faces),vertices=nverts)
    camera=qualify_camera_v3(
        bundle.cameras_by_view["V0"],view_id="V0",view_index=0,
    )
    expected=project_points_xyz_v3(
        np.asarray(final.deformed.positions,dtype=np.float64), camera,
    )
    np.testing.assert_allclose(xyz[1,0],expected,rtol=0,atol=0)
    assert not np.array_equal(xyz[0,0],xyz[1,0])
    assert receipt["frames"][1]["xpbd_surface_state_hash"]==final.xpbd_surface_state.state_hash
    assert receipt["source_color_or_visibility_qualified"] is False
    assert receipt["product_release_admission"] is False
    assert receipt["view_count"]==1


def test_same_live_surface_is_reprojected_to_eight_cameras():
    bundle,domain,policy=_editor()
    session=ControllablePuppetSessionV1(bundle)
    session.enable_declared_xpbd_surface(domain,policy)
    base=session.frame()
    later=session.frame(dt_seconds=1./60.)
    views=tuple(bundle.cameras_by_view[f"V{i}"] for i in range(8))
    blob,receipt=encode_rss_vnext_live_mechanics_native_pose_v1(
        mesh=bundle.mesh,rig=bundle.rig,skin=bundle.skin,
        frames=(base,later),frame_times_seconds=(0.,1./60.),
        cameras=views,
    )
    xyz=_decode_positions(
        blob,faces=len(bundle.mesh.faces),vertices=len(bundle.mesh.vertices),
        views=8,
    )
    for i in range(8):
        expected=project_points_xyz_v3(
            np.asarray(later.deformed.positions,dtype=np.float64),
            qualify_camera_v3(views[i],view_id=f"V{i}",view_index=i),
        )
        np.testing.assert_allclose(xyz[1,i],expected,rtol=0,atol=0)
    assert receipt["view_count"]==8
    assert receipt["frame_count"]==2


def test_bad_revision_lbs_or_timeline_cannot_be_accepted_as_live_frame():
    bundle,_,_=_editor()
    session=ControllablePuppetSessionV1(bundle)
    first=session.frame()
    frame=replace(first,product_revision_id="other")
    call=dict(mesh=bundle.mesh,rig=bundle.rig,skin=bundle.skin,
              cameras=bundle.cameras_by_view["V0"])
    with pytest.raises(ValueError,match="FRAME_PARENT_OR_VERTEX_DRIFT"):
        encode_rss_vnext_live_mechanics_native_pose_v1(
            **call,frames=(first,frame),frame_times_seconds=(0.,1.),
        )
    bad_position=tuple((x+0.5,y,z) for x,y,z in first.deformed.positions)
    altered=replace(first,deformed=replace(first.deformed,positions=bad_position))
    with pytest.raises(ValueError,match="LBS_REPLAY_DRIFT"):
        encode_rss_vnext_live_mechanics_native_pose_v1(
            **call,frames=(altered,),frame_times_seconds=(0.,),
        )
    with pytest.raises(ValueError,match="FRAME_TIME_INVALID"):
        encode_rss_vnext_live_mechanics_native_pose_v1(
            **call,frames=(first,first),frame_times_seconds=(0.,0.),
        )


def test_native_cpp_raw_renderer_consumes_bound_live_frames_without_rewriting_rss(
    tmp_path,
):
    """Full native pixels prove new stream ABI matches the archived LBS ABI."""
    from compiler.realsas_compiler_core.controllable_puppet_runtime_v1 import (
        PuppetRuntimeFrameV1,
    )
    from compiler.realsas_compiler_core.playback_runtime_v3 import (
        RuntimeV3FrameComposition,
    )
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
        deform_mesh_lbs_v1, solve_control_pose_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_live_mechanics_native_pose_v1 import (
        bind_rss_vnext_live_pose_to_native_preview_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
        reopen_rss_vnext_native_preview_package_v1,
    )
    from tests.compiler.test_rss_vnext_native_preview_package_v1 import (
        _compiled_preview_fixture, _build_player, _render,
    )
    import subprocess

    archive,_,mesh,rig,skin,controls=_compiled_preview_fixture(tmp_path)
    reopened=reopen_rss_vnext_native_preview_package_v1(archive)
    frames=[]
    for rows in controls:
        pose=solve_control_pose_v1(rig,rows)
        deformed=deform_mesh_lbs_v1(mesh,rig,skin,pose)
        frames.append(PuppetRuntimeFrameV1(
            view_id="V0",meshes=(),
            composition=RuntimeV3FrameComposition("V0",(),{}),
            pose=pose,deformed=deformed,
            product_revision_id="developer-runtime-not-product",
        ))
    pose_bytes,receipt=encode_rss_vnext_live_mechanics_native_pose_v1(
        mesh=mesh,rig=rig,skin=skin,frames=frames,
        frame_times_seconds=(0.,1./60.),
        cameras=reopened["virtual_camera"],
    )
    assert pose_bytes==reopened["pose_bytes"]
    assets,wire=bind_rss_vnext_live_pose_to_native_preview_v1(
        template_rss_path=archive,live_pose_bytes=pose_bytes,
        live_pose_receipt=receipt,
    )
    assert wire["product_release_admission"] is False
    assert wire["template_pose_remains_authoring_lbs"] is True
    for filename,data in assets.items():
        (tmp_path/filename).write_bytes(data)
    exe=_build_player(tmp_path)
    raw=tmp_path/"ephemeral-native-rgba.rgba"
    subprocess.run([
        str(exe),str(tmp_path/"graphics.bin"),
        str(tmp_path/"texture.bin"),str(tmp_path/"pose.bin"),
        "1","0","0",str(raw),
    ],check=True,capture_output=True,text=True)
    expected,_=_render(exe,archive,tmp_path,1)
    np.testing.assert_array_equal(
        np.frombuffer(raw.read_bytes(),dtype=np.uint8).reshape(expected.shape),
        expected,
    )
    forged={**receipt,"camera_policy_sha256":"0"*64}
    with pytest.raises(ValueError,match="CAMERA_POLICY_DRIFT"):
        bind_rss_vnext_live_pose_to_native_preview_v1(
            template_rss_path=archive,live_pose_bytes=pose_bytes,
            live_pose_receipt=forged,
        )
    assert archive.read_bytes().startswith(b"RSASV2R1")


def test_real_two_image_canonical_xpbd_final_pose_reaches_native_cpp_rgba(
    tmp_path,
):
    """Post-XPBD canonical pixels, not just a projected vertex/byte transport.

    Uses the existing actual raw-two-image-derived Mesh/Rig/Skin/Graphics/UV
    preview template. Native material/color are still NOT source-qualified.
    """
    import subprocess

    from compiler.realsas_compiler_core.canonical_mechanics_ir_v1 import (
        mint_canonical_mechanics_v1,
    )
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
        deform_mesh_lbs_v1,solve_control_pose_v1,
    )
    from compiler.realsas_compiler_core.mechanics_xpbd_surface_v1 import (
        DeclaredXPBDSurfaceRequestV1,XPBDSurfacePolicyV1,
        prepare_declared_xpbd_surface_domain_v1,step_declared_xpbd_surface_v1,
    )
    from compiler.realsas_compiler_core.playback_runtime_v3 import (
        RuntimeV3FrameComposition,
    )
    from compiler.realsas_compiler_core.controllable_puppet_runtime_v1 import (
        PuppetRuntimeFrameV1,
    )
    from compiler.rss_vnext.workers.rss_vnext_live_mechanics_native_pose_v1 import (
        bind_rss_vnext_live_pose_to_native_preview_v1,
    )
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
        reopen_rss_vnext_native_preview_package_v1,
    )
    from tests.compiler.test_rss_vnext_native_preview_package_v1 import (
        _compiled_preview_fixture,_build_player,
    )

    archive,_,mesh,rig,skin,_=_compiled_preview_fixture(tmp_path)
    preserved=archive.read_bytes()
    reopened=reopen_rss_vnext_native_preview_package_v1(archive)
    # Mechanics is minted by the existing independent canonical qualifier;
    # there is no duplicate synthetic mesh, MIRA skin or preview camera.
    mechanics=mint_canonical_mechanics_v1(mesh,rig,skin)
    request=DeclaredXPBDSurfaceRequestV1(
        selected_faces=mesh.faces,
        pinned_vertex_ids=(mesh.vertices[0].canonical_mesh_vertex_id,),
    )
    domain=prepare_declared_xpbd_surface_domain_v1(
        mesh,rig,skin,mechanics,request,
    )
    policy=XPBDSurfacePolicyV1(domain_hash=domain.domain_hash)
    pose=solve_control_pose_v1(rig,())
    lbs=deform_mesh_lbs_v1(mesh,rig,skin,pose)
    first=step_declared_xpbd_surface_v1(
        mesh,lbs,domain,policy,
    )
    final=first
    # The existing solver is fixed-step (1/120 s). Every frame must
    # partition into an exact positive integer count of physics substeps.
    for _ in range(6):
        final=step_declared_xpbd_surface_v1(
            mesh,lbs,domain,policy,
            previous_state=final.state,dt_seconds=1./30.,
        )
    assert final.state.ticks>0
    assert final.deformation.canonical_mesh_vertex_ids==(
        lbs.canonical_mesh_vertex_ids
    )
    assert final.deformation.mesh_lineage_hash==mesh.mesh_lineage_hash
    assert final.deformation.positions!=lbs.positions
    assert final.deformation.positions[0]==lbs.positions[0]
    f0=PuppetRuntimeFrameV1(
        view_id="V0",meshes=(),
        composition=RuntimeV3FrameComposition("V0",(),{}),
        pose=pose,deformed=first.deformation,
        product_revision_id="developer-xpbd-graphics-not-product",
        xpbd_surface_state=first.state,
    )
    f1=replace(
        f0,deformed=final.deformation,xpbd_surface_state=final.state,
    )
    blob,receipt=encode_rss_vnext_live_mechanics_native_pose_v1(
        mesh=mesh,rig=rig,skin=skin,frames=(f0,f1),
        frame_times_seconds=(0.,6./30.),
        cameras=reopened["virtual_camera"],
    )
    assert blob!=reopened["pose_bytes"]  # final XPBD is NOT LBS replay.
    assert receipt["frames"][1]["xpbd_surface_state_hash"]==final.state.state_hash
    assert receipt["independent_xpbd_behavior_proof"] is False
    assert receipt["source_color_or_visibility_qualified"] is False
    assets,binding=bind_rss_vnext_live_pose_to_native_preview_v1(
        template_rss_path=archive,live_pose_bytes=blob,
        live_pose_receipt=receipt,
    )
    assert binding["product_release_admission"] is False
    for name,content in assets.items():
        (tmp_path/name).write_bytes(content)
    exe=_build_player(tmp_path)
    pixels=[]
    for frame in (0,1):
        target=tmp_path/f"native-xpbd-final-frame-{frame}.rgba"
        subprocess.run([
            str(exe),str(tmp_path/"graphics.bin"),
            str(tmp_path/"texture.bin"),str(tmp_path/"pose.bin"),
            str(frame),"0","0",str(target),
        ],check=True,capture_output=True,text=True)
        image=np.frombuffer(target.read_bytes(),dtype=np.uint8).reshape(
            96,96,4,
        )
        assert np.count_nonzero(image[:,:,3])>0
        pixels.append(image)
    assert not np.array_equal(pixels[0],pixels[1])
    assert archive.read_bytes()==preserved


def test_live_native_layout_matches_paged_capacity_and_rejects_oversize_before_playback():
    from compiler.rss_vnext.workers.rss_vnext_live_mechanics_native_pose_v1 import live_native_pose_layout_v1
    cameras=tuple({} for _ in range(8))
    args=dict(vertex_count=33338,face_count=65536,frame_count=2,cameras=cameras)
    with pytest.raises(ValueError,match="FRAME_OR_FACE_BUDGET"):
        live_native_pose_layout_v1(**args)
    assert live_native_pose_layout_v1(**args,paged_texture_transport=True)==36+65536*12+2*8*33338*24
    with pytest.raises(ValueError,match="NATIVE_POSE_BUDGET"):
        live_native_pose_layout_v1(**{**args,"frame_count":512},paged_texture_transport=True)


@pytest.mark.parametrize("paged",[False,True])
def test_live_binding_validates_exact_face_table_and_paged_template(paged,tmp_path):
    from hashlib import sha256
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import solve_control_pose_v1,deform_mesh_lbs_v1
    from compiler.realsas_compiler_core.controllable_puppet_runtime_v1 import PuppetRuntimeFrameV1
    from compiler.realsas_compiler_core.playback_runtime_v3 import RuntimeV3FrameComposition
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import reopen_rss_vnext_native_preview_package_v1
    from compiler.rss_vnext.workers.rss_vnext_live_mechanics_native_pose_v1 import bind_rss_vnext_live_pose_to_native_preview_v1
    from tests.compiler.test_rss_vnext_native_preview_package_v1 import _compiled_preview_fixture
    archive,_,mesh,rig,skin,controls=_compiled_preview_fixture(tmp_path,paged=paged)
    state=reopen_rss_vnext_native_preview_package_v1(archive)
    pose=solve_control_pose_v1(rig,controls[0])
    frame=PuppetRuntimeFrameV1(view_id="V0",meshes=(),composition=RuntimeV3FrameComposition("V0",(),{}),
        pose=pose,deformed=deform_mesh_lbs_v1(mesh,rig,skin,pose),product_revision_id="regression")
    blob,receipt=encode_rss_vnext_live_mechanics_native_pose_v1(mesh=mesh,rig=rig,skin=skin,
        frames=(frame,),frame_times_seconds=(0.,),cameras=state["virtual_camera"],paged_texture_transport=paged)
    args=dict(template_rss_path=archive,live_pose_bytes=blob,live_pose_receipt=receipt)
    assets,_=bind_rss_vnext_live_pose_to_native_preview_v1(**args)
    assert assets["pose.bin"]==blob
    if not paged:
        with pytest.raises(ValueError,match="TEMPLATE_PAGED_TRANSPORT_REQUIRED"):
            bind_rss_vnext_live_pose_to_native_preview_v1(**{**args,
                "live_pose_receipt":{**receipt,"paged_texture_transport_required":True}})
    wrong=bytearray(blob)
    v=struct.unpack_from("<I",wrong,32)[0]
    struct.pack_into("<I",wrong,32,(v+1)%len(mesh.vertices))
    with pytest.raises(ValueError,match="FACE_ADDRESS_DRIFT"):
        bind_rss_vnext_live_pose_to_native_preview_v1(**{**args,"live_pose_bytes":bytes(wrong),
            "live_pose_receipt":{**receipt,"native_pose_bytes_sha256":sha256(wrong).hexdigest()}})


def test_explicit_native_affine_session_reuses_live_projection_and_rejects_legacy_pose():
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
        bind_native_affine_rig_v2,canonical_rig_from_dict_v2)
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import canonical_skin_lineage_hash_v2
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
        NativeAffineMechanicsPoseIRV1,solve_control_pose_v1)
    from compiler.realsas_compiler_core.types import QualificationError
    from models.rss_vnext.native_local_trs_pose_v1 import native_local_trs_worlds_v1
    import torch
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
    ib=torch.linalg.inv(native_local_trs_worlds_v1(parents,T,R,S))
    rig=bind_native_affine_rig_v2(base,joint_ids=ids,inverse_bind=ib.numpy(),
        output_origin_offset=[0.,0.,0.],evidence_sha256="a"*64,expected_rig_lineage_hash=base.rig_lineage_hash)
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
