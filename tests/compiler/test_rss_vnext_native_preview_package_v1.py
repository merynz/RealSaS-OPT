from __future__ import annotations

"""Original images → canonical mesh/skin → real Mechanics→Graphics→UV → .rss.

This is a developer PREVIEW package: source appearance and ProductRevision
independent acceptance remain false. Pose frames are computed by the real
IK/FK/LBS solver and verified again on reopening, not handwritten animation.
"""

from collections import OrderedDict
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import numpy as np
import pytest

from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
    canonical_mesh_from_dict_v1,
)
from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
    canonical_rig_from_dict_v2,
)
from compiler.realsas_compiler_core.canonical_skin_ir_v2 import (
    canonical_skin_from_dict_v2,
)
from compiler.realsas_compiler_core.graphics_reopen_v1 import (
    reopen_compiled_graphics_v1,
)
from compiler.realsas_compiler_core.graphics_runtime_v1 import (
    RuntimeGraphicsV1, RuntimeGraphicsViewV1, runtime_graphics_hash_v1,
)
from compiler.realsas_compiler_core.runtime_package_v2 import (
    _entry_bytes, read_rss_v2,
)
from compiler.realsas_compiler_core.mechanics_control_solver_v1 import (
    ControlTransformIRV1,
)
from compiler.rss_vnext.workers.product_downstream_executor_v1 import (
    execute_graphics_capability_v1,
)
from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
    compile_rss_vnext_native_preview_package_v1,
    reopen_rss_vnext_native_preview_package_v1,
    edit_rss_vnext_native_preview_controls_v1,
    prepare_rss_vnext_virtual_preview_graphics_v1,
    select_rss_vnext_eight_way_virtual_cameras_v1,
)
from tests.compiler.test_rss_vnext_raw_graphics_consumer_v1 import (
    _full_parent_fixture,
)


ROOT = Path(__file__).resolve().parents[2]
PLAYER_CPP = ROOT / "runtime/realsas_cpp/src/rss_vnext_uv_presentation_player.cpp"


def _compiled_preview_fixture(tmp_path, *, eight_way=False, paged=False, canonical=False, compressed=False, blocked=False, before_preview_compile=None, rig_skin_frames_transform=None):
    cas, request, mechanics, skin_out = _full_parent_fixture(
        tmp_path, active_mechanics_courts=True,
    )
    if paged:
        request["capability_metadata"] = {
            **request.get("capability_metadata",{}),"preview_uv_policy":"PAGED"}
    graphics_out = execute_graphics_capability_v1(
        request, read_object=cas.read_object, put_bytes=cas.put_bytes,
    )
    assert graphics_out["status"] == "PASS"
    def read_typed(kind):
        return json.loads(cas.read_object(next(
            x for x in request["input_artifacts"]
            if x["artifact_type"] == kind
        )))
    mesh = canonical_mesh_from_dict_v1(read_typed("RealSaS.CanonicalMeshIR"))
    rig = canonical_rig_from_dict_v2(read_typed("RealSaS.CanonicalRigIR"))
    skin = canonical_skin_from_dict_v2(read_typed("RealSaS.CanonicalSkinIR"))
    _, graphics = reopen_compiled_graphics_v1(
        json.loads(cas.read_object(graphics_out["outputs"][0])),
        face_count=len(mesh.faces),
    )
    uv = cas.read_object(next(
        ref for ref in graphics_out["outputs"]
        if ref["artifact_type"] == "RealSaS.RSSvNextMeshUVTextureAtlasCandidate"
    ))
    xyz = np.asarray([v.P for v in mesh.vertices], dtype=np.float64)
    center = (xyz.min(axis=0) + xyz.max(axis=0)) * 0.5
    span = max(0.5, float(np.ptp(xyz[:, :2], axis=0).max()))
    virtual_camera = {
        "view_index":0,
        "origin":(float(center[0]),float(center[1]),
                  float(xyz[:, 2].max() + max(3.,3.*span))),
        "right":(1.,0.,0.), "screen_up":(0.,1.,0.),
        "forward":(0.,0.,-1.),
        "half_extent":span*.75,
        "resolution":96,
    }
    cid = rig.controls[0].canonical_control_id
    controls = (
        (),
        (ControlTransformIRV1(
            canonical_control_id=cid, translation=(0.18,0.,0.),
        ),),
    )
    if rig_skin_frames_transform is not None:
        rig,skin,controls=rig_skin_frames_transform(mesh,rig,skin,controls)
    if before_preview_compile is not None:
        before_preview_compile()
    blob, manifest = compile_rss_vnext_native_preview_package_v1(
        mesh=mesh,rig=rig,skin=skin,graphics=graphics,
        uv_atlas_cas=uv,
        virtual_camera=(
            select_rss_vnext_eight_way_virtual_cameras_v1(mesh,resolution=96)
            if eight_way else virtual_camera
        ),
        control_frames=controls, canonical_pose_storage=canonical,
        lossless_texture_transport=compressed, frame_block_storage=blocked,
    )
    archive = tmp_path / "real_neural_two_image_native_preview.rss"
    archive.write_bytes(blob)
    return archive, manifest, mesh,rig,skin,controls


def _build_player(tmp_path):
    exe = tmp_path / "rss_vnext_native_preview_player"
    compile_result = subprocess.run([
        "g++","-std=c++17","-O2","-Wall","-Wextra","-pedantic",
        str(PLAYER_CPP),"-o",str(exe),
    ],capture_output=True,text=True)
    assert compile_result.returncode == 0,compile_result.stderr
    return exe


def _render(exe,archive,tmp_path,frame,*,source_view=0,owners=False,view=0):
    output = tmp_path / f"native_frame_{frame}_source_{source_view}.rgba"
    cmd = [
        str(exe),"--rss",str(archive),str(frame),str(view),
        str(source_view),str(output),
    ]
    owner_file=tmp_path / "native_owners.i32"
    authority_file=tmp_path / "native_authority.u8"
    if owners:
        cmd += [str(owner_file),str(authority_file)]
    result = subprocess.run(cmd,capture_output=True,text=True,check=True)
    assert "rss_archive=1" in result.stdout
    frame_rgba = np.frombuffer(output.read_bytes(),dtype=np.uint8).reshape(96,96,4)
    if owners:
        assert owner_file.stat().st_size == 96*96*4
        assert authority_file.stat().st_size == 96*96
        owners_data=np.fromfile(owner_file,dtype="<i4")
        authority=np.fromfile(authority_file,dtype=np.uint8)
        assert np.all(owners_data>=-1)
        assert set(np.unique(authority)).issubset({0,1,2,3})
        assert 1 in np.unique(authority)
    return frame_rgba,result.stdout


def test_real_two_original_images_reach_editable_mechanics_rss_and_native_2d_pixels(
    tmp_path,
):
    archive,manifest,mesh,rig,skin,controls = _compiled_preview_fixture(tmp_path)
    assert archive.read_bytes().startswith(b"RSASV2R1")
    assert manifest["admission"]=="DEVELOPER_PREVIEW_NOT_PRODUCT_REVISION"
    assert manifest["product_revision_minted"]=="0"
    assert manifest["source_rgb_surface_ownership_qualified"]=="0"
    assert manifest["virtual_preview_draw_policy"] == (
        "ALL_CANONICAL_FRAGMENTS_POSED_DEPTH_ONLY"
    )
    assert manifest["virtual_preview_camera_registered_to_graphics_view"] == "0"
    assert manifest["texture_layer_draw_order_authority"] == (
        "POSED_DEPTH_ONLY_FOR_UNREGISTERED_VIRTUAL_CAMERA"
    )
    reopened = reopen_rss_vnext_native_preview_package_v1(archive)
    assert reopened["mesh"].mesh_lineage_hash==mesh.mesh_lineage_hash
    assert reopened["rig"].rig_lineage_hash==rig.rig_lineage_hash
    assert reopened["skin"].skin_lineage_hash==skin.skin_lineage_hash
    assert reopened["control_frames"]==controls
    assert not reopened["product_revision_minted"]
    assert set(read_rss_v2(archive))=={
        "manifest.txt","mesh.json","rig.json","skin.json","graphics.bin",
        "texture.bin","pose.bin","controls.json",
    }
    exe=_build_player(tmp_path)
    first,receipt0=_render(exe,archive,tmp_path,0)
    second,receipt1=_render(exe,archive,tmp_path,1)
    assert not np.array_equal(first,second)
    assert np.count_nonzero(first[:,:,3])>20
    assert np.count_nonzero(second[:,:,3])>20
    assert "source_candidate_pixels=" in receipt0
    assert "graphics_order_overrides=" in receipt1
    assert "graphics_order_overrides=0" in receipt0
    assert "graphics_order_overrides=0" in receipt1
    inferred,_=_render(exe,archive,tmp_path,0,source_view=-1)
    assert np.count_nonzero(inferred[:,:,3])>20
    assert not np.array_equal(first,inferred)
    _,_=_render(exe,archive,tmp_path,0,source_view=0,owners=True)
    # Exactly two canonical authored ROOT states have independently replayed
    # projected positions; texture color changes cannot masquerade as motion.
    projected=np.frombuffer(
        reopened["pose_bytes"][32+len(mesh.faces)*12:],
        dtype="<f8",
    ).reshape(2,len(mesh.vertices),3)
    assert not np.array_equal(projected[0],projected[1])
    assert np.any(np.abs(projected[1,:,:2]-projected[0,:,:2])>1e-4)


def test_rehashed_rss_package_cannot_hide_edits_that_no_longer_match_real_mechanics(
    tmp_path,
):
    archive,_,_,_,_,_=_compiled_preview_fixture(tmp_path)
    entries=read_rss_v2(archive)
    original=entries["pose.bin"]
    altered=bytearray(original)
    # Preserve a legal positive camera Z while altering a vertex X coordinate.
    altered[-24] ^= 1
    entries["pose.bin"]=bytes(altered)
    from hashlib import sha256
    lines=entries["manifest.txt"].decode().splitlines()
    lines=[
        f"sha256:pose.bin={sha256(entries['pose.bin']).hexdigest()}"
        if line.startswith("sha256:pose.bin=") else line for line in lines
    ]
    entries["manifest.txt"]=("\n".join(lines)+"\n").encode()
    archive.write_bytes(_entry_bytes(entries))
    with pytest.raises(RuntimeError,match="MECHANICS_POSE_REPLAY_DRIFT"):
        reopen_rss_vnext_native_preview_package_v1(archive)


def test_false_product_revision_flag_does_not_pass_rss_reopen_or_native_player(
    tmp_path,
):
    archive,_,_,_,_,_=_compiled_preview_fixture(tmp_path)
    entries=read_rss_v2(archive)
    entries["manifest.txt"]=entries["manifest.txt"].replace(
        b"product_revision_minted=0", b"product_revision_minted=1",
    )
    archive.write_bytes(_entry_bytes(entries))
    with pytest.raises(RuntimeError,match="FALSE_PRODUCT_AUTHORITY"):
        reopen_rss_vnext_native_preview_package_v1(archive)
    exe=_build_player(tmp_path)
    bad=subprocess.run([
        str(exe),"--rss",str(archive),"0","0","-1",str(tmp_path/"bad.rgba"),
    ],capture_output=True,text=True)
    assert bad.returncode!=0
    assert "FALSE_SOURCE_OR_PRODUCT_AUTHORITY" in bad.stderr



def test_actual_native_puppet_control_edit_preserves_mesh_texture_and_reopens(
    tmp_path,
):
    original,_,mesh,rig,_,_= _compiled_preview_fixture(tmp_path)
    root=next(control for control in rig.controls
              if control.control_kind=="ROOT")
    edited_frames=(
        (),
        (ControlTransformIRV1(
            canonical_control_id=root.canonical_control_id,
            translation=(0.42,0.08,0.),
        ),),
    )
    edit_bytes,edit_manifest=edit_rss_vnext_native_preview_controls_v1(
        source_package_path=original,control_frames=edited_frames,
    )
    saved=tmp_path/"puppet_after_user_control_edit.rss"
    saved.write_bytes(edit_bytes)
    reopened=reopen_rss_vnext_native_preview_package_v1(saved)
    assert reopened["control_frames"]==edited_frames
    assert reopened["product_revision_minted"] is False
    assert edit_manifest["admission"]=="DEVELOPER_PREVIEW_NOT_PRODUCT_REVISION"
    assert reopened["mesh"].mesh_lineage_hash==mesh.mesh_lineage_hash

    a,b=read_rss_v2(original),read_rss_v2(saved)
    for immutable in (
        "mesh.json","rig.json","skin.json","graphics.bin","texture.bin",
    ):
        assert a[immutable]==b[immutable]
    assert a["controls.json"]!=b["controls.json"]
    assert a["pose.bin"]!=b["pose.bin"]
    assert a["manifest.txt"]!=b["manifest.txt"]
    assert (
        json.loads(b["controls.json"])["edit_operation"]
        =="CANONICAL_CONTROLS_RECOMPUTED_MECHANICS_LBS"
    )
    exe=_build_player(tmp_path)
    old_rgb,_=_render(exe,original,tmp_path,1,source_view=-1)
    edited_rgb,_=_render(exe,saved,tmp_path,1,source_view=-1)
    assert not np.array_equal(old_rgb,edited_rgb)
    assert np.count_nonzero(edited_rgb[:,:,3])>20

    # An unknown animator target must not create a new phantom joint/control.
    with pytest.raises(Exception,match="UNKNOWN"):
        edit_rss_vnext_native_preview_controls_v1(
            source_package_path=saved,
            control_frames=(
                (),
                (ControlTransformIRV1(
                    canonical_control_id="FORGED_CONTROL_DOES_NOT_EXIST",
                    translation=(1.,0.,0.),
                ),),
            ),
        )



def test_unregistered_virtual_camera_does_not_reuse_source_view_zero_visibility():
    """A virtual axis must not hide predicted triangles behind view-0 masks."""
    views = tuple(
        RuntimeGraphicsViewV1(
            view_index=i,
            visible_fragment_indices=(0,) if i == 0 else (0, 1),
            topological_fragment_order=(1, 0) if i == 0 else (0, 1),
            order_edges=((1, 0),) if i == 0 else (),
        ) for i in range(8)
    )
    metadata = {
        "source_visibility_coverage_complete": False,
        "pose_conditioned_order_execution": False,
        "source_visibility_requires_independent_ray_receipt": True,
    }
    original = RuntimeGraphicsV1(
        canonical_mesh_binding_hash="a" * 64,
        compiled_graphics_binding_hash="b" * 64,
        face_fragment_index=(0, 1),
        fragment_ids=("front", "rear"),
        fragment_support_band_pixels=(0, 0),
        views=views, attachments=(),
        runtime_graphics_hash="", metadata=metadata,
    )
    original = replace(
        original, runtime_graphics_hash=runtime_graphics_hash_v1(original),
    )
    converted = prepare_rss_vnext_virtual_preview_graphics_v1(
        original, canonical_mesh_hash="a" * 64, face_count=2,
    )
    assert converted.views[0].visible_fragment_indices == (0, 1)
    assert converted.views[0].order_edges == ()
    assert converted.views[0].topological_fragment_order == (0, 1)
    assert converted.views[1:] == original.views[1:]
    assert converted.compiled_graphics_binding_hash == original.compiled_graphics_binding_hash
    assert converted.runtime_graphics_hash != original.runtime_graphics_hash
    assert converted.metadata["virtual_camera_view_is_registered"] is False
    assert converted.metadata["virtual_preview_source_view_visibility_reused"] is False
    # Never promote an unregistered virtual angle into source visibility truth.
    assert converted.metadata["source_visibility_coverage_complete"] is False



def test_native_rejects_rehashed_virtual_camera_order_authority(tmp_path):
    """An unregistered camera cannot claim view-specific ordering by metadata."""
    archive, _, _, _, _, _ = _compiled_preview_fixture(tmp_path)
    entries = read_rss_v2(archive)
    original_policy = b"ALL_CANONICAL_FRAGMENTS_POSED_DEPTH_ONLY"
    assert original_policy in entries["manifest.txt"]
    entries["manifest.txt"] = entries["manifest.txt"].replace(
        original_policy, b"UNREGISTERED_VIEW_USES_LEARNED_SOURCE_OCCLUSION",
    )
    forged = tmp_path / "forged_virtual_view_authority.rss"
    forged.write_bytes(_entry_bytes(entries))
    exe = _build_player(tmp_path)
    output = tmp_path / "forged_virtual_view_authority.rgba"
    result = subprocess.run([
        str(exe), "--rss", str(forged),
        "0", "0", "-1", str(output),
    ], capture_output=True, text=True)
    assert result.returncode != 0
    assert "RSS_UV_PREVIEW_UNREGISTERED_VIEW_POLICY_DRIFT" in result.stderr
    assert not output.exists()


def test_optional_eight_way_puppet_reuses_same_mechanics_and_renders_actual_native_views(
    tmp_path,
):
    """A platformer still uses legacy single-camera output; eight yaw views
    are an opt-in Presentation profile, not eight separate puppets.
    """
    archive,manifest,mesh,rig,skin,controls = _compiled_preview_fixture(
        tmp_path,eight_way=True,
    )
    assert manifest["schema"] == (
        "RealSaS.RSSvNext.NativeInteractivePuppetPreview.v2"
    )
    assert manifest["native_view_count"] == "8"
    assert manifest["presentation_profile"] == "EIGHT_YAW_45"
    assert manifest["product_revision_minted"] == "0"
    reopened = reopen_rss_vnext_native_preview_package_v1(archive)
    assert reopened["control_frames"] == controls
    assert reopened["mesh"].mesh_lineage_hash == mesh.mesh_lineage_hash
    assert reopened["skin"].skin_lineage_hash == skin.skin_lineage_hash
    assert reopened["rig"].rig_lineage_hash == rig.rig_lineage_hash
    assert len(reopened["virtual_camera"]) == 8
    entries=read_rss_v2(archive)
    assert entries["pose.bin"][:8] == b"RSPOSE02"
    coords=np.frombuffer(
        entries["pose.bin"][36+len(mesh.faces)*12:],
        dtype="<f8",
    ).reshape(2,8,len(mesh.vertices),3)
    # Frame deformation is shared; each 45-degree angle changes projection.
    assert not np.array_equal(coords[0,0],coords[0,1])
    assert not np.array_equal(coords[0,0],coords[0,2])
    assert not np.array_equal(coords[0,0],coords[1,0])
    exe=_build_player(tmp_path)
    frames=[]
    for direction in (0,1,2,4,7):
        image,info=_render(
            exe,archive,tmp_path,frame=0,view=direction,source_view=-1,
        )
        assert image.shape == (96,96,4)
        assert "view="+str(direction) in info
        frames.append(image)
    assert not np.array_equal(frames[0],frames[1])
    new_control = next(c for c in rig.controls if c.control_kind == "ROOT")
    edited=((ControlTransformIRV1(
        canonical_control_id=new_control.canonical_control_id,
        translation=(.2,.12,0.),
    ),),)
    data,edit_manifest=edit_rss_vnext_native_preview_controls_v1(
        source_package_path=archive,control_frames=edited,
    )
    saved=tmp_path/"puppet_eight_yaw_edited.rss"
    saved.write_bytes(data)
    assert edit_manifest["native_view_count"] == "8"
    after=reopen_rss_vnext_native_preview_package_v1(saved)
    assert after["control_frames"] == edited
    for immutable in ("mesh.json","rig.json","skin.json",
                      "graphics.bin","texture.bin"):
        assert read_rss_v2(saved)[immutable] == entries[immutable]
    before_img,_=_render(exe,archive,tmp_path,0,view=1,source_view=-1)
    after_img,_=_render(exe,saved,tmp_path,0,view=1,source_view=-1)
    assert not np.array_equal(before_img,after_img)
    assert after["product_revision_minted"] is False


def test_eight_way_preview_forged_camera_is_rejected_even_when_entry_rehashed(
    tmp_path,
):
    from hashlib import sha256
    archive,_,mesh,_,_,_=_compiled_preview_fixture(tmp_path,eight_way=True)
    entries=read_rss_v2(archive)
    controls=json.loads(entries["controls.json"])
    controls["virtual_cameras"][3]["yaw_degrees"]=999
    entries["controls.json"]=json.dumps(
        controls,sort_keys=True,separators=(",",":"),
        ensure_ascii=False,allow_nan=False,
    ).encode()
    lines=entries["manifest.txt"].decode().splitlines()
    entries["manifest.txt"]=(
        "\n".join(
            ("sha256:controls.json="+sha256(entries["controls.json"]).hexdigest())
            if line.startswith("sha256:controls.json=") else line
            for line in lines
        )+"\n"
    ).encode()
    tampered=tmp_path/"forged_camera_edited.rss"
    tampered.write_bytes(_entry_bytes(entries))
    with pytest.raises(RuntimeError,match="EIGHT_WAY_CAMERA_POLICY_DRIFT"):
        reopen_rss_vnext_native_preview_package_v1(tampered)


def test_native_semantic_candidate_pass_filters_2d_faces_without_recoloring_source(tmp_path):
    """The real active Graphics->UV->.rss path must carry the Semantic head
    into native pixel selection; default image preserves full appearance."""
    from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import (
        reopen_rss_vnext_uv_texture_atlas_v1,
    )
    archive,manifest,mesh,rig,skin,frames=_compiled_preview_fixture(tmp_path)
    assert manifest["semantic_role_sublayer_model_only"]=="1"
    assert manifest["semantic_role_sublayer_source_qualified"]=="0"
    raw=read_rss_v2(archive)
    assert raw["texture.bin"][:8]==b"RSUVT003"
    exe=_build_player(tmp_path)
    original,_=_render(exe,archive,tmp_path,0,source_view=-1)
    assert (original[...,3]>0).any()
    # No source truth assertion depends on model role; it only selects an
    # optional candidate sublayer. On a single-face example, at least three
    # of the four roles are absent, so the corresponding native pass is empty.
    visible=[]
    for role in range(4):
        output=tmp_path/f"semantic_role_{role}.rgba"
        cmd=[
            str(exe),"--rss",str(archive),"0","0","-1",
            str(output),f"--role={role}",
        ]
        got=subprocess.run(cmd,capture_output=True,text=True)
        assert got.returncode==0,got.stderr
        assert "semantic_role_is_source_truth=0" in got.stdout
        assert f"presentation_role_filter={role}" in got.stdout
        rgba=np.frombuffer(output.read_bytes(),dtype=np.uint8).reshape(96,96,4)
        visible.append(bool((rgba[...,3]>0).any()))
    assert not all(visible)
    assert sum(visible)<=len(mesh.faces)
    assert manifest["product_revision_minted"]=="0"
    reopened=reopen_rss_vnext_native_preview_package_v1(archive)
    assert reopened["mesh"].mesh_lineage_hash==mesh.mesh_lineage_hash
    assert reopened["product_revision_minted"] is False


def test_native_preview_role_only_does_not_promote_false_source_ownership(tmp_path):
    archive,manifest,_,_,_,_=_compiled_preview_fixture(tmp_path)
    raw=read_rss_v2(archive)
    forged=OrderedDict(raw)
    lines=forged["manifest.txt"].decode().splitlines()
    forged["manifest.txt"]=(
        "\n".join(
            "semantic_role_sublayer_source_qualified=1"
            if line.startswith("semantic_role_sublayer_source_qualified=")
            else line
            for line in lines
        )+"\n"
    ).encode()
    tampered=tmp_path/"forged_role_authority.rss"
    tampered.write_bytes(_entry_bytes(forged))
    exe=_build_player(tmp_path)
    output=tmp_path/"must_not_be_drawn.rgba"
    got=subprocess.run([
        str(exe),"--rss",str(tampered),"0","0","-1",str(output),
    ],capture_output=True,text=True)
    assert got.returncode!=0
    assert "SEMANTIC_SUBLAYER_FALSE_AUTHORITY" in got.stderr


def test_actual_two_image_rss_semantic_candidate_pass_uses_same_posed_pixel_owners(
    tmp_path,
):
    archive,manifest,mesh,rig,skin,_=_compiled_preview_fixture(tmp_path)
    assert manifest["semantic_role_sublayer_model_only"]=="1"
    assert manifest["semantic_role_sublayer_source_qualified"]=="0"
    entries=read_rss_v2(archive)
    assert entries["texture.bin"].startswith(b"RSUVT003")
    exe=_build_player(tmp_path)
    full,full_log=_render(
        exe,archive,tmp_path,frame=1,source_view=-1,
    )
    assert "semantic_role_is_source_truth=0" in full_log
    assert np.count_nonzero(full[:,:,3])>0
    # The archive's original texture source and LBS pose are fixed.
    # A model-only role pass is a *subset of physically visible color*,
    # not a second raster exposing hidden faces or inventing a source camera.
    selected_coverage=0
    for role in range(4):
        out=tmp_path / f"native_role_{role}.rgba"
        result=subprocess.run([
            str(exe),"--rss",str(archive),"1","0","-1",str(out),
            f"--role={role}",
        ],capture_output=True,text=True)
        assert result.returncode==0,result.stderr
        assert f"presentation_role_filter={role}" in result.stdout
        assert "semantic_role_is_source_truth=0" in result.stdout
        rgba=np.frombuffer(out.read_bytes(),dtype=np.uint8).reshape(96,96,4)
        assert np.all(rgba[:,:,3]<=full[:,:,3])
        assert np.count_nonzero(rgba[:,:,3]>0)<=np.count_nonzero(full[:,:,3]>0)
        selected_coverage+=np.count_nonzero(rgba[:,:,3]>0)
    assert selected_coverage<=4*np.count_nonzero(full[:,:,3]>0)
    assert reopen_rss_vnext_native_preview_package_v1(archive)[
        "mesh"
    ].mesh_lineage_hash==mesh.mesh_lineage_hash


def test_native_semantic_filter_refuses_out_of_range_role(tmp_path):
    archive,_,_,_,_,_=_compiled_preview_fixture(tmp_path)
    entries=read_rss_v2(archive)
    # Rendering an unknown/out-of-range candidate role must fail before
    # raster output or source-authority changes.
    exe=_build_player(tmp_path)
    result=subprocess.run([
        str(exe),"--rss",str(archive),"0","0","-1",
        str(tmp_path/"invalid_role.rgba"),"--role=99",
    ],capture_output=True,text=True)
    assert result.returncode!=0
    assert "SEMANTIC_ROLE_FILTER_DOMAIN" in result.stderr


def test_paged_product_rss_control_edit_reopens_and_renders_without_raw_authority(tmp_path):
    archive,manifest,mesh,rig,skin,controls=_compiled_preview_fixture(
        tmp_path,eight_way=True,paged=True)
    assert manifest["uv_page_transport"]=="RSUVP001"
    assert manifest["uv_page_display_only"]=="1"
    before=reopen_rss_vnext_native_preview_package_v1(archive)
    assert before["texture_bytes"].startswith(b"RSUVP001")
    root=next(c for c in rig.controls if c.control_kind=="ROOT")
    edited=((),(ControlTransformIRV1(
        canonical_control_id=root.canonical_control_id,translation=(.25,.08,0.)),))
    body,_=edit_rss_vnext_native_preview_controls_v1(
        source_package_path=archive,control_frames=edited)
    saved=tmp_path/"paged_edited.rss";saved.write_bytes(body)
    after=reopen_rss_vnext_native_preview_package_v1(saved)
    assert after["texture_bytes"]==before["texture_bytes"]
    assert after["graphics_bytes"]==before["graphics_bytes"]
    assert after["mesh"].mesh_lineage_hash==mesh.mesh_lineage_hash
    assert after["control_frames"]==edited
    assert after["pose_bytes"]!=before["pose_bytes"]
    exe=_build_player(tmp_path)
    out=tmp_path/"paged.rgba"
    cmd=[str(exe),"--rss",str(saved),"1","1","-1",str(out)]
    raw=subprocess.run(cmd,capture_output=True,text=True)
    assert raw.returncode!=0 and "PAGED_DISPLAY_ONLY" in raw.stderr
    display=subprocess.run(cmd+["--presentation=source"],capture_output=True,text=True)
    assert display.returncode==0,display.stderr
    assert "raw_pixel_witness=0" in display.stdout
    assert np.frombuffer(out.read_bytes(),dtype=np.uint8).reshape(96,96,4)[...,3].any()


@pytest.mark.parametrize("paged,eight_way,canonical,blocked",[(False,False,False,False),(True,True,False,False),(True,True,True,False),(True,True,True,True)])
def test_browser_wasm_preview_matches_native_reference(tmp_path,paged,eight_way,canonical,blocked):
    import os
    wasm=os.environ.get("RSS_NODE_WASM_MODULE")
    if not wasm:
        pytest.skip("explicit Emscripten module required")
    archive,manifest,*_=_compiled_preview_fixture(tmp_path,paged=paged,eight_way=eight_way,canonical=canonical,compressed=canonical,blocked=blocked)
    exe=_build_player(tmp_path)
    proc=subprocess.run(["node",str(ROOT/"tests/product/test_rss_browser_preview_v1.mjs"),
                         str(Path(wasm).resolve()),str(archive),str(tmp_path)],
                        text=True,capture_output=True)
    assert proc.returncode==0,proc.stderr
    assert "RSS_BROWSER_NATIVE_WASM_SESSION_PASS" in proc.stdout
    for frame in (0,1):
        for view in (0,7 if eight_way else 0):
            for ink in (0,1):
                prefix=tmp_path/f"wasm-{frame}-{view}-{ink}"
                rgba=tmp_path/"native-reference.rgba"
                unknown=tmp_path/"native-reference.unknown"
                subprocess.run([str(exe),"--rss",str(archive),str(frame),str(view),"-1",
                    str(rgba),f"--presentation={'ink' if ink else 'source'}",
                    f"--unknown-mask={unknown}"],check=True,capture_output=True)
                np.testing.assert_allclose(
                    np.frombuffer(prefix.with_suffix(".rgba").read_bytes(),np.uint8).astype(int),
                    np.frombuffer(rgba.read_bytes(),np.uint8).astype(int),atol=1,rtol=0)
                assert prefix.with_suffix(".unknown").read_bytes()==unknown.read_bytes()


def test_browser_webgpu_matches_native_and_studio_worker_uses_resident_canvas(tmp_path):
    import os
    import shutil
    import threading
    from functools import partial
    from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
    if os.environ.get("RSS_BROWSER_WEBGPU_TEST")!="1":
        pytest.skip("explicit Chromium WebGPU conformance required")
    from playwright.sync_api import sync_playwright
    wasm=Path(os.environ["RSS_BROWSER_WASM_MODULE"]).resolve()
    archive,_,*_= _compiled_preview_fixture(tmp_path,paged=True,eight_way=True,canonical=True,compressed=True,blocked=True)
    exe=_build_player(tmp_path)
    site=tmp_path/"site"
    shutil.copytree(ROOT/"product/busted_site",site)
    dest=site/"static/wasm";dest.mkdir(parents=True,exist_ok=True)
    shutil.copy2(wasm,dest/"rss_preview_v1.mjs")
    shutil.copy2(wasm.with_suffix(".wasm"),dest/"rss_preview_v1.wasm")
    shutil.copy2(archive,site/"fixture.rss")
    shutil.copy2(ROOT/"tests/product/rss_webgpu_conformance_worker_v1.js",site/"gpu-conformance-worker.js")
    (site/"gpu-test.html").write_text("<!doctype html><title>GPU conformance</title>",encoding="utf-8")
    server=ThreadingHTTPServer(("127.0.0.1",0),partial(SimpleHTTPRequestHandler,directory=str(site)))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    origin=f"http://127.0.0.1:{server.server_port}"
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(channel="chromium",headless=True,args=[
                "--enable-unsafe-webgpu","--enable-unsafe-swiftshader",
                "--use-angle=swiftshader","--use-vulkan=swiftshader",
                "--enable-features=Vulkan","--use-webgpu-adapter=swiftshader"])
            page=browser.new_page(viewport={"width":1280,"height":900})
            page.goto(origin+"/gpu-test.html")
            results=page.evaluate("""async () => {
              const raw=await (await fetch('/fixture.rss')).arrayBuffer();
              return await new Promise((resolve,reject)=>{
                const worker=new Worker('/gpu-conformance-worker.js',{type:'module'});
                worker.onmessage=({data})=>{worker.terminate();data.error?reject(Error(data.error)):resolve(data.results)};
                worker.onerror=e=>{worker.terminate();reject(Error(e.message||('worker module initialization: '+e.filename+':'+e.lineno)))};
                worker.postMessage(raw,[raw]);
              });
            }""")
            assert len(results)==4
            for row in results:
                rgba=tmp_path/"gpu-native-reference.rgba"
                unknown=tmp_path/"gpu-native-reference.unknown"
                subprocess.run([str(exe),"--rss",str(archive),str(row["frame"]),str(row["view"]),
                    "-1",str(rgba),"--presentation=source",f"--unknown-mask={unknown}"],
                    check=True,capture_output=True)
                np.testing.assert_allclose(np.asarray(row["rgba"],dtype=int),
                    np.frombuffer(rgba.read_bytes(),np.uint8).astype(int),atol=1,rtol=0)
                assert bytes(row["unknown"])==unknown.read_bytes()
                assert row["metrics"]["readbackBytes"]==4
                assert row["metrics"]["poseBytes"]>0 and row["metrics"]["staticBytes"]>0
                assert 0<row["metrics"]["residentTexelBytes"]<=row["metrics"]["denseTexelBytes"]
            # Actual Studio entry point, worker and GPU canvas; not just a
            # headless shader test. The backend is explicitly opt-in.
            page.goto(origin+"/studio.html",wait_until="domcontentloaded")
            page.locator("#rssPreviewWelcomeOpen").click()
            page.locator("#rssPreviewBackend").select_option("webgpu")
            page.locator("#rssPreviewFile").set_input_files(str(archive))
            page.wait_for_function("""() => /WebGPU candidate ·|Preview unavailable:/.test(
                document.querySelector('#rssPreviewStatus').textContent)""",timeout=60000)
            status=page.locator("#rssPreviewStatus").inner_text()
            assert "WebGPU candidate ·" in status,status
            assert page.locator("#rssPreviewGPUCanvas").is_visible()
            assert page.locator("#rssPreviewInk").is_disabled()
            page.locator("#rssPreviewView").select_option("7")
            page.wait_for_function("!document.querySelector('#rssPreviewGPUCanvas').hidden",timeout=60000)
            page.locator("#rssPreviewShowMask").check()
            page.wait_for_function("!document.querySelector('#rssPreviewGPUCanvas').hidden",timeout=60000)
            page.locator("#rssPreviewClose").click()
            assert not page.locator("#rssPreviewDialog").is_visible()
            browser.close()
    finally:
        server.shutdown();server.server_close();thread.join(timeout=3)


def test_local_canonical_mechanics_preview_solves_same_pose_and_preserves_archive(tmp_path):
    from hashlib import sha256
    from product.busted_site.native_mechanics_preview_v1 import NativeMechanicsPreviewV1,PREFIX
    from product.busted_site.server import BustedApplication
    from product.living_compile.common import LivingCompileError
    archive,_,mesh,rig,skin,controls=_compiled_preview_fixture(tmp_path,eight_way=True,paged=True,canonical=True,compressed=True,blocked=True)
    original=archive.read_bytes()
    service=NativeMechanicsPreviewV1(tmp_path)
    app=BustedApplication(tmp_path,native_mechanics_preview=service)
    request={"name":archive.name,"sha256":sha256(original).hexdigest()}
    status,opened,mime=app.dispatch("POST",PREFIX+"open",request)
    assert status==200 and opened["product_revision_minted"] is False
    assert opened["archive_sha256"]==request["sha256"]
    assert len(opened["frames"])==len(controls)
    cid=next(c.canonical_control_id for c in rig.controls if c.control_kind=="ROOT")
    delta=(.22,.08,0.)
    payload={"session":opened["session"],"frame":0,"translations":{cid:list(delta)}}
    status,actual,mime=app.dispatch("POST",PREFIX+"pose",payload)
    assert status==200 and mime=="application/octet-stream"
    edited,_=edit_rss_vnext_native_preview_controls_v1(
        source_package_path=archive,
        control_frames=((ControlTransformIRV1(cid,translation=delta),),))
    saved=tmp_path/"reference-edited.rss";saved.write_bytes(edited)
    assert actual==read_rss_v2(saved)["pose.bin"]
    assert archive.read_bytes()==original
    with pytest.raises(LivingCompileError,match="TRANSLATION_DOMAIN"):
        app.dispatch("POST",PREFIX+"pose",{**payload,"translations":{"unknown":[0,0,0]}})
    with pytest.raises(LivingCompileError,match="TRANSLATION_DOMAIN"):
        app.dispatch("POST",PREFIX+"pose",{**payload,"translations":{cid:[float("nan"),0,0]}})
    with pytest.raises(LivingCompileError,match="SESSION_EXPIRED"):
        app.dispatch("POST",PREFIX+"pose",{**payload,"session":"forged"})
    with pytest.raises(LivingCompileError,match="OPEN_DOMAIN"):
        app.dispatch("POST",PREFIX+"open",{**request,"name":"../"+archive.name})
    with pytest.raises(LivingCompileError,match="ARCHIVE_IDENTITY"):
        app.dispatch("POST",PREFIX+"open",{**request,"sha256":"0"*64})
    with pytest.raises(LivingCompileError,match="LOCAL_ONLY"):
        BustedApplication(tmp_path,public_mode=True,native_mechanics_preview=service).dispatch("POST",PREFIX+"pose",payload)

    # The same transient bytes must produce the saved independent edit's
    # native pixels without mutating archive topology or stored pose frames.
    import os
    wasm=os.environ.get("RSS_NODE_WASM_MODULE")
    if wasm:
        pose_path=tmp_path/"live.pose";pose_path.write_bytes(actual)
        proc=subprocess.run(["node",str(ROOT/"tests/product/test_rss_browser_live_pose_v1.mjs"),
            str(Path(wasm).resolve()),str(archive),str(pose_path),str(tmp_path)],capture_output=True,text=True)
        assert proc.returncode==0,proc.stderr
        exe=_build_player(tmp_path)
        for view in (0,7):
            rgba=tmp_path/f"live-reference-{view}.rgba"
            mask=tmp_path/f"live-reference-{view}.unknown"
            subprocess.run([str(exe),"--rss",str(saved),"0",str(view),"-1",str(rgba),
                            "--presentation=source",f"--unknown-mask={mask}"],check=True,capture_output=True)
            np.testing.assert_allclose(
                np.frombuffer((tmp_path/f"live-{view}.rgba").read_bytes(),np.uint8).astype(int),
                np.frombuffer(rgba.read_bytes(),np.uint8).astype(int),atol=1,rtol=0)
            assert (tmp_path/f"live-{view}.unknown").read_bytes()==mask.read_bytes()


def test_local_canonical_screen_drag_preserves_depth_and_parent_space(tmp_path):
    from hashlib import sha256
    from dataclasses import replace
    from product.busted_site.native_mechanics_preview_v1 import NativeMechanicsPreviewV1,PREFIX
    from compiler.realsas_compiler_core.mechanics_control_solver_v1 import control_world_transforms_v1
    from compiler.realsas_compiler_core.playback_full_surface_v3 import qualify_camera_v3,project_points_xyz_v3
    archive,_,mesh,rig,skin,_=_compiled_preview_fixture(tmp_path,eight_way=True,paged=True)
    svc=NativeMechanicsPreviewV1(tmp_path)
    _,opened,_=svc.dispatch(PREFIX+"open",{"name":archive.name,
                                          "sha256":sha256(archive.read_bytes()).hexdigest()})
    token,expiry,state,limit=svc.session
    # Isolate the parent-control transform in the same solver used by the
    # endpoint. This synthetic rotation/scale case is not a product archive.
    parent=rig.controls[0]
    child=replace(parent,canonical_control_id="test-child",parent_canonical_control_id=parent.canonical_control_id,
                  rest_P=parent.rest_P)
    test_rig=replace(rig,controls=(parent,child))
    authored=(ControlTransformIRV1(parent.canonical_control_id,
                  rotation_quat_wxyz=(2**-.5,0.,0.,2**-.5),scale=(1.5,.75,2.)),)
    svc.session=(token,expiry,{**state,"rig":test_rig,"control_frames":(authored,)},limit)
    for view in (0,1,7):
        req={"session":token,"frame":0,"translations":{},"view":view}
        _,data,_=svc.dispatch(PREFIX+"handles",req)
        handle=next(x for x in data["handles"] if x["id"]==child.canonical_control_id)
        delta=np.asarray(handle["local_per_pixel"])@np.asarray([3.,-2.])
        moved=replace(ControlTransformIRV1(child.canonical_control_id),
                      translation=tuple(delta))
        world=control_world_transforms_v1(test_rig,authored+(moved,))
        camera=qualify_camera_v3(state["virtual_camera"][view],view_id=f"V{view}",view_index=view)
        projected=project_points_xyz_v3(world[child.canonical_control_id][0][None,:],camera)[0]
        np.testing.assert_allclose(projected[:2],np.asarray(handle["xy"])+[3.,-2.],atol=1e-9)
        np.testing.assert_allclose(projected[2],handle["depth"],atol=1e-9)
    svc.session=(token,expiry,state,limit)
    _,data,_=svc.dispatch(PREFIX+"handles",{"session":token,"frame":0,"translations":{},"view":0})
    assert data["handles"] and data["product_revision_minted"] is False


def test_browser_local_canonical_pointer_drag_uses_solver(tmp_path):
    import os,shutil,threading
    from http.server import ThreadingHTTPServer
    if os.environ.get("RSS_BROWSER_WEBGPU_TEST")!="1":
        pytest.skip("explicit Chromium Studio conformance required")
    from playwright.sync_api import sync_playwright
    from product.busted_site.native_mechanics_preview_v1 import NativeMechanicsPreviewV1
    from product.busted_site.server import BustedApplication
    from product.living_compile.server import make_handler
    wasm=Path(os.environ["RSS_BROWSER_WASM_MODULE"]).resolve()
    archive,_,_,_,_,_=_compiled_preview_fixture(tmp_path,eight_way=True,paged=True,canonical=True,compressed=True,blocked=True)
    source=archive.read_bytes()
    site=tmp_path/"site"
    shutil.copytree(ROOT/"product/busted_site",site)
    dest=site/"static/wasm";dest.mkdir(parents=True,exist_ok=True)
    shutil.copy2(wasm,dest/"rss_preview_v1.mjs")
    shutil.copy2(wasm.with_suffix(".wasm"),dest/"rss_preview_v1.wasm")
    app=BustedApplication(site,native_mechanics_preview=NativeMechanicsPreviewV1(tmp_path))
    server=ThreadingHTTPServer(("127.0.0.1",0),make_handler(app))
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        with sync_playwright() as p:
            browser=p.chromium.launch(channel="chromium",headless=True)
            page=browser.new_page(viewport={"width":1280,"height":900})
            page.goto(f"http://127.0.0.1:{server.server_port}/studio.html")
            page.locator("#rssPreviewWelcomeOpen").click()
            page.locator("#rssPreviewFile").set_input_files(str(archive))
            page.wait_for_function("""() => ['CPU/WASM reference','Preview unavailable:'].some(x=>
                document.querySelector('#rssPreviewStatus').textContent.includes(x))""",timeout=60000)
            status=page.locator("#rssPreviewStatus").inner_text()
            assert "CPU/WASM reference" in status,status
            page.locator("#rssLiveConnect").click()
            handle=page.locator("#rssLiveHandle")
            handle.wait_for(state="visible",timeout=60000)
            before=page.locator("#rssPreviewCanvas").evaluate("(c)=>c.toDataURL()")
            box=handle.bounding_box()
            x,y=box["x"]+box["width"]/2,box["y"]+box["height"]/2
            page.mouse.move(x,y);page.mouse.down()
            with page.expect_response(lambda r: "/api/native-mechanics-preview/pose" in r.url and r.ok,timeout=60000):
                page.mouse.move(x+12,y-6,steps=3)
                page.mouse.up()
            page.wait_for_function("(before)=>document.querySelector('#rssPreviewCanvas').toDataURL()!==before",arg=before,timeout=60000)
            page.locator("#rssLiveDisconnect").click()
            page.wait_for_function("(before)=>document.querySelector('#rssPreviewCanvas').toDataURL()===before",arg=before,timeout=60000)
            assert archive.read_bytes()==source
            browser.close()
    finally:
        server.shutdown();server.server_close();thread.join(timeout=3)


def test_canonical_pose_storage_matches_projected_legacy_without_replication(tmp_path):
    from hashlib import sha256
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
        _make_pose_binary,CANONICAL_POSE_STORAGE)
    archive,manifest,mesh,rig,skin,controls=_compiled_preview_fixture(
        tmp_path,eight_way=True,paged=True,canonical=True)
    state=reopen_rss_vnext_native_preview_package_v1(archive)
    assert manifest["pose_storage_policy"]==CANONICAL_POSE_STORAGE
    entries=read_rss_v2(archive)
    canonical=entries["pose.bin"]
    legacy,hashes=_make_pose_binary(mesh,rig,skin,controls,state["virtual_camera"])
    assert canonical[:8]==b"RSPOSE03" and legacy[:8]==b"RSPOSE02"
    assert len(canonical)==36+12*len(mesh.faces)+8*104+24*len(mesh.vertices)*len(controls)
    assert len(legacy)==36+12*len(mesh.faces)+8*24*len(mesh.vertices)*len(controls)
    assert hashes==json.loads(entries["controls.json"])["mechanics_pose_hashes"]
    def with_pose(blob,policy):
        copy=entries.copy();copy["pose.bin"]=blob
        lines=[x for x in entries["manifest.txt"].decode().splitlines()
               if not x.startswith(("pose_storage_policy=","sha256:pose.bin="))]
        if policy is not None:lines.append("pose_storage_policy="+policy)
        lines.append("sha256:pose.bin="+sha256(blob).hexdigest())
        copy["manifest.txt"]=("\n".join(lines)+"\n").encode()
        return _entry_bytes(copy)
    old=tmp_path/"legacy.rss";old.write_bytes(with_pose(legacy,None))
    assert reopen_rss_vnext_native_preview_package_v1(old)["control_frames"]==controls
    exe=_build_player(tmp_path)
    def render(path,frame,view):
        rgba=tmp_path/"compare.rgba";mask=tmp_path/"compare.unknown"
        subprocess.run([str(exe),"--rss",str(path),str(frame),str(view),"-1",str(rgba),
            "--presentation=source",f"--unknown-mask={mask}"],check=True,capture_output=True)
        return rgba.read_bytes(),mask.read_bytes()
    for f in range(len(controls)):
        for v in range(8):
            a,b=render(archive,f,v),render(old,f,v)
            np.testing.assert_allclose(np.frombuffer(a[0],np.uint8).astype(int),
                np.frombuffer(b[0],np.uint8).astype(int),atol=1,rtol=0)
            assert a[1]==b[1]
    # Hash-resealed canonical positions still fail independent mechanics replay.
    import struct
    forged=bytearray(canonical);offset=36+12*len(mesh.faces)+8*104
    struct.pack_into("<d",forged,offset,struct.unpack_from("<d",forged,offset)[0]+.125)
    bad=tmp_path/"forged-canonical.rss";bad.write_bytes(with_pose(bytes(forged),CANONICAL_POSE_STORAGE))
    with pytest.raises(RuntimeError,match="MECHANICS_POSE_REPLAY_DRIFT"):
        reopen_rss_vnext_native_preview_package_v1(bad)
    wrong=tmp_path/"missing-policy.rss";wrong.write_bytes(with_pose(canonical,None))
    with pytest.raises(RuntimeError,match="MECHANICS_POSE_REPLAY_DRIFT"):
        reopen_rss_vnext_native_preview_package_v1(wrong)
    # Native structural refusal for invalid camera basis and policy drift.
    forged=bytearray(canonical);offset=36+12*len(mesh.faces)+3*8
    struct.pack_into("<3d",forged,offset,0.,0.,0.)
    bad.write_bytes(with_pose(bytes(forged),CANONICAL_POSE_STORAGE))
    for file,error in [(bad,"POSE_CAMERA_DOMAIN"),(wrong,"POSE_STORAGE_POLICY_DRIFT")]:
        proc=subprocess.run([str(exe),"--rss",str(file),"0","0","-1",str(tmp_path/"bad.rgba"),
            "--presentation=source"],capture_output=True,text=True)
        assert proc.returncode!=0 and error in proc.stderr,proc.stderr


def test_lossless_texture_archive_preserves_legacy_binary_and_native_pixels(tmp_path):
    from hashlib import sha256
    from compiler.rss_vnext.workers.rss_vnext_texture_archive_codec_v1 import (
        encode_texture_archive_v1,decode_texture_archive_v1,KEYS,MAGIC)
    archive,manifest,mesh,rig,skin,controls=_compiled_preview_fixture(
        tmp_path,eight_way=True,paged=True,canonical=True,compressed=True)
    entries=read_rss_v2(archive)
    stored=entries["texture.bin"]
    raw=decode_texture_archive_v1(stored)
    assert stored.startswith(MAGIC) and raw.startswith(b"RSUVP001")
    assert len(stored)<len(raw) and encode_texture_archive_v1(raw)==stored
    assert manifest["texture_decoded_sha256"]==sha256(raw).hexdigest()
    assert reopen_rss_vnext_native_preview_package_v1(archive)["texture_bytes"]==raw
    def write_variant(path,body,changes):
        copy=entries.copy();copy["texture.bin"]=body
        m=dict(manifest)
        for key,value in changes.items():
            if value is None:m.pop(key,None)
            else:m[key]=value
        m["sha256:texture.bin"]=sha256(body).hexdigest()
        copy["manifest.txt"]=("\n".join(f"{k}={v}" for k,v in sorted(m.items()))+"\n").encode()
        path.write_bytes(_entry_bytes(copy))
    legacy=tmp_path/"raw-transport.rss"
    write_variant(legacy,raw,{k:None for k in KEYS})
    assert reopen_rss_vnext_native_preview_package_v1(legacy)["texture_bytes"]==raw
    exe=_build_player(tmp_path)
    for frame,view in ((0,0),(1,7)):
        outputs=[]
        for package in (archive,legacy):
            rgba=tmp_path/"compare.rgba";mask=tmp_path/"compare.unknown"
            proc=subprocess.run([str(exe),"--rss",str(package),str(frame),str(view),"-1",str(rgba),
                "--presentation=source",f"--unknown-mask={mask}"],check=True,capture_output=True,text=True)
            audit=next(line for line in proc.stdout.splitlines()
                if line.startswith("RSS_TEXTURE_RESIDENCY_AUDIT "))
            fields=dict(part.split("=",1) for part in audit.split()[1:])
            assert int(fields["stored_bytes"])==len(stored if package==archive else raw)
            assert int(fields["decoded_equivalent_bytes"])==len(raw)
            assert 0<int(fields["cpu_resident_array_bytes"])<=128*1024*1024
            assert int(fields["page_count"])==int(manifest["uv_page_count"])
            outputs.append((rgba.read_bytes(),mask.read_bytes()))
        assert outputs[0]==outputs[1]
    forged=tmp_path/"forged-transport.rss"
    write_variant(forged,stored,{"texture_decoded_sha256":"0"*64})
    with pytest.raises(RuntimeError,match="CODEC_MANIFEST_DRIFT"):
        reopen_rss_vnext_native_preview_package_v1(forged)
    out=tmp_path/"rejected.rgba"
    p=subprocess.run([str(exe),"--rss",str(forged),"0","0","-1",str(out),
        "--presentation=source"],capture_output=True,text=True)
    assert p.returncode!=0 and "CODEC_MANIFEST_DRIFT" in p.stderr and not out.exists()
    edited,_=edit_rss_vnext_native_preview_controls_v1(
        source_package_path=archive,control_frames=(controls[1],))
    edited_path=tmp_path/"edited-compressed.rss";edited_path.write_bytes(edited)
    assert read_rss_v2(edited_path)["texture.bin"]==stored
    assert reopen_rss_vnext_native_preview_package_v1(edited_path)["texture_bytes"]==raw


def test_streamed_uv_encoder_matches_exact_historical_bytes(monkeypatch):
    import random
    from compiler.rss_vnext.workers import rss_vnext_texture_archive_codec_v1 as codec
    rng=random.Random(791)
    monkeypatch.setattr(codec,"MAX_RAW",4*codec.BLOCK)
    monkeypatch.setattr(codec,"MAX_PAGED_DECODED",8*codec.BLOCK)
    cases=(
        b"RSUVP001"+bytes(codec.BLOCK-8)+bytes((17,53,99,255))*(codec.BLOCK//4)
            +rng.randbytes(codec.BLOCK)+b"end",
        b"RSUVP001"+rng.randbytes(2*codec.BLOCK+13),
        b"RSUVP001"+bytes(6*codec.BLOCK-8),
        b"RSUVT003"+bytes(29),
    )
    for raw in cases:
        expected=codec.encode_texture_archive_v1(raw)
        for step in (7,codec.BLOCK-3,codec.BLOCK+31,len(raw)):
            chunks=(raw[i:i+step] for i in range(0,len(raw),step))
            stored,receipt=codec.encode_texture_archive_stream_v1(chunks)
            assert stored==expected
            assert receipt==codec.texture_archive_manifest_v1(raw,expected)
    for raw,error in (
        (b"RSUVP001"+rng.randbytes(6*codec.BLOCK-8),"CODEC_STORED_BUDGET"),
        (b"RSUVT003"+bytes(5*codec.BLOCK-8),"CODEC_RAW_DOMAIN"),
        (b"RSUVP001"+bytes(9*codec.BLOCK-8),"CODEC_RAW_DOMAIN"),
    ):
        with pytest.raises(RuntimeError,match=error):
            codec.encode_texture_archive_stream_v1(
                raw[i:i+codec.BLOCK-1] for i in range(0,len(raw),codec.BLOCK-1))
    def corrupt():
        yield b"RSUVP001"+bytes(codec.BLOCK)
        raise RuntimeError("late_page_validation_failed")
    with pytest.raises(RuntimeError,match="late_page_validation_failed"):
        codec.encode_texture_archive_stream_v1(corrupt())


def test_active_paged_preview_does_not_materialize_decoded_transport(tmp_path,monkeypatch):
    from compiler.rss_vnext.workers import rss_vnext_native_uv_transport_v1 as transport
    from compiler.rss_vnext.workers.rss_vnext_texture_archive_codec_v1 import (
        decode_texture_archive_v1,encode_texture_archive_v1)
    def forbidden(**kwargs):
        pytest.fail("active compressed preview must not materialize all decoded pages")
    def guard():
        monkeypatch.setattr(transport,"encode_native_rss_vnext_uv_pages_v1",forbidden)
    archive,manifest,*_=_compiled_preview_fixture(tmp_path,eight_way=True,paged=True,
        canonical=True,compressed=True,blocked=True,before_preview_compile=guard)
    stored=read_rss_v2(archive)["texture.bin"]
    assert encode_texture_archive_v1(decode_texture_archive_v1(stored))==stored
    assert manifest["texture_storage_policy"]=="NATIVE_UV_LOSSLESS_BLOCK_TRANSPORT_V1"


def test_uv_archive_codec_cross_language_exact_blocks_and_malformed_payloads(tmp_path):
    import random,struct
    from compiler.rss_vnext.workers.rss_vnext_texture_archive_codec_v1 import (
        encode_texture_archive_v1,decode_texture_archive_v1,BLOCK,MAGIC,MAX_RAW)
    rng=random.Random(841)
    random_block=rng.randbytes(BLOCK)
    first=b"RSUVP001"+bytes(BLOCK-8)
    stripe=bytes((17,53,99,255))*(BLOCK//4)
    raw=first+stripe+random_block+b"\xff"*199+b"end"
    encoded=encode_texture_archive_v1(raw)
    assert encoded.startswith(MAGIC)
    assert decode_texture_archive_v1(encoded)==raw
    assert encode_texture_archive_v1(raw)==encoded
    modes=[];pos=20
    while pos<len(encoded):
        mode,n=struct.unpack_from("<BI",encoded,pos);modes.append(mode);pos+=5+n
    assert modes==[1,2,0,1]
    noisy=b"RSUVT003"+rng.randbytes(BLOCK+13)
    assert encode_texture_archive_v1(noisy)==noisy
    # The actual C++ header, not a second test decoder.
    probe=tmp_path/"decode.cpp"
    probe.write_text(r'''
#include "rss_vnext_texture_archive_codec_v1.hpp"
#include <fstream>
#include <iterator>
#include <iostream>
int main(int argc,char** argv){
    if(argc!=3)return 2;
    try{
        std::ifstream in(argv[1],std::ios::binary);
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(in)),{});
        auto raw=realsas::rss_uv_archive_v1::decode(bytes);
        std::ofstream out(argv[2],std::ios::binary);
        out.write(reinterpret_cast<const char*>(raw.data()),raw.size());
        return out?0:3;
    }catch(const std::exception& e){std::cerr<<e.what();return 1;}
}
''')
    exe=tmp_path/"decode"
    subprocess.run(["g++","-std=c++17","-O2","-I",str(PLAYER_CPP.parent),str(probe),
        "-o",str(exe)],check=True,capture_output=True)
    source=tmp_path/"transport.bin";dest=tmp_path/"decoded.bin"
    source.write_bytes(encoded)
    subprocess.run([str(exe),str(source),str(dest)],check=True,capture_output=True)
    assert dest.read_bytes()==raw
    malformed=[encoded[:-1],encoded+b"!",encoded[:20]+b"\xff"+encoded[21:]]
    bad=bytearray(encoded);struct.pack_into("<I",bad,12,MAX_RAW+1);malformed.append(bytes(bad))
    # Valid outer header but a packet expands beyond its declared block.
    packet=bytes([255,0])*513
    malformed.append(MAGIC+struct.pack("<III",1,BLOCK,1)+struct.pack("<BI",1,len(packet))+packet)
    for body in malformed:
        with pytest.raises(RuntimeError,match="RSS_UV_ARCHIVE_CODEC"):
            decode_texture_archive_v1(body)
        source.write_bytes(body);dest.unlink(missing_ok=True)
        p=subprocess.run([str(exe),str(source),str(dest)],capture_output=True)
        assert p.returncode!=0 and not dest.exists()


def test_extended_uv_envelope_separates_stored_and_decoded_limits(monkeypatch):
    import random,struct
    from compiler.rss_vnext.workers import rss_vnext_texture_archive_codec_v1 as codec
    # Exercise all boundary decisions without allocating hundreds of MiB
    # inside the Python integration court.
    monkeypatch.setattr(codec,"MAX_RAW",2*codec.BLOCK)
    monkeypatch.setattr(codec,"MAX_PAGED_DECODED",4*codec.BLOCK)
    raw=b"RSUVP001"+bytes(3*codec.BLOCK-8)
    encoded=codec.encode_texture_archive_v1(raw)
    assert len(raw)>codec.MAX_RAW and len(encoded)<=codec.MAX_RAW
    assert codec.reopen_texture_archive_v1(encoded,codec.texture_archive_manifest_v1(raw,encoded))==raw
    with pytest.raises(RuntimeError,match="CODEC_DOMAIN"):
        codec.decode_texture_archive_v1(raw)
    with pytest.raises(RuntimeError,match="CODEC_RAW_DOMAIN"):
        codec.encode_texture_archive_v1(b"RSUVT003"+raw[8:])
    with pytest.raises(RuntimeError,match="CODEC_RAW_DOMAIN"):
        codec.encode_texture_archive_v1(raw+bytes(2*codec.BLOCK))
    rng=random.Random(301)
    noisy=b"RSUVP001"+rng.randbytes(3*codec.BLOCK-8)
    with pytest.raises(RuntimeError,match="CODEC_STORED_BUDGET"):
        codec.encode_texture_archive_v1(noisy)
    # Replace the first decoded block with a single-page magic while
    # retaining the large paged envelope's declared decoded size.
    first=b"RSUVT003"+bytes(codec.BLOCK-8)
    payload=codec._rle(first)
    n=struct.unpack_from("<I",encoded,21)[0]
    forged=encoded[:20]+struct.pack("<BI",1,len(payload))+payload+encoded[25+n:]
    with pytest.raises(RuntimeError,match="CODEC_RAW_DOMAIN"):
        codec.decode_texture_archive_v1(forged)


def test_independent_pose_frame_blocks_match_legacy_and_bound_cache(tmp_path):
    import struct
    from hashlib import sha256
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import (
        _make_pose_binary, CANONICAL_POSE_STORAGE, STREAMED_POSE_STORAGE)
    archive,manifest,mesh,rig,skin,controls=_compiled_preview_fixture(
        tmp_path,eight_way=True,paged=True,canonical=True,compressed=True,blocked=True)
    state=reopen_rss_vnext_native_preview_package_v1(archive)
    entries=read_rss_v2(archive)
    blocked=entries["pose.bin"]
    raw,_=_make_pose_binary(mesh,rig,skin,controls,state["virtual_camera"],canonical_storage=True)
    assert blocked[:8]==b"RSPOSE04" and raw[:8]==b"RSPOSE03"
    assert manifest["pose_storage_policy"]==STREAMED_POSE_STORAGE
    offset=36+len(mesh.faces)*12+8*104
    def write_variant(path,body,policy):
        m=dict(manifest);m["pose_storage_policy"]=policy
        m["sha256:pose.bin"]=sha256(body).hexdigest()
        copy=entries.copy();copy["pose.bin"]=body
        copy["manifest.txt"]=("\n".join(f"{k}={v}" for k,v in sorted(m.items()))+"\n").encode()
        path.write_bytes(_entry_bytes(copy))
    legacy=tmp_path/"raw-pose.rss";write_variant(legacy,raw,CANONICAL_POSE_STORAGE)
    assert reopen_rss_vnext_native_preview_package_v1(legacy)["pose_bytes"]==raw
    exe=_build_player(tmp_path)
    for frame,view in ((1,7),(0,1),(1,0),(0,7)):
        result=[]
        for package in (archive,legacy):
            rgba=tmp_path/"frame.rgba";mask=tmp_path/"frame.unknown"
            subprocess.run([str(exe),"--rss",str(package),str(frame),str(view),"-1",str(rgba),
                "--presentation=source",f"--unknown-mask={mask}"],check=True,capture_output=True)
            result.append((rgba.read_bytes(),mask.read_bytes()))
        assert result[0]==result[1]
    # Check actual session state, not just output equality.
    probe=tmp_path/"cache.cpp"
    probe.write_text(r'''
#define RSS_PREVIEW_LIBRARY_ONLY
#include "rss_vnext_uv_presentation_player.cpp"
#include <cassert>
int main(int argc,char** argv){
    if(argc!=3)return 2;
    auto a=parse_poses(read_file(argv[1],64u*1024u*1024u),32768);
    auto b=parse_poses(read_file(argv[2],64u*1024u*1024u),32768);
    assert(a.block_storage()&&a.canonical_frames.empty()&&a.frames.empty()&&a.cached_xyz.empty());
    assert(a.frame_count()==b.frame_count()&&a.vertex_count()==b.vertex_count());
    for(auto frame:{1u,0u,1u,0u})for(auto view:{7u,0u,3u}){
        const auto& x=a.projected(frame,view);const auto& y=b.projected(frame,view);
        assert(a.cached_frame==frame&&a.cached_xyz.size()==a.vertex_count());
        assert(x.size()==y.size());
        for(std::size_t i=0;i<x.size();++i)
            assert(x[i].x==y[i].x&&x[i].y==y[i].y&&x[i].z==y[i].z);
    }
}
''')
    a=tmp_path/"blocked.bin";a.write_bytes(blocked)
    b=tmp_path/"raw.bin";b.write_bytes(raw)
    cache=tmp_path/"cache"
    subprocess.run(["g++","-std=c++17","-O2","-I",str(PLAYER_CPP.parent),str(probe),
                    "-o",str(cache)],check=True,capture_output=True)
    subprocess.run([str(cache),str(a),str(b)],check=True,capture_output=True)
    bad=tmp_path/"bad-pose.rss"
    forged=bytearray(blocked);struct.pack_into("<I",forged,offset,9)
    for body,policy in ((bytes(forged),STREAMED_POSE_STORAGE),
                        (blocked+b"!",STREAMED_POSE_STORAGE),
                        (blocked,CANONICAL_POSE_STORAGE)):
        write_variant(bad,body,policy)
        with pytest.raises(RuntimeError,match="MECHANICS_POSE_REPLAY_DRIFT"):
            reopen_rss_vnext_native_preview_package_v1(bad)
        proc=subprocess.run([str(exe),"--rss",str(bad),"0","0","-1",
            str(tmp_path/"bad.rgba"),"--presentation=source"],capture_output=True,text=True)
        assert proc.returncode!=0
    edited,m=edit_rss_vnext_native_preview_controls_v1(
        source_package_path=archive,control_frames=(controls[1],))
    edit=tmp_path/"edit.rss";edit.write_bytes(edited)
    assert m["pose_storage_policy"]==STREAMED_POSE_STORAGE
    assert reopen_rss_vnext_native_preview_package_v1(edit)["pose_bytes"][:8]==b"RSPOSE04"
    assert read_rss_v2(edit)["texture.bin"]==entries["texture.bin"]


def test_native_forest_preview_roundtrip_edit_and_cpp_projection_parity(tmp_path):
    """Synthetic two-root mechanics on actual compiled fixture mesh/UV.

    This exercises the existing package writer/reopen/editor and native
    consumer, not learned free-generation or source attachment authority.
    """
    import torch
    from hashlib import sha256
    from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6
    from models.axis.rig_program_decode_v6 import AXISV6CodecBinding,decode_axis_v6_events
    from models.mira.conditioning_v6 import build_mira_conditioning_v6,carrier_skin_proposal_from_decoded_v6
    from compiler.realsas_compiler_core.carrier_skin_v1 import qualify_carrier_skin_v1
    from compiler.realsas_compiler_core.canonical_rig_ir_v2 import (
        mint_canonical_rig_v2,canonical_rig_lineage_hash_v2)
    from compiler.realsas_compiler_core.canonical_skin_ir_v2 import mint_canonical_skin_v2
    from compiler.realsas_compiler_core.rig_program_ir_v1 import qualify_rig_program_v1
    from compiler.realsas_compiler_core.types import QualificationError
    from compiler.realsas_compiler_core.playback_full_surface_v3 import qualify_camera_v3,project_points_xyz_v3
    from compiler.rss_vnext.workers.rss_vnext_native_preview_package_v1 import _make_pose_binary
    from tests.compiler.test_rss_vnext_native_forest_compiler_v8 import _events

    delta_a=(.12,.03,0.);delta_b=(-.04,.16,0.)
    def weights(n):
        # Explicit exactly representable mixed coefficients across roots.
        a=torch.tensor([1.,.25,0.,.75])[torch.arange(n)%4]
        return torch.stack((a,1-a),dim=-1)

    def transform(mesh,_rig,_skin,_frames):
        cfg=AXISRigProgramConfigV6(scene_dim=8,allow_deform_forest=True)
        p,codes=decode_axis_v6_events(_events(controls=True),config=cfg,
            normalization_center=(0.,0.,0.),normalization_scale=1.,
            mesh_lineage_hash=mesh.mesh_lineage_hash,feature_evidence_binding_hash=mesh.source_evidence_binding_hash,
            carrier_evidence_hash=mesh.carrier_evidence_hash,carrier_topology_hash=mesh.carrier_topology_hash,
            carrier_geometry_hash=mesh.carrier_geometry_hash,model_provenance="SYNTHETIC_FOREST_PREVIEW",
            codec_binding=AXISV6CodecBinding("RealSaS.MIRA.FSQSkinCodec.v6","a"*64,cfg.skin_vocab_size,2))
        rig=mint_canonical_rig_v2(mesh,qualified_program=qualify_rig_program_v1(p))
        context=build_mira_conditioning_v6(mesh,rig,device="cpu")
        proposal=carrier_skin_proposal_from_decoded_v6(weights(len(mesh.vertices)),context,
            model_provenance="SYNTHETIC_FOREST_PREVIEW",max_influences=2)
        qualified=qualify_carrier_skin_v1(context.carrier,context.skeleton,proposal,
            max_simplex_repair_l1=1e-7,max_total_correction_l1=1e-7,negative_tolerance=0.,max_influences=2)
        skin=mint_canonical_skin_v2(mesh,rig,qualified_skin=qualified,
            skin_code_proposal_hash=codes.proposal_lineage_hash,
            skin_codec_architecture_id=codes.codec_architecture_id,skin_codec_checkpoint_hash=codes.codec_checkpoint_hash)
        ca,cb=[c.canonical_control_id for c in rig.controls]
        frames=((),(ControlTransformIRV1(ca,translation=delta_a),),
            (ControlTransformIRV1(cb,translation=delta_b),))
        return rig,skin,frames

    archive,manifest,mesh,rig,skin,frames=_compiled_preview_fixture(
        tmp_path,eight_way=True,paged=True,canonical=True,rig_skin_frames_transform=transform)
    reopened=reopen_rss_vnext_native_preview_package_v1(archive)
    assert reopened["rig"]==rig and reopened["skin"]==skin and reopened["control_frames"]==frames
    assert len(rig.deform_root_joint_ids)==2
    a,b=[j.canonical_joint_id for j in rig.joints]
    # A rehashed role map cannot silently move primary anatomy across roots.
    bad=replace(rig,metadata={**rig.metadata,"predicted_anatomical_role_joint_ids_unqualified":{"0":a,"1":b}})
    bad=replace(bad,rig_lineage_hash=canonical_rig_lineage_hash_v2(bad))
    with pytest.raises(QualificationError,match="ANATOMICAL_ROLES_ACROSS_ROOTS"):
        canonical_rig_from_dict_v2(bad.to_dict())

    entries=read_rss_v2(archive)
    n=len(mesh.vertices);base=np.asarray([v.P for v in mesh.vertices],dtype=np.float64)
    w=weights(n).numpy().astype(np.float64)
    expected=np.stack((base,base+w[:,0,None]*np.asarray(delta_a),base+w[:,1,None]*np.asarray(delta_b)))
    off=36+12*len(mesh.faces)+8*104
    xyz=np.frombuffer(entries["pose.bin"][off:],dtype="<f8").reshape(3,n,3)
    np.testing.assert_allclose(xyz,expected,atol=1e-12,rtol=0)
    legacy,hashes=_make_pose_binary(mesh,rig,skin,frames,reopened["virtual_camera"])
    projected=np.frombuffer(legacy[36+12*len(mesh.faces):],dtype="<f8").reshape(3,8,n,3)
    for k,c in enumerate(reopened["virtual_camera"]):
        camera=qualify_camera_v3(c,view_id=f"V{k}",view_index=k)
        for i in range(3):
            np.testing.assert_allclose(projected[i,k],project_points_xyz_v3(expected[i],camera),atol=1e-10,rtol=0)
    assert hashes==json.loads(entries["controls.json"])["mechanics_pose_hashes"]
    other=entries.copy();other["pose.bin"]=legacy
    m=dict(manifest);del m["pose_storage_policy"];m["sha256:pose.bin"]=sha256(legacy).hexdigest()
    other["manifest.txt"]=("\n".join(f"{k}={v}" for k,v in sorted(m.items()))+"\n").encode()
    old=tmp_path/"forest-projected.rss";old.write_bytes(_entry_bytes(other))
    assert reopen_rss_vnext_native_preview_package_v1(old)["rig"]==rig
    exe=_build_player(tmp_path)
    # Paged UV is explicitly display-only, not raw-pixel witness authority.
    # Use the real display mode and retain stderr on failure.
    def render_forest(path,frame,view):
        rgba=tmp_path/"forest.rgba";mask=tmp_path/"forest.unknown"
        proc=subprocess.run([str(exe),"--rss",str(path),str(frame),str(view),"-1",str(rgba),
            "--presentation=source",f"--unknown-mask={mask}"],capture_output=True,text=True)
        assert proc.returncode==0,proc.stderr
        assert "raw_pixel_witness=0" in proc.stdout
        return np.frombuffer(rgba.read_bytes(),np.uint8).reshape(96,96,4),mask.read_bytes()
    for i in range(3):
        for view in (0,3,7):
            x,xmask=render_forest(archive,i,view)
            y,ymask=render_forest(old,i,view)
            np.testing.assert_allclose(x.astype(int),y.astype(int),atol=1,rtol=0)
            assert xmask==ymask
    # Saving an independent root edit preserves every immutable entry.
    edited,_=edit_rss_vnext_native_preview_controls_v1(source_package_path=archive,
        control_frames=((frames[1][0],frames[2][0]),))
    path=tmp_path/"forest-edited.rss";path.write_bytes(edited)
    after=read_rss_v2(path)
    for k in ("mesh.json","rig.json","skin.json","graphics.bin","texture.bin"):
        assert after[k]==entries[k]
    assert reopen_rss_vnext_native_preview_package_v1(path)["rig"]==rig
    combined=np.frombuffer(after["pose.bin"][off:],dtype="<f8").reshape(n,3)
    np.testing.assert_allclose(combined,base+w[:,0,None]*np.asarray(delta_a)+w[:,1,None]*np.asarray(delta_b),
        atol=1e-12,rtol=0)
    pixels,_=render_forest(path,0,0)
    assert np.count_nonzero(pixels[:,:,3])>0
