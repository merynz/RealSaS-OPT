from __future__ import annotations

"""Real original two-image → canonical UV → C++ posed 2D presentation.

No graphics model runs here; all CAS refs are produced by the actual current
Shape/Mesh/Rig/Skin/Mechanics/Graphics product roles in fixture form.
Self-test separately proves two overlapping deformed faces switch order
through the native Graphics partial-order/depth policy.
"""

import json
from pathlib import Path
import struct
import subprocess

import numpy as np
import pytest

from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
    canonical_mesh_from_dict_v1,
)
from compiler.realsas_compiler_core.graphics_reopen_v1 import (
    reopen_compiled_graphics_v1,
)
from compiler.realsas_compiler_core.runtime_graphics_binary_v1 import (
    encode_runtime_graphics_v1,
)
from compiler.realsas_compiler_core.runtime_package_v2 import (
    _entry_bytes, read_rss_v2,
)
from compiler.rss_vnext.workers.product_downstream_executor_v1 import (
    execute_graphics_capability_v1,
)
from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
    encode_native_rss_vnext_uv_v1,
)
from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import (
    reopen_rss_vnext_uv_texture_atlas_v1,
)
from tests.compiler.test_rss_vnext_raw_graphics_consumer_v1 import (
    _full_parent_fixture,
)


REPO = Path(__file__).resolve().parents[2]
NATIVE = (
    REPO / "runtime/realsas_cpp/src/rss_vnext_uv_presentation_player.cpp"
)


def _project_two_frames(mesh):
    xyz = np.array([v.P for v in mesh.vertices], dtype=np.float64)
    projected = xyz[:, :2].copy()
    lows = projected.min(axis=0)
    widths = np.maximum(projected.max(axis=0) - lows, 1e-6)
    projected = (projected - lows) / widths * 44 + 8
    frames = np.zeros((2, len(xyz), 3), dtype=np.float64)
    frames[:, :, :2] = projected
    frames[:, :, 2] = 1.5
    frames[1, :, 0] += 7.
    return frames


def _native_pose_bytes(mesh, frames, *, output_side=64):
    indices = {
        vertex.canonical_mesh_vertex_id: i
        for i, vertex in enumerate(mesh.vertices)
    }
    faces = [[indices[key] for key in face] for face in mesh.faces]
    body = bytearray(b"RSPOSE01")
    body.extend(struct.pack(
        "<IIIIII", 1, len(mesh.vertices), len(faces),
        len(frames), output_side, output_side,
    ))
    for face in faces:
        body.extend(struct.pack("<III", *face))
    body.extend(np.asarray(frames, dtype="<f8").tobytes(order="C"))
    return bytes(body)


def _build(tmp_path):
    cas, request, _, _ = _full_parent_fixture(
        tmp_path, active_mechanics_courts=True,
    )
    out = execute_graphics_capability_v1(
        request, read_object=cas.read_object, put_bytes=cas.put_bytes,
    )
    assert out["status"] == "PASS"
    uv_ref = next(
        x for x in out["outputs"]
        if x["artifact_type"] == "RealSaS.RSSvNextMeshUVTextureAtlasCandidate"
    )
    mesh_ref = next(
        x for x in request["input_artifacts"]
        if x["artifact_type"] == "RealSaS.CanonicalMeshIR"
    )
    mesh = canonical_mesh_from_dict_v1(json.loads(cas.read_object(mesh_ref)))
    compiled, runtime = reopen_compiled_graphics_v1(
        json.loads(cas.read_object(out["outputs"][0])),
        face_count=len(mesh.faces),
    )
    assert runtime.canonical_mesh_binding_hash == mesh.mesh_lineage_hash
    atlas_blob = cas.read_object(uv_ref)
    arrays, manifest = reopen_rss_vnext_uv_texture_atlas_v1(atlas_blob)
    assert manifest["inferred_surface_texture_completion_performed"]
    assert manifest["source_rgb_values_from_original_files"]
    assert manifest["neural_graphics_rgb_is_inferred_not_observed"]

    graphics_file = tmp_path / "runtime_graphics.bin"
    texture_file = tmp_path / "canonical_uv.bin"
    pose_file = tmp_path / "two_poses.bin"
    graphics_file.write_bytes(encode_runtime_graphics_v1(runtime))
    texture_file.write_bytes(encode_native_rss_vnext_uv_v1(
        uv_atlas_cas=atlas_blob,
        canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
    ))
    pose_file.write_bytes(_native_pose_bytes(mesh, _project_two_frames(mesh)))
    preview_ref = next(
        row for row in out["outputs"]
        if row["artifact_type"] == "RealSaS.RSSvNextNativeInteractivePuppetPreview"
    )
    preview_file = tmp_path / "product_worker_native_puppet.rss"
    preview_file.write_bytes(cas.read_object(preview_ref))
    assert preview_file.read_bytes().startswith(b"RSASV2R1")
    player = tmp_path / "rss_uv_native_player"
    compile_result = subprocess.run(
        ["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pedantic",
         str(NATIVE), "-o", str(player)],
        capture_output=True, text=True,
    )
    assert compile_result.returncode == 0, (
        "Native RSS UV C++ compile failure:\n" + compile_result.stderr
    )
    return player, graphics_file, texture_file, pose_file, arrays, manifest, preview_file


def _render(player, graphics, texture, pose, tmp_path,
            *, frame=0, source_view=-1, owner=False):
    output = tmp_path / f"image_f{frame}_source{source_view}.rgba"
    args = [
        str(player), str(graphics), str(texture), str(pose),
        str(frame), "0", str(source_view), str(output),
    ]
    if owner:
        args += [str(tmp_path / "owner.i32"), str(tmp_path / "authority.u8")]
    result = subprocess.run(args, capture_output=True, text=True, check=True)
    image = np.frombuffer(output.read_bytes(), dtype=np.uint8).reshape(64, 64, 4)
    return image, result.stdout


def test_real_canonical_mesh_uv_texture_renders_two_poses_in_cpp(
    tmp_path,
):
    player, gfx, uv, poses, atlas, manifest, preview_file = _build(tmp_path)
    selftest = subprocess.run(
        [str(player), "--self-test"],
        capture_output=True, text=True, check=True,
    )
    assert "RSS_UV_NATIVE_POSED_DEPTH_AND_PARTIAL_ORDER_PASS" in selftest.stdout
    assert "RSS_UV_NATIVE_ORTHOGRAPHIC_CHART_AND_MOVING_DEPTH_PASS" in selftest.stdout
    assert "RSS_UV_NATIVE_UNKNOWN_COVERAGE_OCCLUSION_PASS" in selftest.stdout
    assert "RSS_ILLUSTRATION_SOURCE_COVERAGE_INK_PASS" in selftest.stdout
    assert "RSS_DENSE_65536_ADDRESS_AND_DEPTH_PASS" in selftest.stdout

    front, summary = _render(
        player, gfx, uv, poses, tmp_path, frame=0, source_view=0, owner=True,
    )
    inferred, _ = _render(
        player, gfx, uv, poses, tmp_path, frame=0, source_view=-1,
    )
    moved, _ = _render(
        player, gfx, uv, poses, tmp_path, frame=1, source_view=-1,
    )
    assert "RSS_UV_NATIVE_POSED_2D_RENDER_PASS" in summary
    # Exact integer screen translation is a strong temporal invariant:
    # appearance, fractional coverage and unresolved mask must travel with
    # the same surface, including the optional exterior ink. A changed
    # occlusion is tested separately, not penalized as flicker.
    for mode in ("source","ink"):
        images,masks=[],[]
        for frame in (0,1):
            rgb=tmp_path/f"temporal_{mode}_{frame}.rgba"
            unknown=tmp_path/f"temporal_{mode}_{frame}.u8"
            result=subprocess.run([
                str(player),str(gfx),str(uv),str(poses),str(frame),"0","-1",str(rgb),
                f"--presentation={mode}",f"--unknown-mask={unknown}"],
                capture_output=True,text=True,check=True)
            assert "raw_pixel_witness=0" in result.stdout
            images.append(np.frombuffer(rgb.read_bytes(),dtype=np.uint8).reshape(64,64,4))
            masks.append(np.frombuffer(unknown.read_bytes(),dtype=np.uint8).reshape(64,64))
        assert images[0][...,3].any()
        np.testing.assert_array_equal(images[1][:,7:],images[0][:,:-7])
        np.testing.assert_array_equal(masks[1][:,7:],masks[0][:,:-7])
        assert not images[1][:,:7].any() and not masks[1][:,:7].any()
    # Exact byte payload emitted by the ACTIVE product.graphics worker,
    # not a separately assembled test package, must be natively drawable.
    output = tmp_path / "actual_worker_rest.rgba"
    run = subprocess.run([
        str(player), "--rss", str(preview_file),
        "0", "0", "-1", str(output),
    ], capture_output=True, text=True)
    assert run.returncode == 0, run.stderr
    assert "rss_archive=1" in run.stdout
    actual = np.frombuffer(output.read_bytes(), dtype=np.uint8).reshape(128,128,4)
    # The native consumer must expose unresolved geometric coverage to UI
    # instead of silently presenting it as observed transparent background.
    unknown_mask = tmp_path / "unresolved_coverage.u8"
    mask_run = subprocess.run([
        str(player), "--rss", str(preview_file),
        "0", "0", "-1", str(output),
        f"--unknown-mask={unknown_mask}",
    ], capture_output=True, text=True)
    assert mask_run.returncode == 0, mask_run.stderr
    mask = np.frombuffer(unknown_mask.read_bytes(), dtype=np.uint8)
    assert mask.shape == (128 * 128,)
    assert set(np.unique(mask)).issubset({0, 1})
    assert "unknown_occlusion_pixels=" in mask_run.stdout
    # New presentation route consumes the actual product .rss archive,
    # while keeping the raw-pixel qualification ABI isolated.
    styled = tmp_path / "display.rgba"
    display_mask = tmp_path / "display_unknown.u8"
    display_cmd = [
        str(player), "--rss", str(preview_file), "0", "0", "-1", str(styled),
    ]
    display_run = subprocess.run(
        display_cmd + ["--presentation=source", f"--unknown-mask={display_mask}"],
        capture_output=True, text=True,
    )
    assert display_run.returncode == 0, display_run.stderr
    assert "RSS_ILLUSTRATION_DISPLAY_CANDIDATE" in display_run.stdout
    assert "raw_pixel_witness=0" in display_run.stdout
    assert "RSS_UV_NATIVE_POSED_2D_RENDER_PASS" not in display_run.stdout
    displayed = np.frombuffer(styled.read_bytes(),dtype=np.uint8).reshape(128,128,4)
    assert np.count_nonzero(displayed[:,:,3]) > 25
    assert display_mask.stat().st_size == 128*128
    forbidden = subprocess.run(
        display_cmd + [str(tmp_path/"bad_owner.i32"),
                       str(tmp_path/"bad_authority.u8"), "--presentation=ink"],
        capture_output=True, text=True,
    )
    assert forbidden.returncode != 0
    assert "DISPLAY_NOT_RAW_WITNESS" in forbidden.stderr
    assert not (tmp_path/"bad_owner.i32").exists()
    assert np.count_nonzero(actual[:,:,3]) > 25
    assert np.count_nonzero(front[:, :, 3]) > 25
    assert np.count_nonzero(inferred[:, :, 3]) > 25
    assert not np.array_equal(inferred, moved)
    assert not np.array_equal(front, inferred)
    assert np.any(
        np.all(front[:, :, :3] == np.array([180, 35, 15]), axis=-1)
        & (front[:, :, 3] == 255)
    )
    assert np.any(
        np.all(inferred[:, :, :3] == np.array([128, 128, 128]), axis=-1)
        & (inferred[:, :, 3] == 255)
    )
    owners = np.fromfile(tmp_path / "owner.i32", dtype="<i4").reshape(64, 64)
    color_authority = np.fromfile(tmp_path / "authority.u8", dtype=np.uint8).reshape(64, 64)
    assert set(np.unique(owners)).issubset({-1, 0})
    assert 1 in set(np.unique(color_authority))
    assert color_authority.max() <= 3
    assert 3 in set(np.unique(color_authority))  # Stage B inferred, never source


def test_native_rejects_texture_from_another_canonical_mesh_and_bad_pose(
    tmp_path,
):
    player, gfx, uv, poses, _, _, _ = _build(tmp_path)
    original = bytearray(uv.read_bytes())
    # magic[8], 5x u32[20], first digest length[4], first SHA begins at 32.
    assert original[28:32] == struct.pack("<I", 64)
    original[32] = ord("f") if original[32] != ord("f") else ord("e")
    uv.write_bytes(original)
    output = tmp_path / "forged.rgba"
    called = subprocess.run([
        str(player), str(gfx), str(uv), str(poses),
        "0", "0", "-1", str(output),
    ], capture_output=True, text=True)
    assert called.returncode != 0
    assert "GRAPHICS_MESH_POSE_DOMAIN" in called.stderr
    assert not output.exists()

    # C++ must also reject missing/fake motion frames, not infer a pose.
    uv.write_bytes(original)  # corruption already expected
    damaged = bytearray(poses.read_bytes())
    damaged[20:24] = struct.pack("<I", 0)  # frame count = 0
    poses.write_bytes(damaged)
    called = subprocess.run([
        str(player), str(gfx), str(uv), str(poses),
        "0", "0", "-1", str(output),
    ], capture_output=True, text=True)
    assert called.returncode != 0
    assert "POSE_DOMAIN" in called.stderr


def test_native_preview_rejects_every_unhashed_payload_edit(tmp_path):
    """C++ reopen must enforce Python .rss entry receipts, not just parse binaries.

    One isolated mutation per archived payload; no digest is recomputed.
    Existing intact worker-produced .rss rendering is tested above.
    """
    player, _, _, _, _, _, preview_file = _build(tmp_path)
    original_entries = read_rss_v2(preview_file)
    expected = {
        "mesh.json", "rig.json", "skin.json", "graphics.bin",
        "texture.bin", "pose.bin", "controls.json",
    }
    assert set(original_entries) == expected | {"manifest.txt"}
    for name in sorted(expected):
        entries = dict(original_entries)
        forged_body = bytearray(entries[name])
        assert forged_body
        forged_body[0] ^= 1
        entries[name] = bytes(forged_body)
        forged_file = tmp_path / ("tampered_" + name.replace(".", "_") + ".rss")
        output_file = tmp_path / ("tampered_" + name.replace(".", "_") + ".rgba")
        forged_file.write_bytes(_entry_bytes(entries))
        result = subprocess.run([
            str(player), "--rss", str(forged_file),
            "0", "0", "-1", str(output_file),
        ], capture_output=True, text=True)
        assert result.returncode != 0, name
        assert "RSS_UV_PREVIEW_ENTRY_SHA256_MISMATCH:" + name in result.stderr
        assert not output_file.exists()


def test_native_rederives_source_color_conflicts_from_two_original_uv_layers(tmp_path):
    player,gfx,uv,poses,arrays,manifest,_=_build(tmp_path)
    # The conflict mask is a COMPILER-derived relation between source view
    # samples, not an independent neural label. A forged one-bit receipt
    # cannot suppress or invent disagreement, even if a caller repacks it.
    source=np.asarray(arrays["texture_source_sample_mask_u8"])
    rgba=np.asarray(arrays["texture_rgba_u8"])
    expected=(source[0].astype(bool)&source[1].astype(bool)&
        np.any(rgba[0]!=rgba[1],axis=-1))
    conflict=np.asarray(arrays["source_view_conflict_u8"])
    assert np.array_equal(conflict,expected.astype(np.uint8))
    width,height=manifest["atlas_size"]
    pixels=width*height
    faces=manifest["face_count"]
    conflict_offset=(
        8+5*4+3*(4+64)+faces*3*2*4+
        2*pixels*4+2*pixels+pixels*4+pixels
    )
    forged=bytearray(uv.read_bytes())
    assert len(forged)>conflict_offset+pixels
    flat=conflict.ravel()
    cell=int(np.flatnonzero(flat==0)[0])
    assert forged[conflict_offset+cell]==0
    forged[conflict_offset+cell]=1
    uv.write_bytes(forged)
    output=tmp_path/"forged_conflict.rgba"
    result=subprocess.run([
        str(player),str(gfx),str(uv),str(poses),
        "0","0","0",str(output),
    ],capture_output=True,text=True)
    assert result.returncode!=0
    assert "RSS_UV_NATIVE_CONFLICT_MASK_DRIFT" in result.stderr
    assert not output.exists()


def test_paged_uv_compiler_to_native_display_preserves_global_depth(tmp_path):
    from dataclasses import replace
    from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
    from compiler.realsas_compiler_core.graphics_runtime_v1 import (
        RuntimeGraphicsV1, RuntimeGraphicsViewV1, runtime_graphics_hash_v1)
    from compiler.rss_vnext.workers.rss_vnext_source_rgb_projection_candidate_v1 import (
        build_raw_source_rgb_image_plane_candidates_v1)
    from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import (
        compile_rss_vnext_uv_texture_pages_v1)
    from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
        encode_native_rss_vnext_uv_pages_v1)
    from tests.compiler.test_rss_vnext_uv_texture_atlas_v1 import _source_mesh_and_samples
    source, base, _ = _source_mesh_and_samples()
    clone = {v.canonical_mesh_vertex_id:"page2_"+v.canonical_mesh_vertex_id
             for v in base.vertices}
    second = tuple(replace(v, canonical_mesh_vertex_id=clone[v.canonical_mesh_vertex_id],
                           source_candidate_vertex_id="page2_"+v.source_candidate_vertex_id,
                           P=tuple(v.P)) for v in base.vertices)
    mesh = replace(base, vertices=base.vertices+second,
                   faces=base.faces+tuple(tuple(clone[i] for i in f) for f in base.faces),
                   edges=base.edges+tuple(tuple(clone[i] for i in e) for e in base.edges))
    mesh = replace(mesh,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(mesh))
    # The two coincident canonical faces are ambiguous source ownership.
    # Neither page may invent original RGB for the other.
    samples,_=build_raw_source_rgb_image_plane_candidates_v1(source=source,mesh=mesh)
    logits=np.tile([12.,-12.,-12.,0.,0.],(len(mesh.vertices),1))
    logits[len(base.vertices):,:3]=[-12.,-12.,12.]
    plan,pages=compile_rss_vnext_uv_texture_pages_v1(
        mesh=mesh,source_rgb_candidates=samples,tile_px=32,page_dimension_px=32,
        graphics_vertex_logits=logits,graphics_scene_content_sha256="d"*64)
    assert plan.page_count==2 and [p.first_global_face_id for p in plan.pages]==[0,1]
    assert all(reopen_rss_vnext_uv_texture_atlas_v1(blob)[1]["global_face_count"]==2
               for blob in pages)
    native=encode_native_rss_vnext_uv_pages_v1(plan=plan,page_atlas_cas=pages)
    assert native.startswith(b"RSUVP001")
    compact_plan,compact_pages=compile_rss_vnext_uv_texture_pages_v1(
        mesh=mesh,source_rgb_candidates=samples,tile_px=32,page_dimension_px=32,
        graphics_vertex_logits=logits,graphics_scene_content_sha256="d"*64,
        adaptive_flat=True)
    assert compact_plan==plan
    compact=encode_native_rss_vnext_uv_pages_v1(plan=compact_plan,page_atlas_cas=compact_pages)
    # Either page may retain a source sample. Exact flat inferred-only
    # charts are eligible, never an observed/generated chart.
    for full,small in zip(pages,compact_pages,strict=True):
        orig,om=reopen_rss_vnext_uv_texture_atlas_v1(full)
        packed,pm=reopen_rss_vnext_uv_texture_atlas_v1(small)
        if not orig["texture_source_sample_mask_u8"].any():
            assert pm["adaptive_reduced_face_count"]==1
            assert pm["adaptive_saved_texels"]==768
            assert pm["atlas_size"]==[16,16]
        assert pm["adaptive_source_quality_qualified"] is False
    with pytest.raises(RuntimeError,match="PAGED_PLAN_DRIFT"):
        encode_native_rss_vnext_uv_pages_v1(plan=plan,page_atlas_cas=pages[::-1])
    with pytest.raises(RuntimeError,match="PAGE_REQUIRES_BOUND_ENVELOPE"):
        encode_native_rss_vnext_uv_v1(
            uv_atlas_cas=pages[0],canonical_mesh_lineage_hash=mesh.mesh_lineage_hash)
    # One runtime graphics state, not a graph or z-buffer per atlas page.
    graphics=RuntimeGraphicsV1(mesh.mesh_lineage_hash,"e"*64,(0,1),("f0","f1"),
        (0,0),(RuntimeGraphicsViewV1(0,(0,1),(0,1),()),),(),"")
    graphics=replace(graphics,runtime_graphics_hash=runtime_graphics_hash_v1(graphics))
    gf=tmp_path/"gfx.bin";gf.write_bytes(encode_runtime_graphics_v1(graphics))
    tf=tmp_path/"pages.bin";tf.write_bytes(native)
    pf=tmp_path/"poses.bin"
    index={v.canonical_mesh_vertex_id:i for i,v in enumerate(mesh.vertices)}
    frames=np.zeros((2,len(mesh.vertices),3),dtype=np.float64)
    for ordinal,face in enumerate(mesh.faces):
        for j,vid in enumerate(face):
            frames[:,index[vid],:2]=[(10,10),(54,10),(10,54)][j]
            frames[:,index[vid],2]=[1+ordinal,2-ordinal]
    pf.write_bytes(_native_pose_bytes(mesh,frames))
    player=tmp_path/"player"
    subprocess.run(["g++","-std=c++17","-O2",str(NATIVE),"-o",str(player)],
                   capture_output=True,text=True,check=True)
    output=tmp_path/"display.rgba"
    for frame,expected in ((0,[255,0,0,255]),(1,[0,0,255,255])):
        run=subprocess.run([str(player),str(gf),str(tf),str(pf),str(frame),"0","-1",
                            str(output),"--presentation=source"],capture_output=True,text=True)
        assert run.returncode==0,run.stderr
        img=np.frombuffer(output.read_bytes(),dtype=np.uint8).reshape(64,64,4)
        assert img[20,20].tolist()==expected
        tf.write_bytes(compact)
        run=subprocess.run([str(player),str(gf),str(tf),str(pf),str(frame),"0","-1",
                            str(output),"--presentation=source"],capture_output=True,text=True)
        assert run.returncode==0,run.stderr
        np.testing.assert_array_equal(
            np.frombuffer(output.read_bytes(),dtype=np.uint8).reshape(64,64,4),img)
        tf.write_bytes(native)
    # Material opacity is independently baked, not derived from density.
    # Both coincident-source faces are inferred-only and half-opaque.
    lattice=np.repeat(np.array([[12.,-12.,-12.,-20.,0.],
                                [-12.,-12.,12.,20.,0.]],dtype=np.float32)[:,None,:],
                      153,axis=1)
    material_plan,material_pages=compile_rss_vnext_uv_texture_pages_v1(
        mesh=mesh,source_rgb_candidates=samples,tile_px=32,page_dimension_px=32,
        graphics_vertex_logits=logits,graphics_scene_content_sha256="d"*64,
        surface_appearance_logits=lattice,surface_appearance_subdivision=16,
        surface_material_opacity_logits=np.zeros((2,153),dtype=np.float32))
    tf.write_bytes(encode_native_rss_vnext_uv_pages_v1(
        plan=material_plan,page_atlas_cas=material_pages))
    for frame,expected in ((0,[170,0,85,192]),(1,[85,0,170,192])):
        run=subprocess.run([str(player),str(gf),str(tf),str(pf),str(frame),"0","-1",
                            str(output),"--presentation=source"],capture_output=True,text=True)
        assert run.returncode==0,run.stderr
        img=np.frombuffer(output.read_bytes(),dtype=np.uint8).reshape(64,64,4)
        np.testing.assert_allclose(img[20,20].astype(int),expected,atol=1,rtol=0)
    import os
    if os.environ.get("RSS_TEST_GL_COMPUTE")=="1":
        gpu=tmp_path/"gpu_player"
        subprocess.run(["g++","-std=c++17","-O2","-DRSS_ENABLE_GL_COMPUTE",
                        str(NATIVE),"-o",str(gpu),"-lEGL","-lGL"],
                       capture_output=True,text=True,check=True)
        check=subprocess.run([str(gpu),"--self-test"],capture_output=True,text=True)
        assert check.returncode==0,check.stderr
        assert "RSS_GPU_RESIDENT_CONSUMER_AND_OVERFLOW_PASS" in check.stdout
        assert "RSS_GPU_EXTERIOR_INK_CONNECTIVITY_PASS" in check.stdout
        assert "RSS_GPU_EXPLICIT_ORDER_AND_DEPTH_PASS" in check.stdout
        assert "RSS_GPU_DENSE_65536_ADDRESS_PASS" in check.stdout
        from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import _archive
        missing,mm=reopen_rss_vnext_uv_texture_atlas_v1(pages[0])
        # An unresolved front triangle must occlude a colored rear triangle,
        # not become a transparent hole. Keep all page lineage identical.
        assert not missing["texture_source_sample_mask_u8"].any()
        missing["neural_rgb_candidate_mask_u8"].fill(0)
        missing["neural_rgb_candidate_rgba_u8"].fill(0)
        missing["neural_rgb_log_uncertainty_f16"].fill(0)
        mm["neural_graphics_color_texel_count"]=0
        missing["manifest_utf8"]=np.frombuffer(
            json.dumps(mm,sort_keys=True,separators=(",",":")).encode(),dtype=np.uint8)
        unknown_native=encode_native_rss_vnext_uv_pages_v1(
            plan=plan,page_atlas_cas=(_archive(missing),pages[1]))
        translucent=encode_native_rss_vnext_uv_pages_v1(
            plan=material_plan,page_atlas_cas=material_pages)
        for blob in (native,compact,translucent,unknown_native):
            tf.write_bytes(blob)
            for frame in (0,1):
                for mode in ("source","ink"):
                    cpu_mask=tmp_path/"cpu_mask.u8"
                    gpu_mask=tmp_path/"gpu_mask.u8"
                    args=[str(gf),str(tf),str(pf),str(frame),"0","-1",str(output)]
                    subprocess.run([str(player),*args,f"--presentation={mode}",
                                    f"--unknown-mask={cpu_mask}"],check=True,capture_output=True)
                    expected=np.frombuffer(output.read_bytes(),dtype=np.uint8).astype(int)
                    run=subprocess.run([str(gpu),*args,f"--presentation=gpu-{mode}",
                                        "--gpu-repeat=3",f"--unknown-mask={gpu_mask}"],
                                       capture_output=True,text=True)
                    assert run.returncode==0,run.stderr
                    assert "RSS_GPU_DISPLAY_CANDIDATE" in run.stdout
                    assert "raw_pixel_witness=0" in run.stdout and "repeat=3" in run.stdout
                    assert "static_texel_bytes=" in run.stdout and "measured_median_ms=" in run.stdout
                    import re
                    dense=int(re.search(r"dense_texel_bytes=(\d+)",run.stdout)[1])
                    resident=int(re.search(r"resident_texel_bytes=(\d+)",run.stdout)[1])
                    assert 0<resident<dense
                    assert f"pose_upload_bytes={len(mesh.vertices)*16} " in run.stdout
                    assert f"opaque_fast_path={int(blob!=translucent)}" in run.stdout
                    if blob==unknown_native:
                        mask=np.frombuffer(gpu_mask.read_bytes(),np.uint8).reshape(64,64)
                        assert mask[20,20]==int(frame==0)

                    actual=np.frombuffer(output.read_bytes(),dtype=np.uint8).astype(int)
                    np.testing.assert_allclose(actual,expected,atol=1,rtol=0)
                    assert gpu_mask.read_bytes()==cpu_mask.read_bytes()
                    assert f"render_readback_bytes={3*(64*64*5+4)}" in run.stdout
                    direct=subprocess.run([str(gpu),*args,
                        f"--presentation=gpu-resident-{mode}","--gpu-repeat=3",
                        f"--unknown-mask={gpu_mask}"],capture_output=True,text=True)
                    assert direct.returncode==0,direct.stderr
                    assert "resident=1" in direct.stdout
                    assert f"gpu_ink={int(mode=='ink')} " in direct.stdout
                    assert "last_cpu_ink_ms=0 " in direct.stdout
                    assert "render_readback_bytes=12 " in direct.stdout
                    assert f"export_readback_bytes={64*64*5} " in direct.stdout
                    np.testing.assert_allclose(
                        np.frombuffer(output.read_bytes(),dtype=np.uint8).astype(int),
                        expected,atol=1,rtol=0)
                    assert gpu_mask.read_bytes()==cpu_mask.read_bytes()
        # Explicit precedence crosses texture pages and remains active for
        # translucent compositing, not just opaque first-hit overrides.
        from dataclasses import replace
        ordered=replace(graphics,views=(replace(graphics.views[0],
            topological_fragment_order=(1,0),order_edges=((1,0),)),))
        ordered=replace(ordered,runtime_graphics_hash=runtime_graphics_hash_v1(ordered))
        gf.write_bytes(encode_runtime_graphics_v1(ordered))
        tf.write_bytes(translucent)
        for frame in (0,1):
            args=[str(gf),str(tf),str(pf),str(frame),"0","-1",str(output)]
            subprocess.run([str(player),*args,"--presentation=source"],check=True,capture_output=True)
            expected=np.frombuffer(output.read_bytes(),np.uint8).astype(int)
            np.testing.assert_allclose(expected.reshape(64,64,4)[20,20],
                                       [85,0,170,192],atol=1,rtol=0)
            got=subprocess.run([str(gpu),*args,"--presentation=gpu-resident-source",
                                "--gpu-repeat=3"],capture_output=True,text=True)
            assert got.returncode==0,got.stderr
            assert "explicit_order=1 " in got.stdout and "opaque_fast_path=0 " in got.stdout
            assert "order_upload_bytes=0 " in got.stdout
            np.testing.assert_allclose(np.frombuffer(output.read_bytes(),np.uint8).astype(int),
                                       expected,atol=1,rtol=0)
        gf.write_bytes(encode_runtime_graphics_v1(graphics))
        # The opt-in GPU route must never silently fall back to CPU.
        unsupported=subprocess.run([str(player),*args,"--presentation=gpu-source"],
                                   capture_output=True,text=True)
        assert unsupported.returncode!=0 and "GPU_BACKEND_NOT_BUILT" in unsupported.stderr
    bad=bytearray(native)
    # Header 8+12+3*68, then the first range start.
    bad[224:228]=struct.pack("<I",1)
    tf.write_bytes(bad)
    run=subprocess.run([str(player),str(gf),str(tf),str(pf),"0","0","-1",
                        str(output),"--presentation=source"],capture_output=True,text=True)
    assert run.returncode!=0 and "PAGED_RANGE" in run.stderr


def test_shared_gpu_texel_storage_exact_block_modes_and_budget(tmp_path):
    exe=tmp_path/"texel-storage"
    probe=Path(__file__).with_name("rss_gpu_texel_storage_probe_v1.cpp")
    run=subprocess.run(["g++","-std=c++17","-O2","-Wall","-Wextra",
        "-I",str(NATIVE.parent),str(probe),"-o",str(exe)],capture_output=True,text=True)
    assert run.returncode==0,run.stderr
    result=subprocess.run([str(exe)],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert "RSS_GPU_TEXEL_STORAGE_PASS" in result.stdout
