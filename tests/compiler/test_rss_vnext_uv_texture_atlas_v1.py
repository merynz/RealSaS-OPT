from __future__ import annotations

from dataclasses import replace
import io
import json

import numpy as np
from PIL import Image
import pytest

from compiler.rss_vnext.workers.rss_vnext_raw_mesh_admission_v1 import (
    admit_raw_two_view_mesh_v1,
)
from compiler.rss_vnext.workers.rss_vnext_source_rgb_projection_candidate_v1 import (
    build_raw_source_rgb_image_plane_candidates_v1,
)
from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import (
    _archive,
    compile_rss_vnext_uv_texture_atlas_v1,
    reopen_rss_vnext_uv_texture_atlas_v1,
)
from tests.compiler.test_rss_vnext_raw_mesh_admission_v1 import (
    _triangle_source_and_scene,
)


def _source_mesh_and_samples():
    source, scene, receipt = _triangle_source_and_scene()
    mesh, _, witness = admit_raw_two_view_mesh_v1(
        source=source, scene=scene, receipt=receipt,
        scene_digest="c" * 64,
    )
    assert mesh is not None and witness["source_static_silhouette_qualified"]
    samples, _ = build_raw_source_rgb_image_plane_candidates_v1(
        source=source, mesh=mesh,
    )
    return source, mesh, samples


def test_canonical_mesh_faces_have_stable_uv_charts_and_original_texture_layers():
    _, mesh, samples = _source_mesh_and_samples()
    body, manifest = compile_rss_vnext_uv_texture_atlas_v1(
        source_rgb_candidates=samples, mesh=mesh,
    )
    body2, manifest2 = compile_rss_vnext_uv_texture_atlas_v1(
        source_rgb_candidates=samples, mesh=mesh,
    )
    assert body == body2 and manifest == manifest2
    arrays, reopened = reopen_rss_vnext_uv_texture_atlas_v1(body)
    assert manifest == reopened
    assert manifest["canonical_mesh_lineage_hash"] == mesh.mesh_lineage_hash
    assert manifest["face_count"] == len(mesh.faces) == 1
    assert arrays["face_chart_xywh_i32"].shape == (1, 4)
    assert arrays["face_vertex_uv_f32"].shape == (1, 3, 2)
    assert arrays["texture_rgba_u8"].shape[0] == 2
    assert arrays["texture_source_sample_mask_u8"].sum() > 30
    asserted_colors = arrays["texture_rgba_u8"][
        arrays["texture_source_sample_mask_u8"] == 1
    ]
    assert (asserted_colors == [180, 35, 15, 255]).all()
    assert not arrays["source_view_conflict_u8"].any()
    assert manifest["source_view_color_texel_counts"][0] > 0
    assert manifest["source_view_color_texel_counts"][1] > 0
    assert manifest["source_3d_surface_ownership_verified"] is False
    assert manifest["pose_conditioned_occlusion_qualified"] is False
    assert manifest["draw_order_is_not_texture_atlas_authority"] is True
    assert manifest["unfilled_texture_texels_are_unknown"] is True


def test_opposite_original_view_colors_are_preserved_without_silent_blend():
    source, mesh, _ = _source_mesh_and_samples()
    with Image.open(io.BytesIO(source.original_files[1])) as image:
        back = np.asarray(image.convert("RGBA")).copy()
    back[:, :, :3] = [25, 65, 195]
    out = io.BytesIO()
    Image.fromarray(back, "RGBA").save(out, "PNG")
    source = replace(source, original_files=(source.original_files[0], out.getvalue()))
    sample_data, _ = build_raw_source_rgb_image_plane_candidates_v1(
        source=source, mesh=mesh,
    )
    atlas, meta = compile_rss_vnext_uv_texture_atlas_v1(
        source_rgb_candidates=sample_data, mesh=mesh,
    )
    arrays, _ = reopen_rss_vnext_uv_texture_atlas_v1(atlas)
    texture = arrays["texture_rgba_u8"]
    masks = arrays["texture_source_sample_mask_u8"]
    assert (texture[0, masks[0] == 1] == [180, 35, 15, 255]).all()
    assert (texture[1, masks[1] == 1] == [25, 65, 195, 255]).all()
    assert meta["source_view_conflict_texel_count"] > 0
    assert (arrays["source_view_conflict_u8"] == 1).sum() > 0
    assert meta["inferred_surface_texture_completion_performed"] is False


def test_uv_reopen_does_not_accept_rehashed_fake_source_ownership():
    _, mesh, samples = _source_mesh_and_samples()
    body, _ = compile_rss_vnext_uv_texture_atlas_v1(
        source_rgb_candidates=samples, mesh=mesh,
    )
    with np.load(io.BytesIO(body), allow_pickle=False) as archive:
        arrays = {k: archive[k] for k in archive.files}
    manifest = json.loads(arrays["manifest_utf8"].tobytes().decode("utf-8"))
    manifest["source_3d_surface_ownership_verified"] = True
    arrays["manifest_utf8"] = np.frombuffer(
        json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode(),
        dtype=np.uint8,
    ).copy()
    with pytest.raises(RuntimeError, match="FALSE_AUTHORITY"):
        reopen_rss_vnext_uv_texture_atlas_v1(_archive(arrays))


def test_texture_atlas_refuses_same_source_samples_with_different_mesh_hash():
    _, mesh, samples = _source_mesh_and_samples()
    mesh = replace(mesh, mesh_lineage_hash="f" * 64)
    with pytest.raises(RuntimeError, match="CANONICAL_MESH_HASH_DRIFT"):
        compile_rss_vnext_uv_texture_atlas_v1(
            source_rgb_candidates=samples, mesh=mesh,
        )



def test_large_generic_mesh_uv_atlas_degrades_texel_resolution_not_product_availability():
    from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import (
        _packing, MAX_DIMENSION,
    )
    high_sample_count = 96 * 96
    tile, columns, width, height = _packing(4096, high_sample_count)
    assert tile == 32
    assert columns == 64
    assert (width, height) == (2048, 2048)
    assert width <= MAX_DIMENSION and height <= MAX_DIMENSION
    assert _packing(1, high_sample_count)[0] == 96
    assert _packing(100, 24 * 24)[0] == 24


def test_same_scene_graphics_and_semantic_heads_have_distinct_visible_consequences():
    """Changing ONLY Semantic changes candidate face-layer selection, never
    original RGB, neural RGB, UV topology, or source ownership authority."""
    _, mesh, samples = _source_mesh_and_samples()
    n = len(mesh.vertices)
    graphics = np.tile(np.array([0.1, -0.4, 0.7, -1.0, 0.2]), (n, 1))
    semantic0 = np.tile(np.array([8.0, -8.0, -8.0, -8.0]), (n, 1))
    semantic2 = np.tile(np.array([-8.0, -8.0, 8.0, -8.0]), (n, 1))
    kwargs = {
        "source_rgb_candidates": samples,
        "mesh": mesh,
        "graphics_vertex_logits": graphics,
        "graphics_scene_content_sha256": "a" * 64,
        "presentation_role_schema_id":
            "RSS.vNext.SemanticPresentationRoles.FourWayResearch.v1",
    }
    old_atlas,old_meta = compile_rss_vnext_uv_texture_atlas_v1(
        **kwargs, presentation_role_vertex_logits=semantic0,
    )
    new_atlas,new_meta = compile_rss_vnext_uv_texture_atlas_v1(
        **kwargs, presentation_role_vertex_logits=semantic2,
    )
    old,old_receipt = reopen_rss_vnext_uv_texture_atlas_v1(old_atlas)
    new,new_receipt = reopen_rss_vnext_uv_texture_atlas_v1(new_atlas)
    assert old_meta == old_receipt and new_meta == new_receipt
    assert old_meta["schema"].endswith("v2")
    assert old["face_presentation_role_primary_u8"].tolist() == [0]
    assert new["face_presentation_role_primary_u8"].tolist() == [2]
    assert old_meta["semantic_role_sublayer_is_model_candidate_not_source_truth"]
    assert old_meta["source_3d_surface_ownership_verified"] is False
    assert old_meta["pose_conditioned_occlusion_qualified"] is False
    assert old_meta["neural_graphics_rgb_is_inferred_not_observed"]
    for key in (
        "texture_rgba_u8", "texture_source_sample_mask_u8",
        "source_view_conflict_u8", "neural_rgb_candidate_rgba_u8",
        "neural_rgb_candidate_mask_u8", "neural_rgb_log_uncertainty_f16",
        "face_vertex_uv_f32", "face_chart_xywh_i32",
    ):
        assert np.array_equal(old[key],new[key]),key
    assert old_meta["neural_graphics_logits_sha256"] == new_meta[
        "neural_graphics_logits_sha256"
    ]
    assert old_meta["semantic_face_probability_sha256"] != new_meta[
        "semantic_face_probability_sha256"
    ]
    assert old_atlas != new_atlas


def test_semantic_source_unknown_abstention_and_rehashed_face_label_tamper():
    _, mesh, samples = _source_mesh_and_samples()
    n = len(mesh.vertices)
    graphics = np.zeros((n,5),dtype=np.float64)
    # Uniform role likelihood cannot justify any *single* drawable role.
    uniform = np.zeros((n,4),dtype=np.float64)
    atlas,meta = compile_rss_vnext_uv_texture_atlas_v1(
        source_rgb_candidates=samples,mesh=mesh,
        graphics_vertex_logits=graphics,
        graphics_scene_content_sha256="a"*64,
        presentation_role_vertex_logits=uniform,
        presentation_role_schema_id="RSS.FourWayResearch.v1",
    )
    arrays, receipt = reopen_rss_vnext_uv_texture_atlas_v1(atlas)
    assert arrays["face_presentation_role_primary_u8"].tolist()==[255]
    assert meta["semantic_face_abstention_count"]==1
    assert meta["semantic_role_sublayer_never_overrides_original_rgba"] is True
    # The tamperer rearchives and recomputes the archive CAS, but the
    # renderer-facing role must be causally determined by the K probabilities.
    forged={key:value.copy() for key,value in arrays.items()}
    forged["face_presentation_role_primary_u8"][0]=0
    with pytest.raises(RuntimeError,match="SEMANTIC_ROLE_SELECTION_DRIFT"):
        reopen_rss_vnext_uv_texture_atlas_v1(_archive(forged))
    forged={key:value.copy() for key,value in arrays.items()}
    receipt=dict(receipt, semantic_role_sublayer_never_overrides_original_rgba=False)
    forged["manifest_utf8"]=np.frombuffer(
        json.dumps(receipt,sort_keys=True,separators=(",",":")).encode(),dtype=np.uint8,
    ).copy()
    with pytest.raises(RuntimeError,match="FALSE_AUTHORITY"):
        reopen_rss_vnext_uv_texture_atlas_v1(_archive(forged))


def test_semantic_cannot_be_unbound_from_graphics_scene_or_role_schema():
    _, mesh, samples = _source_mesh_and_samples()
    n=len(mesh.vertices)
    with pytest.raises(RuntimeError,match="SEMANTIC_GRAPHICS_SHARED_H_REQUIRED"):
        compile_rss_vnext_uv_texture_atlas_v1(
            source_rgb_candidates=samples,mesh=mesh,
            presentation_role_vertex_logits=np.zeros((n,4)),
            presentation_role_schema_id="roles.v1",
        )
    with pytest.raises(RuntimeError,match="SEMANTIC_VERTEX_ABI"):
        compile_rss_vnext_uv_texture_atlas_v1(
            source_rgb_candidates=samples,mesh=mesh,
            graphics_vertex_logits=np.zeros((n,5)),
            graphics_scene_content_sha256="a"*64,
            presentation_role_vertex_logits=np.full((n,4),np.nan),
            presentation_role_schema_id="roles.v1",
        )


def test_same_h_semantic_roles_change_face_sublayer_without_changing_rgb():
    _, mesh, samples = _source_mesh_and_samples()
    n = len(mesh.vertices)
    graphics = np.zeros((n, 5), dtype=np.float32)
    graphics[:, :3] = [2., -1., 0.25]
    role0 = np.tile(
        np.asarray([[9., -9., -9., -9.]], dtype=np.float32), (n, 1)
    )
    role2 = np.tile(
        np.asarray([[-9., -9., 9., -9.]], dtype=np.float32), (n, 1)
    )
    kwargs = {
        "source_rgb_candidates":samples,
        "mesh":mesh,
        "graphics_vertex_logits":graphics,
        "graphics_scene_content_sha256":"a" * 64,
        "presentation_role_schema_id":
            "RSS.vNext.SemanticPresentationRoles.FourWayResearch.v1",
    }
    atlas0, meta0 = compile_rss_vnext_uv_texture_atlas_v1(
        **kwargs, presentation_role_vertex_logits=role0,
    )
    atlas2, meta2 = compile_rss_vnext_uv_texture_atlas_v1(
        **kwargs, presentation_role_vertex_logits=role2,
    )
    a, _ = reopen_rss_vnext_uv_texture_atlas_v1(atlas0)
    b, _ = reopen_rss_vnext_uv_texture_atlas_v1(atlas2)
    assert not np.array_equal(
        a["face_presentation_role_primary_u8"],
        b["face_presentation_role_primary_u8"],
    )
    assert a["face_presentation_role_primary_u8"].tolist() == [0]
    assert b["face_presentation_role_primary_u8"].tolist() == [2]
    assert not np.array_equal(
        a["face_presentation_role_probabilities_f32"],
        b["face_presentation_role_probabilities_f32"],
    )
    # Semantic controls candidate strata, NEVER source pixels, inferred RGB,
    # atlas chart topology, alpha, appearance or source 3D ownership.
    for field in (
        "texture_rgba_u8", "texture_source_sample_mask_u8",
        "source_view_conflict_u8", "neural_rgb_candidate_rgba_u8",
        "neural_rgb_candidate_mask_u8", "face_vertex_uv_f32",
    ):
        assert np.array_equal(a[field], b[field]), field
    assert meta0["semantic_role_sublayer_is_model_candidate_not_source_truth"]
    assert meta2["source_3d_surface_ownership_verified"] is False
    assert meta2["pose_conditioned_occlusion_qualified"] is False
    assert meta2["product_revision_minted"] is False
    assert atlas0 != atlas2
    assert atlas0 == compile_rss_vnext_uv_texture_atlas_v1(
        **kwargs, presentation_role_vertex_logits=role0,
    )[0]


def test_same_h_semantic_role_abstention_cannot_be_promoted_by_rehashed_cas():
    _, mesh, samples = _source_mesh_and_samples()
    n=len(mesh.vertices)
    graphics=np.zeros((n, 5),dtype=np.float32)
    uniform=np.zeros((n, 4),dtype=np.float32)
    atlas, meta=compile_rss_vnext_uv_texture_atlas_v1(
        source_rgb_candidates=samples, mesh=mesh,
        graphics_vertex_logits=graphics,
        graphics_scene_content_sha256="b"*64,
        presentation_role_vertex_logits=uniform,
        presentation_role_schema_id=
            "RSS.vNext.SemanticPresentationRoles.FourWayResearch.v1",
    )
    arrays, reopened=reopen_rss_vnext_uv_texture_atlas_v1(atlas)
    assert arrays["face_presentation_role_primary_u8"].tolist()==[255]
    assert reopened["semantic_face_abstention_count"]==1
    # Tamper with the role assignment while preserving all binary/receipt
    # framing: the decoder must independently recompute the candidate.
    arrays["face_presentation_role_primary_u8"][0]=1
    with pytest.raises(RuntimeError,match="SEMANTIC_ROLE_SELECTION_DRIFT"):
        reopen_rss_vnext_uv_texture_atlas_v1(_archive(arrays))
    # Even a rehashed manifest cannot manufacture source ownership.
    arrays["face_presentation_role_primary_u8"][0]=255
    fake=json.loads(arrays["manifest_utf8"].tobytes())
    fake["source_3d_surface_ownership_verified"]=True
    arrays["manifest_utf8"]=np.frombuffer(
        json.dumps(fake,sort_keys=True,separators=(",",":")).encode(),
        dtype=np.uint8,
    ).copy()
    with pytest.raises(RuntimeError,match="FALSE_AUTHORITY"):
        reopen_rss_vnext_uv_texture_atlas_v1(_archive(arrays))


def test_semantic_role_field_requires_same_h_graphics_and_source_lineage():
    _, mesh, samples=_source_mesh_and_samples()
    roles=np.ones((len(mesh.vertices),4),dtype=np.float32)
    with pytest.raises(RuntimeError,match="SEMANTIC_GRAPHICS_SHARED_H_REQUIRED"):
        compile_rss_vnext_uv_texture_atlas_v1(
            source_rgb_candidates=samples,mesh=mesh,
            presentation_role_vertex_logits=roles,
            presentation_role_schema_id="role-v1",
        )
    with pytest.raises(RuntimeError,match="SEMANTIC_VERTEX_ABI"):
        compile_rss_vnext_uv_texture_atlas_v1(
            source_rgb_candidates=samples,mesh=mesh,
            graphics_vertex_logits=np.ones((len(mesh.vertices),5)),
            graphics_scene_content_sha256="a"*64,
            presentation_role_vertex_logits=np.ones(
                (len(mesh.vertices)-1,4),dtype=np.float32,
            ),
            presentation_role_schema_id="role-v1",
        )


def test_face_interior_lattice_bakes_detail_without_changing_original_samples():
    from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
        compile_product_uv_candidate_v1,reopen_product_uv_pages_v1,encode_product_native_uv_v1)
    _,mesh,samples=_source_mesh_and_samples()
    n=16
    logits=np.zeros((len(mesh.vertices),5),dtype=np.float32)
    # All vertex values are zero, yet actual face-interior sample values
    # represent a distinct continuous feature. No geometry changes.
    values=np.array([[12*(i/n)*(j/n),0,0,0,0]
                     for j in range(n+1) for i in range(n+1-j)],dtype=np.float32)[None]
    args=dict(source_rgb_candidates=samples,mesh=mesh,graphics_vertex_logits=logits,
              graphics_scene_content_sha256="a"*64)
    old,_=compile_rss_vnext_uv_texture_atlas_v1(**args)
    new,meta=compile_rss_vnext_uv_texture_atlas_v1(
        **args,surface_appearance_logits=values,surface_appearance_subdivision=n)
    a,_=reopen_rss_vnext_uv_texture_atlas_v1(old)
    b,_=reopen_rss_vnext_uv_texture_atlas_v1(new)
    for key in ("texture_rgba_u8","texture_source_sample_mask_u8",
                "source_view_conflict_u8","face_vertex_uv_f32"):
        np.testing.assert_array_equal(a[key],b[key])
    mask=b["neural_rgb_candidate_mask_u8"]==1
    assert a["neural_rgb_candidate_rgba_u8"][mask,0].max()==128
    assert b["neural_rgb_candidate_rgba_u8"][mask,0].max()>200
    assert meta["surface_appearance_source_authority"] is False
    paged,pmeta=compile_product_uv_candidate_v1(
        **args,paged=True,surface_appearance_logits=values,surface_appearance_subdivision=n)
    plan,pages,summary=reopen_product_uv_pages_v1(paged)
    assert pmeta==summary and summary["surface_appearance_logits_sha256"]==meta["surface_appearance_logits_sha256"]
    native,_=encode_product_native_uv_v1(
        uv_atlas_cas=paged,canonical_mesh_lineage_hash=mesh.mesh_lineage_hash)
    assert native.startswith(b"RSUVP001")
    forged=dict(b)
    invalid={**meta,"surface_appearance_source_authority":True}
    forged["manifest_utf8"]=np.frombuffer(json.dumps(invalid).encode(),dtype=np.uint8)
    with pytest.raises(RuntimeError,match="SURFACE_APPEARANCE_MANIFEST"):
        reopen_rss_vnext_uv_texture_atlas_v1(_archive(forged))


def test_flat_uv_compaction_protects_source_generated_and_nonconstant_faces():
    from compiler.rss_vnext.workers.rss_vnext_uv_flat_compaction_v1 import (
        compact_flat_inferred_page_v1,validate_compacted_page_v1,_triangle,_uv)
    # Six baseline charts: source, generated, varying inferred, flat,
    # empty, flat. Full-resolution charts must be copied, not rebaked.
    w,h=96,64
    charts=np.array([(i%3*32,i//3*32,32,32) for i in range(6)],dtype=np.int32)
    arrays={
        "face_chart_xywh_i32":charts,"face_vertex_uv_f32":_uv(charts,w,h),
        "texture_rgba_u8":np.zeros((2,h,w,4),np.uint8),
        "texture_source_sample_mask_u8":np.zeros((2,h,w),np.uint8),
        "source_view_conflict_u8":np.zeros((h,w),np.uint8),
        "neural_rgb_candidate_rgba_u8":np.zeros((h,w,4),np.uint8),
        "neural_rgb_candidate_mask_u8":np.zeros((h,w),np.uint8),
        "neural_rgb_log_uncertainty_f16":np.zeros((h,w),np.float16),
        "generated_rgb_candidate_rgba_u8":np.zeros((h,w,4),np.uint8),
        "generated_rgb_candidate_mask_u8":np.zeros((h,w),np.uint8),
        "generated_rgb_candidate_confidence_u8":np.zeros((h,w),np.uint8),
        "generated_rgb_candidate_view_u8":np.full((h,w),255,np.uint8),
    }
    tri=_triangle(32)
    for i in (0,1,2,3,5):
        x,y,_,_=charts[i]
        arrays["neural_rgb_candidate_mask_u8"][y:y+32,x:x+32][tri]=1
        arrays["neural_rgb_candidate_rgba_u8"][y:y+32,x:x+32][tri]=[10,20,30,255]
    arrays["texture_source_sample_mask_u8"][0,2,2]=1
    arrays["texture_rgba_u8"][0,2,2]=[0,0,0,255]
    arrays["generated_rgb_candidate_mask_u8"][2,34]=1
    arrays["generated_rgb_candidate_rgba_u8"][2,34]=[255,0,0,255]
    arrays["generated_rgb_candidate_confidence_u8"][2,34]=255
    arrays["generated_rgb_candidate_view_u8"][2,34]=0
    arrays["neural_rgb_candidate_rgba_u8"][2,66]=[255,0,0,255]
    meta={"face_tile_size":32,"page_plan_sha256":"a"*64,"atlas_size":[w,h]}
    packed,receipt=compact_flat_inferred_page_v1(arrays,meta)
    assert receipt["adaptive_reduced_face_count"]==3
    assert receipt["adaptive_saved_texels"]>0
    assert packed["face_chart_xywh_i32"][:,2].tolist()==[32,32,32,16,16,16]
    for face in range(3):
        x,y,s,_=charts[face]
        xx,yy,ss,_=packed["face_chart_xywh_i32"][face]
        for k in ("texture_rgba_u8","texture_source_sample_mask_u8",
                  "generated_rgb_candidate_rgba_u8","generated_rgb_candidate_view_u8",
                  "neural_rgb_candidate_rgba_u8","neural_rgb_candidate_mask_u8"):
            a,b=arrays[k],packed[k]
            if k.startswith("texture_"):
                np.testing.assert_array_equal(a[:,y:y+s,x:x+s],b[:,yy:yy+ss,xx:xx+ss])
            else:
                np.testing.assert_array_equal(a[y:y+s,x:x+s],b[yy:yy+ss,xx:xx+ss])
    x,y,_,_=packed["face_chart_xywh_i32"][3]
    forged=dict(packed)
    forged["texture_source_sample_mask_u8"]=packed["texture_source_sample_mask_u8"].copy()
    forged["texture_source_sample_mask_u8"][0,y+2,x+2]=1
    with pytest.raises(RuntimeError,match="LAYOUT_OR_EVIDENCE"):
        validate_compacted_page_v1(forged,receipt)
    with pytest.raises(RuntimeError,match="MANIFEST"):
        validate_compacted_page_v1(packed,{**receipt,"adaptive_source_quality_qualified":True})


def test_explicit_surface_material_opacity_bakes_without_reinterpreting_density_or_source_alpha():
    from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
        compile_product_uv_candidate_v1,reopen_product_uv_pages_v1,encode_product_native_uv_v1)
    _,mesh,samples=_source_mesh_and_samples()
    n=16
    logits=np.zeros((len(mesh.vertices),5),dtype=np.float32)
    values=np.zeros((len(mesh.faces),(n+1)*(n+2)//2,5),dtype=np.float32)
    # Density may be extreme without changing surface alpha.
    values[...,3]=-20.
    args=dict(source_rgb_candidates=samples,mesh=mesh,graphics_vertex_logits=logits,
              graphics_scene_content_sha256="a"*64,surface_appearance_logits=values,
              surface_appearance_subdivision=n)
    base,_=compile_rss_vnext_uv_texture_atlas_v1(**args)
    material=np.zeros(values.shape[:2],dtype=np.float32)
    output,meta=compile_rss_vnext_uv_texture_atlas_v1(
        **args,surface_material_opacity_logits=material)
    a,_=reopen_rss_vnext_uv_texture_atlas_v1(base)
    b,_=reopen_rss_vnext_uv_texture_atlas_v1(output)
    for key in ("texture_rgba_u8","texture_source_sample_mask_u8",
                "source_view_conflict_u8","face_vertex_uv_f32"):
        np.testing.assert_array_equal(a[key],b[key])
    mask=b["neural_rgb_candidate_mask_u8"]==1
    assert mask.any()
    assert np.all(a["neural_rgb_candidate_rgba_u8"][mask,3]==255)
    assert np.all(b["neural_rgb_candidate_rgba_u8"][mask,3]==128)
    assert meta["surface_material_opacity_source_authority"] is False
    assert meta["surface_material_opacity_inferred_layer_only"] is True
    pages,pmeta=compile_product_uv_candidate_v1(
        **args,paged=True,surface_material_opacity_logits=material)
    _,_,summary=reopen_product_uv_pages_v1(pages)
    assert summary==pmeta
    assert summary["surface_material_opacity_logits_sha256"]==meta["surface_material_opacity_logits_sha256"]
    native,_=encode_product_native_uv_v1(
        uv_atlas_cas=pages,canonical_mesh_lineage_hash=mesh.mesh_lineage_hash)
    assert native.startswith(b"RSUVP001")
    with pytest.raises(RuntimeError,match="MATERIAL_OPACITY_ABI"):
        compile_rss_vnext_uv_texture_atlas_v1(**args,surface_material_opacity_logits=material[:,:-1])


def test_detail_allocation_reinvests_flat_budget_in_actual_H_residual():
    from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import canonical_mesh_lineage_hash_v1
    from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
        compile_product_uv_candidate_v1,reopen_product_uv_pages_v1,encode_product_native_uv_v1)
    from compiler.rss_vnext.workers.rss_vnext_uv_detail_allocation_v1 import (
        allocate_detail_page_v1,validate_detail_page_v1)
    source,base,_=_source_mesh_and_samples()
    verts=[];faces=[];edges=[]
    for k in range(64):
        clone={v.canonical_mesh_vertex_id:f"detail_{k}_"+v.canonical_mesh_vertex_id
               for v in base.vertices}
        verts.extend(replace(v,canonical_mesh_vertex_id=clone[v.canonical_mesh_vertex_id],
                             source_candidate_vertex_id=f"detail_{k}_"+v.source_candidate_vertex_id)
                     for v in base.vertices)
        faces.extend(tuple(clone[i] for i in f) for f in base.faces)
        edges.extend(tuple(clone[i] for i in e) for e in base.edges)
    mesh=replace(base,vertices=tuple(verts),faces=tuple(faces),edges=tuple(edges))
    mesh=replace(mesh,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(mesh))
    samples,_=build_raw_source_rgb_image_plane_candidates_v1(source=source,mesh=mesh)
    n=16
    field=np.zeros((64,153,5),np.float32)
    field[0,:,0]=[4*(-1)**(i+j) for j in range(n+1) for i in range(n+1-j)]
    # A second varying field will be explicitly protected below.
    field[1,:,0]=field[0,:,0]
    kwargs=dict(mesh=mesh,source_rgb_candidates=samples,
                graphics_vertex_logits=np.zeros((len(mesh.vertices),5),np.float32),
                graphics_scene_content_sha256="e"*64,
                surface_appearance_logits=field,surface_appearance_subdivision=n,paged=True)
    baseline,_=compile_product_uv_candidate_v1(**kwargs)
    plan,pages,_=reopen_product_uv_pages_v1(baseline)
    old,meta=reopen_rss_vnext_uv_texture_atlas_v1(pages[0])
    assert not old["texture_source_sample_mask_u8"].any()
    candidate,summary=compile_product_uv_candidate_v1(**kwargs,adaptive_detail=True)
    assert compile_product_uv_candidate_v1(**kwargs,adaptive_detail=True)==(candidate,summary)
    _,packed_pages,reopened=reopen_product_uv_pages_v1(candidate)
    packed,pm=reopen_rss_vnext_uv_texture_atlas_v1(packed_pages[0])
    assert summary==reopened
    assert pm["detail_upgraded_face_count"]==2
    assert pm["adaptive_reduced_face_count"]==62
    assert pm["detail_accepted_residual_after_sum"]<.8*pm["detail_accepted_residual_before_sum"]
    assert pm["adaptive_saved_texels"]>=0
    assert packed["face_chart_xywh_i32"][:,2].tolist()==[64,64]+[16]*62
    native,_=encode_product_native_uv_v1(uv_atlas_cas=candidate,
                                         canonical_mesh_lineage_hash=mesh.mesh_lineage_hash)
    assert native.startswith(b"RSUVP001")
    # Protected observed chart must remain an exact 32px copy even when
    # its H residual is high. Independent replay owns the residual claim.
    x,y,s,_=old["face_chart_xywh_i32"][1]
    old["texture_source_sample_mask_u8"][0,y+2,x+2]=1
    old["texture_rgba_u8"][0,y+2,x+2]=[10,20,30,255]
    out,receipt=allocate_detail_page_v1(old,meta,field,n)
    xx,yy,ss,_=out["face_chart_xywh_i32"][1]
    assert ss==32
    np.testing.assert_array_equal(out["texture_rgba_u8"][:,yy:yy+ss,xx:xx+ss],
                                  old["texture_rgba_u8"][:,y:y+s,x:x+s])
    assert receipt["detail_upgraded_face_count"]==1
    with pytest.raises(RuntimeError,match="UV_DETAIL_LAYOUT_OR_EVIDENCE"):
        validate_detail_page_v1(out,{**receipt,"detail_accepted_residual_after_sum":
                                    receipt["detail_accepted_residual_before_sum"]})


def test_material_addressed_appearance_policy_survives_uv_pages_and_source_pixels():
    from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
        compile_product_uv_candidate_v1,reopen_product_uv_pages_v1,encode_product_native_uv_v1)
    from models.rss_vnext.surface_appearance_lattice_v1 import MATERIAL_POLICY,MATERIAL_OPACITY_POLICY
    _,mesh,samples=_source_mesh_and_samples()
    n=16
    values=np.zeros((len(mesh.faces),(n+1)*(n+2)//2,5),dtype=np.float32)
    values[...,0]=3.
    opacity=np.full(values.shape[:2],-1.,dtype=np.float32)
    args=dict(source_rgb_candidates=samples,mesh=mesh,
        graphics_vertex_logits=np.zeros((len(mesh.vertices),5),dtype=np.float32),
        graphics_scene_content_sha256="a"*64,surface_appearance_logits=values,
        surface_appearance_subdivision=n,surface_material_opacity_logits=opacity)
    old,_=compile_rss_vnext_uv_texture_atlas_v1(**args)
    blob,meta=compile_rss_vnext_uv_texture_atlas_v1(**args,surface_appearance_policy=MATERIAL_POLICY)
    a,_=reopen_rss_vnext_uv_texture_atlas_v1(old)
    b,_=reopen_rss_vnext_uv_texture_atlas_v1(blob)
    for key in ("texture_rgba_u8","texture_source_sample_mask_u8","face_vertex_uv_f32",
                "neural_rgb_candidate_rgba_u8","neural_rgb_candidate_mask_u8"):
        np.testing.assert_array_equal(a[key],b[key])
    assert meta["surface_appearance_policy"]==MATERIAL_POLICY
    assert meta["surface_material_opacity_policy"]==MATERIAL_OPACITY_POLICY
    assert not meta["surface_appearance_source_authority"]
    assert not meta["surface_material_opacity_source_authority"]
    pages,pmeta=compile_product_uv_candidate_v1(**args,paged=True,
        surface_appearance_policy=MATERIAL_POLICY)
    _,_,summary=reopen_product_uv_pages_v1(pages)
    assert pmeta==summary and summary["surface_appearance_policy"]==MATERIAL_POLICY
    native,_=encode_product_native_uv_v1(uv_atlas_cas=pages,
        canonical_mesh_lineage_hash=mesh.mesh_lineage_hash)
    assert native.startswith(b"RSUVP001")
