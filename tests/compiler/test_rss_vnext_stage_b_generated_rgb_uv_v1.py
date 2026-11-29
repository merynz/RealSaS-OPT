from __future__ import annotations

"""Real Stage B predicted six-view RGB reaches canonical UV and C++ transport.

Only original source pixels may carry original authority. These are generated
candidate colors, never source RGB / source occlusion / ProductProof.
"""
import io
import json
from hashlib import sha256

import numpy as np
import pytest

from compiler.rss_vnext.workers.rss_vnext_generated_rgb_uv_donor_v1 import (
    project_generated_views_to_canonical_uv_v1,
)
from compiler.rss_vnext.workers.rss_vnext_uv_texture_atlas_v1 import (
    _archive, compile_rss_vnext_uv_texture_atlas_v1,
    reopen_rss_vnext_uv_texture_atlas_v1,
)
from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import (
    encode_native_rss_vnext_uv_v1,
)
from tests.compiler.test_rss_vnext_uv_texture_atlas_v1 import (
    _source_mesh_and_samples,
)


def _virtual_cameras(*, extent: float = 2.0):
    cameras = np.zeros((1, 6, 13), dtype=np.float32)
    for i, az in enumerate((-90., -45., 0., 45., 90., 180.)):
        angle = np.radians(az)
        radial = np.array(
            (np.sin(angle), 0., np.cos(angle)), dtype=np.float32,
        )
        right = np.array(
            (-np.cos(angle), 0., np.sin(angle)), dtype=np.float32,
        )
        cameras[0,i,0:3] = radial * 3.
        cameras[0,i,3:6] = right
        cameras[0,i,7] = 1.
        cameras[0,i,9:12] = -radial
        cameras[0,i,12] = extent
    return cameras


def _predicted_views():
    rgba = np.ones((1, 6, 4, 96, 96), dtype=np.float32)
    rgba[:, :, :3] = 0.
    rgba[:, :, 0] = .05
    rgba[:, :, 1] = .25
    rgba[:, :, 2] = .80
    rgba[:, :, 3] = 1.
    return rgba


def _kwargs():
    _, mesh, source_pixels = _source_mesh_and_samples()
    return dict(
        source_rgb_candidates=source_pixels,
        mesh=mesh,
        generated_view_rgba=_predicted_views(),
        generated_virtual_cameras=_virtual_cameras(),
        generated_views_content_sha256="d"*64,
        generated_source_binding_sha256=(
            __import__(
                "compiler.rss_vnext.workers.rss_vnext_source_rgb_projection_candidate_v1",
                fromlist=["decode_raw_source_rgb_image_plane_candidates_v1"],
            ).decode_raw_source_rgb_image_plane_candidates_v1(
                source_pixels,
            )[1]["source_binding_sha256"]
        ),
    )


def test_stage_b_generated_rgb_candidate_is_third_provenance_layer_without_source_promotion():
    kwargs = _kwargs()
    mesh = kwargs["mesh"]
    a,manifest = compile_rss_vnext_uv_texture_atlas_v1(**kwargs)
    b,_ = compile_rss_vnext_uv_texture_atlas_v1(**kwargs)
    assert a == b
    arrays,opened = reopen_rss_vnext_uv_texture_atlas_v1(a)
    assert opened == manifest
    assert manifest["schema"].endswith(".v3")
    assert manifest["generated_rgb_uv_donor_present"] is True
    assert manifest["generated_view_count"] == 6
    assert manifest["generated_views_are_original_observations"] is False
    assert manifest["generated_rgb_source_presentation_parity_qualified"] is False
    mask = arrays["generated_rgb_candidate_mask_u8"]
    rgba = arrays["generated_rgb_candidate_rgba_u8"]
    assert mask.sum() > 0
    assert (rgba[mask==1] == [13,64,204,255]).all()
    original = arrays["texture_source_sample_mask_u8"]
    assert not np.any(mask & (original[0] | original[1]))
    assert (arrays["generated_rgb_candidate_view_u8"][mask==1] < 6).all()
    assert (arrays["generated_rgb_candidate_view_u8"][mask==0] == 255).all()
    native = encode_native_rss_vnext_uv_v1(
        uv_atlas_cas=a,
        canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
    )
    assert native.startswith(b"RSUVT003")
    assert int.from_bytes(native[8:12], "little") == 3


def test_stage_b_donor_refuses_camera_source_or_rehashed_authority_forgery():
    kwargs = _kwargs()
    with pytest.raises(RuntimeError, match="GENERATED_CAS_OR_SOURCE_BINDING"):
        compile_rss_vnext_uv_texture_atlas_v1(
            **{**kwargs,"generated_source_binding_sha256":"0"*64},
        )
    with pytest.raises(RuntimeError, match="REPEATED_PREDICTED_CAMERA"):
        cameras = kwargs["generated_virtual_cameras"].copy()
        cameras[0,1] = cameras[0,0]
        compile_rss_vnext_uv_texture_atlas_v1(
            **{**kwargs,"generated_virtual_cameras":cameras},
        )
    native,manifest = compile_rss_vnext_uv_texture_atlas_v1(**kwargs)
    with np.load(io.BytesIO(native),allow_pickle=False) as archive:
        arrays = {k:archive[k].copy() for k in archive.files}
    forged = json.loads(arrays["manifest_utf8"].tobytes().decode())
    forged["generated_views_are_original_observations"] = True
    arrays["manifest_utf8"] = np.frombuffer(
        json.dumps(forged,sort_keys=True,separators=(",",":")).encode(),
        dtype=np.uint8,
    ).copy()
    with pytest.raises(RuntimeError, match="GENERATED_FALSE_AUTHORITY"):
        reopen_rss_vnext_uv_texture_atlas_v1(_archive(arrays))


def test_projector_source_texels_never_overwritten_even_if_generated_is_full_alpha():
    kwargs=_kwargs()
    mesh=kwargs["mesh"]
    plain,_=compile_rss_vnext_uv_texture_atlas_v1(
        source_rgb_candidates=kwargs["source_rgb_candidates"],mesh=mesh,
    )
    arrays,_=reopen_rss_vnext_uv_texture_atlas_v1(plain)
    faceidx={v.canonical_mesh_vertex_id:i for i,v in enumerate(mesh.vertices)}
    out,metrics=project_generated_views_to_canonical_uv_v1(
        vertex_xyz=np.asarray([v.P for v in mesh.vertices]),
        face_indices=np.asarray([
            [faceidx[j] for j in face] for face in mesh.faces
        ],dtype=np.int64),
        charts=arrays["face_chart_xywh_i32"],
        source_mask=arrays["texture_source_sample_mask_u8"],
        generated_rgba=kwargs["generated_view_rgba"],
        generated_cameras=kwargs["generated_virtual_cameras"],
    )
    mask=out["generated_rgb_candidate_mask_u8"]
    source=arrays["texture_source_sample_mask_u8"]
    assert not np.any(mask & (source[0]|source[1]))
    assert metrics["generated_rgb_texture_surface_ownership_qualified"] is False


def test_generated_uv_page_never_ignores_competing_face_on_another_page():
    # Two coincident faces on separate pages. A local page alone appears
    # visible; global ownership must abstain on all same-depth samples.
    xyz=np.array([[-.5,-.5,0.],[.5,-.5,0.],[-.5,.5,0.]])
    faces=np.array([[0,1,2],[0,1,2]],dtype=np.int64)
    kwargs=dict(vertex_xyz=xyz,face_indices=faces[:1],
                charts=np.array([[0,0,32,32]],dtype=np.int32),
                source_mask=np.zeros((2,32,32),dtype=np.uint8),
                generated_rgba=_predicted_views(),generated_cameras=_virtual_cameras())
    isolated,_=project_generated_views_to_canonical_uv_v1(**kwargs)
    assert isolated["generated_rgb_candidate_mask_u8"].any()
    for first in (0,1):
        paged,metrics=project_generated_views_to_canonical_uv_v1(
            **kwargs,global_face_indices=faces,first_global_face=first)
        assert not paged["generated_rgb_candidate_mask_u8"].any()
        assert metrics["generated_sample_occluded_or_ambiguous"]>0
    with pytest.raises(RuntimeError,match="GLOBAL_FACE_ADDRESS"):
        project_generated_views_to_canonical_uv_v1(
            **kwargs,global_face_indices=faces,first_global_face=2)


def test_paged_visibility_cache_matches_uncached_results_and_bounds_work():
    from compiler.rss_vnext.workers.rss_vnext_generated_rgb_uv_donor_v1 import (
        _PagedVisibilityCacheV1,
    )
    xyz=np.array([[-.5,-.5,0.],[.5,-.5,0.],[-.5,.5,0.],
                  [-.5,-.5,.2],[.5,-.5,.2],[-.5,.5,.2]])
    faces=np.array([[0,1,2],[3,4,5]],dtype=np.int64)
    common=dict(vertex_xyz=xyz,global_face_indices=faces,
                charts=np.array([[0,0,32,32]],dtype=np.int32),
                source_mask=np.zeros((2,32,32),dtype=np.uint8),
                generated_rgba=_predicted_views(),generated_cameras=_virtual_cameras())
    cache=_PagedVisibilityCacheV1()
    for i in range(2):
        args=dict(**common,face_indices=faces[i:i+1],first_global_face=i)
        expected,metrics=project_generated_views_to_canonical_uv_v1(**args)
        actual,got=project_generated_views_to_canonical_uv_v1(**args,_visibility_cache=cache)
        assert got==metrics
        for key in expected:
            np.testing.assert_array_equal(expected[key],actual[key])
    assert cache.build_count==6 and cache.hit_count==6
    assert cache.bytes_used==6*96*96*12
    tiny=_PagedVisibilityCacheV1(byte_budget=0)
    for i in range(2):
        args=dict(**common,face_indices=faces[i:i+1],first_global_face=i)
        expected,metrics=project_generated_views_to_canonical_uv_v1(**args)
        actual,got=project_generated_views_to_canonical_uv_v1(**args,_visibility_cache=tiny)
        assert got==metrics
        for key in expected:
            np.testing.assert_array_equal(expected[key],actual[key])
    assert tiny.build_count==12 and tiny.hit_count==0 and tiny.bytes_used==0
    changed=xyz.copy();changed[0,0]+=.1
    with pytest.raises(RuntimeError,match="CACHE_BINDING_DRIFT"):
        project_generated_views_to_canonical_uv_v1(
            **{**common,"vertex_xyz":changed},face_indices=faces[:1],
            _visibility_cache=cache)
