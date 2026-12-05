from __future__ import annotations

"""One stable mesh-addressed UV domain, two distinct original RGB layers.

This compiler operation starts ONLY from the original-source image-plane
candidate CAS, not a new model prediction or a second source projection. It
builds independent per-face UV charts and samples original RGBA into two
distinct view layers. Source colors that conflict in the same UV texel are
NOT blended. Uncovered texels remain UNKNOWN; the projection is based on a
fitted, uncalibrated camera hypothesis. Graphics controls presentation and
draw order independently of this texture carrier.
"""

from hashlib import sha256
import io
import json
import math
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np

from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
    CanonicalMeshIR, canonical_mesh_lineage_hash_v1,
    validate_canonical_mesh_domain_v1,
)
from .rss_vnext_source_rgb_projection_candidate_v1 import (
    decode_raw_source_rgb_image_plane_candidates_v1,
)

SCHEMA = "RealSaS.RSSvNext.MeshUVTextureAtlasCandidate.v1"
SEMANTIC_SCHEMA = "RealSaS.RSSvNext.MeshUVTextureAtlasCandidate.v2"
GENERATED_SCHEMA = "RealSaS.RSSvNext.MeshUVTextureAtlasCandidate.v3"
ROLE_MIN_WIN_PROB = 0.5
ROLE_MIN_MARGIN = 0.1
ARTIFACT_TYPE = "RealSaS.RSSvNextMeshUVTextureAtlasCandidate"
MAX_DIMENSION = 2048
MAX_FACES = 4096
MAX_ARTIFACT_BYTES = 96 * 1024 * 1024
_TILE_OPTIONS = (16, 24, 32, 48, 64, 96)
_GUTTER = 2
_KEYS = frozenset({
    "manifest_utf8",
    "texture_rgba_u8",
    "texture_source_sample_mask_u8",
    "source_view_conflict_u8",
    "face_chart_xywh_i32",
    "face_vertex_uv_f32",
    "face_source_sample_counts_i32",
    "neural_rgb_candidate_rgba_u8",
    "neural_rgb_candidate_mask_u8",
    "neural_rgb_log_uncertainty_f16",
})
_GENERATED_KEYS = frozenset({
    "generated_rgb_candidate_rgba_u8",
    "generated_rgb_candidate_mask_u8",
    "generated_rgb_candidate_confidence_u8",
    "generated_rgb_candidate_view_u8",
})
_ROLE_KEYS = frozenset({
    "face_presentation_role_probabilities_f32",
    "face_presentation_role_primary_u8",
})


def _packing(number_of_faces: int, max_face_samples: int):
    if not 1 <= number_of_faces <= MAX_FACES:
        raise RuntimeError("TEXTURE_ATLAS_FACE_RESOURCE_LIMIT")
    preferred = min(_TILE_OPTIONS[-1], max(_TILE_OPTIONS[0], math.ceil(math.sqrt(max_face_samples))))
    # Prefer observed texel density, but large generic morphologies must
    # gracefully downshift chart size instead of failing solely because a
    # preferred 96px face tile cannot fit the 2048px resource budget.
    choices = [side for side in _TILE_OPTIONS if side >= preferred]
    choices += [side for side in reversed(_TILE_OPTIONS) if side < preferred]
    for side in choices:
        per_row = min(math.ceil(math.sqrt(number_of_faces)), MAX_DIMENSION // side)
        if per_row <= 0:
            continue
        rows = math.ceil(number_of_faces / per_row)
        width, height = per_row * side, rows * side
        if height <= MAX_DIMENSION:
            return side, per_row, width, height
    raise RuntimeError("TEXTURE_ATLAS_DIMENSION_RESOURCE_LIMIT")


def _archive(arrays: dict[str, np.ndarray]) -> bytes:
    out = io.BytesIO()
    with ZipFile(out, "w") as archive:
        if set(arrays) not in (
            _KEYS, _KEYS | _ROLE_KEYS,
            _KEYS | _GENERATED_KEYS,
            _KEYS | _ROLE_KEYS | _GENERATED_KEYS,
        ):
            raise RuntimeError("TEXTURE_ATLAS_ARRAY_SCHEMA")
        for name, array in sorted(arrays.items()):
            if array.dtype.hasobject:
                raise RuntimeError("TEXTURE_ATLAS_OBJECT_DTYPE_FORBIDDEN")
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, array, allow_pickle=False)
            info = ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, buffer.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=6)
    packed = out.getvalue()
    if not 1 <= len(packed) <= MAX_ARTIFACT_BYTES:
        raise RuntimeError("TEXTURE_ATLAS_CAS_BUDGET")
    return packed


def _lattice_texel_weights_v1(n: int, bary: np.ndarray):
    """Piecewise-linear interpolation of actually queried face-interior logits.

    The triangular sample lattice is not a render mesh. It only defines a
    continuous appearance approximation on the existing canonical face.
    """
    u=np.clip(bary[...,1]*n,0.,float(n))
    v=np.clip(bary[...,2]*n,0.,float(n)-u)
    i=np.minimum(np.floor(u).astype(np.int64),n-1)
    j=np.minimum(np.floor(v).astype(np.int64),n-1)
    # On the hypotenuse pick a valid adjacent cell.
    j=np.minimum(j,n-1-i)
    x,y=u-i,v-j
    upper=(x+y>1.+1.e-10)&(i+j<n-1)
    def idx(a,b):
        return b*(n+1)-b*(b-1)//2+a
    a=idx(i,j)
    b=idx(i+1,j)
    c=idx(i,j+1)
    d=idx(i+1,np.minimum(j+1,n-i-1))
    indices=np.stack((np.where(upper,d,a),b,c),axis=-1)
    weights=np.stack((np.where(upper,x+y-1.,1.-x-y),
                      np.where(upper,1.-y,x),
                      np.where(upper,1.-x,y)),axis=-1)
    return indices,weights


def compile_rss_vnext_uv_texture_atlas_v1(
    *, source_rgb_candidates: bytes, mesh: CanonicalMeshIR,
    graphics_vertex_logits: np.ndarray | None = None,
    graphics_scene_content_sha256: str | None = None,
    surface_appearance_logits: np.ndarray | None = None,
    surface_appearance_subdivision: int | None = None,
    surface_appearance_policy: str | None = None,
    surface_material_opacity_logits: np.ndarray | None = None,
    presentation_role_vertex_logits: np.ndarray | None = None,
    presentation_role_schema_id: str | None = None,
    generated_view_rgba: np.ndarray | None = None,
    generated_virtual_cameras: np.ndarray | None = None,
    generated_views_content_sha256: str | None = None,
    generated_source_binding_sha256: str | None = None,
    _page_plan=None, _page_index: int | None = None, _visibility_cache=None,
    _adaptive_flat: bool = False, _adaptive_detail: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    if (type(_adaptive_flat) is not bool or type(_adaptive_detail) is not bool
        or ((_adaptive_flat or _adaptive_detail) and _page_plan is None)
        or (_adaptive_flat and _adaptive_detail)):
        raise RuntimeError("UV_FLAT_COMPACTION_PAGED_ONLY")
    validate_canonical_mesh_domain_v1(mesh)
    if mesh.mesh_lineage_hash != canonical_mesh_lineage_hash_v1(mesh):
        raise RuntimeError("TEXTURE_ATLAS_CANONICAL_MESH_HASH_DRIFT")
    samples, original = decode_raw_source_rgb_image_plane_candidates_v1(
        source_rgb_candidates,
    )
    face_count = len(mesh.faces)
    if (
        original["mesh_lineage_hash"] != mesh.mesh_lineage_hash
        or original["mesh_face_count"] != face_count
    ):
        raise RuntimeError("TEXTURE_ATLAS_SOURCE_SAMPLE_MESH_DRIFT")
    global_face_count = face_count
    first_global_face = 0
    page = None
    if _page_plan is not None:
        from .rss_vnext_uv_page_plan_v1 import qualify_canonical_uv_page_plan_v1
        qualify_canonical_uv_page_plan_v1(_page_plan)
        if (
            _page_plan.canonical_mesh_lineage_hash != mesh.mesh_lineage_hash
            or _page_plan.global_face_count != global_face_count
            or type(_page_index) is not int
            or not 0 <= _page_index < _page_plan.page_count
            or len({p.face_tile_px for p in _page_plan.pages}) != 1
        ):
            raise RuntimeError("TEXTURE_ATLAS_PAGE_PLAN_PARENT")
        page = _page_plan.pages[_page_index]
        first_global_face = page.first_global_face_id
        face_count = page.face_count
    elif _page_index is not None:
        raise RuntimeError("TEXTURE_ATLAS_PAGE_PLAN_REQUIRED")
    has_generated_rgb = generated_view_rgba is not None
    if has_generated_rgb:
        if (
            generated_virtual_cameras is None
            or type(generated_views_content_sha256) is not str
            or len(generated_views_content_sha256) != 64
            or any(c not in "0123456789abcdef"
                   for c in generated_views_content_sha256)
            or generated_source_binding_sha256 != original["source_binding_sha256"]
        ):
            raise RuntimeError("TEXTURE_ATLAS_GENERATED_CAS_OR_SOURCE_BINDING")
    elif any(value is not None for value in (
        generated_virtual_cameras, generated_views_content_sha256,
        generated_source_binding_sha256,
    )):
        raise RuntimeError("TEXTURE_ATLAS_GENERATED_INPUT_PAIR_REQUIRED")
    has_neural_field = graphics_vertex_logits is not None
    if has_neural_field:
        graphics_vertex_logits = np.asarray(graphics_vertex_logits)
        if (
            graphics_vertex_logits.ndim != 2
            or graphics_vertex_logits.shape[0] != len(mesh.vertices)
            or graphics_vertex_logits.shape[1] < 5
            or not np.isfinite(graphics_vertex_logits).all()
            or type(graphics_scene_content_sha256) is not str
            or len(graphics_scene_content_sha256) != 64
            or any(x not in "0123456789abcdef"
                   for x in graphics_scene_content_sha256)
        ):
            raise RuntimeError("TEXTURE_ATLAS_NEURAL_GRAPHICS_FIELD_ABI")
        vertex_logits = graphics_vertex_logits.astype(np.float64)
    elif graphics_scene_content_sha256 is not None:
        raise RuntimeError("TEXTURE_ATLAS_NEURAL_GRAPHICS_UNBOUND_SCENE")
    surface_lattice=surface_appearance_logits is not None
    legacy_policy="SHARED_H_TRIANGULAR_SURFACE_LATTICE_V1"
    material_policy="MATERIAL_ADDRESSED_TRIANGULAR_SURFACE_LATTICE_V1"
    appearance_policy=surface_appearance_policy or legacy_policy
    if appearance_policy not in (legacy_policy,material_policy) or (
        not surface_lattice and surface_appearance_policy is not None):
        raise RuntimeError("TEXTURE_ATLAS_SURFACE_APPEARANCE_POLICY")
    material_addressed=appearance_policy==material_policy
    if surface_lattice:
        n=surface_appearance_subdivision
        lattice=np.asarray(surface_appearance_logits)
        if (not has_neural_field or type(n) is not int or n not in (2,4,8,16)
            or lattice.shape!=(global_face_count,(n+1)*(n+2)//2,5)
            or lattice.shape[0]*lattice.shape[1]>1048576
            or lattice.dtype!=np.float32 or not np.isfinite(lattice).all()):
            raise RuntimeError("TEXTURE_ATLAS_SURFACE_APPEARANCE_ABI")
        lattice_digest=sha256(lattice.tobytes(order="C")).hexdigest()
        local_lattice=lattice[first_global_face:first_global_face+face_count]
    elif surface_appearance_subdivision is not None:
        raise RuntimeError("TEXTURE_ATLAS_SURFACE_APPEARANCE_PAIR")
    material=surface_material_opacity_logits is not None
    if material:
        opacity=np.asarray(surface_material_opacity_logits)
        if (not surface_lattice or opacity.shape!=lattice.shape[:2]
            or opacity.dtype!=np.float32 or not np.isfinite(opacity).all()):
            raise RuntimeError("TEXTURE_ATLAS_MATERIAL_OPACITY_ABI")
        opacity_digest=sha256(opacity.tobytes(order="C")).hexdigest()
        local_opacity=opacity[first_global_face:first_global_face+face_count]
    # The Semantic presentation head and Graphics RGB head are distinct
    # projections of ONE source-bound H(x). Their roles must not be conflated:
    # role=secondary/focal/primary/covering is NOT opacity, source-visible,
    # material ownership, attachment or compositor z-order authority.
    # Consume the Semantic field into a face-addressed *candidate sublayer*;
    # it only influences pixels when the UI explicitly requests that role.
    has_presentation_roles = presentation_role_vertex_logits is not None
    if has_presentation_roles:
        if (
            not has_neural_field
            or type(presentation_role_schema_id) is not str
            or not 1 <= len(presentation_role_schema_id) <= 192
            or any(ord(c) < 32 or ord(c) > 126 for c in presentation_role_schema_id)
        ):
            raise RuntimeError("TEXTURE_ATLAS_SEMANTIC_GRAPHICS_SHARED_H_REQUIRED")
        roles = np.asarray(presentation_role_vertex_logits)
        if (
            roles.ndim != 2 or roles.shape[0] != len(mesh.vertices)
            or not 2 <= roles.shape[1] <= 16
            or not np.isfinite(roles).all()
        ):
            raise RuntimeError("TEXTURE_ATLAS_SEMANTIC_VERTEX_ABI")
        roles = roles.astype(np.float64, copy=False)
        # Softmax BEFORE face aggregation: never mistake a logit average for
        # measured drawable identity, and retain the full K-way distribution.
        shifted = roles - roles.max(axis=1, keepdims=True)
        exp = np.exp(np.clip(shifted, -80., 0.))
        vertex_role_probs = exp / exp.sum(axis=1, keepdims=True)
    elif presentation_role_schema_id is not None:
        raise RuntimeError("TEXTURE_ATLAS_SEMANTIC_SCHEMA_WITHOUT_EVIDENCE")

    index = {vertex.canonical_mesh_vertex_id: i
             for i, vertex in enumerate(mesh.vertices)}
    face_indices = np.array([
        [index[k] for k in face] for face in mesh.faces
    ], dtype=np.int64)
    global_face_indices = face_indices
    if page is not None:
        face_indices = face_indices[first_global_face:first_global_face+face_count]
    face_role_probs = None
    face_role_primary = None
    if has_presentation_roles:
        face_role_probs = vertex_role_probs[face_indices].mean(axis=1).astype(
            "<f4", copy=False,
        )
        if not np.isfinite(face_role_probs).all():
            raise RuntimeError("TEXTURE_ATLAS_SEMANTIC_FACE_NONFINITE")
        ranks = np.argsort(-face_role_probs, axis=-1, kind="stable")
        top = np.take_along_axis(face_role_probs, ranks[:, 0:1], axis=-1)[:, 0]
        second = np.take_along_axis(face_role_probs, ranks[:, 1:2], axis=-1)[:, 0]
        face_role_primary = np.where(
            (top >= ROLE_MIN_WIN_PROB)
            & ((top-second) >= ROLE_MIN_MARGIN),
            ranks[:, 0], 255,
        ).astype(np.uint8)
        # Unknown roles are not default-negative face masks. They remain
        # visible in the ordinary complete puppet raster.
    sample_faces = samples["face_index_i32"]
    sample_views = samples["view_index_u8"]
    sample_rgba = samples["source_rgba_u8"]
    sample_bary = samples["barycentric_f32"].astype(np.float64)
    pixel_xy = samples["pixel_xy_u16"]
    if page is not None:
        selected = ((sample_faces >= first_global_face) &
                    (sample_faces < first_global_face + face_count))
        sample_faces = sample_faces[selected] - first_global_face
        sample_views, sample_rgba = sample_views[selected], sample_rgba[selected]
        sample_bary, pixel_xy = sample_bary[selected], pixel_xy[selected]
    per_face = np.bincount(sample_faces, minlength=face_count)
    if page is None:
        side, columns, width, height = _packing(face_count, int(per_face.max(initial=0)))
    else:
        side, width, height = page.face_tile_px, page.atlas_width_px, page.atlas_height_px
        columns = width // side
    charts = np.zeros((face_count, 4), dtype=np.int32)
    uv = np.zeros((face_count, 3, 2), dtype=np.float32)
    counts = np.zeros((face_count, 2), dtype=np.int32)
    inner = side - 2 * _GUTTER - 1
    neural_texture = np.zeros((height, width, 4), dtype=np.uint8)
    neural_mask = np.zeros((height, width), dtype=np.uint8)
    neural_log_uncertainty = np.zeros((height, width), dtype=np.float16)
    local_uv_axis = np.arange(inner + 1, dtype=np.float64) / inner
    uu, vv = np.meshgrid(local_uv_axis, local_uv_axis, indexing="xy")
    in_triangle = (uu + vv <= 1. + 1.e-12)
    texel_bary = np.stack((1. - uu - vv, uu, vv), axis=-1)
    if surface_lattice:
        lattice_idx,lattice_weights=_lattice_texel_weights_v1(n,texel_bary)
    for face in range(face_count):
        ox = (face % columns) * side
        oy = (face // columns) * side
        charts[face] = (ox, oy, side, side)
        x0, y0 = ox + _GUTTER, oy + _GUTTER
        uv[face, 0] = ((x0 + .5) / width, (y0 + .5) / height)
        uv[face, 1] = ((x0 + inner + .5) / width, (y0 + .5) / height)
        uv[face, 2] = ((x0 + .5) / width, (y0 + inner + .5) / height)
        if has_neural_field:
            # RGB logits 0:3, density logit 3, log uncertainty 4;
            # same unified H(x) that proposed TESSA/AXIS/MIRA topology.
            # These are inferred color candidates for UV completion,
            # never original observed pixels or source visibility.
            if surface_lattice:
                interpolated=np.einsum("...k,...kc->...c",
                    lattice_weights,local_lattice[face,lattice_idx])
            else:
                interpolated = np.einsum(
                    "abc,cd->abd", texel_bary,
                    vertex_logits[face_indices[face], :],
                )
            rgb = 1. / (1. + np.exp(-np.clip(interpolated[:, :, :3], -30., 30.)))
            if material:
                alpha_logits=np.einsum("...k,...k->...",
                    lattice_weights,local_opacity[face,lattice_idx])
                alpha=np.rint(255./(1.+np.exp(-np.clip(alpha_logits,-30.,30.)))).astype(np.uint8)[...,None]
            else:
                alpha=np.full((inner + 1,inner + 1,1),255,dtype=np.uint8)
            rgba = np.concatenate(
                (np.rint(rgb * 255.).astype(np.uint8),alpha),
                axis=-1,
            )
            destination = neural_texture[y0:y0 + inner + 1, x0:x0 + inner + 1]
            destination[in_triangle] = rgba[in_triangle]
            neural_mask[y0:y0 + inner + 1, x0:x0 + inner + 1][in_triangle] = 1
            uncertainty = np.clip(interpolated[:, :, 4], -20., 20.).astype(np.float16)
            neural_log_uncertainty[
                y0:y0 + inner + 1, x0:x0 + inner + 1
            ][in_triangle] = uncertainty[in_triangle]

    texture = np.zeros((2, height, width, 4), dtype=np.uint8)
    has_color = np.zeros((2, height, width), dtype=np.uint8)
    conflicts = np.zeros((height, width), dtype=np.uint8)
    if len(sample_faces):
        ox = (sample_faces % columns) * side + _GUTTER
        oy = (sample_faces // columns) * side + _GUTTER
        u = sample_bary[:, 1].copy()
        v = sample_bary[:, 2].copy()
        if (
            not np.isfinite(u).all() or not np.isfinite(v).all()
            or np.any(u < -1.e-4) or np.any(v < -1.e-4)
            or np.any(u + v > 1.0001)
        ):
            raise RuntimeError("TEXTURE_ATLAS_BARYCENTRIC_DOMAIN_INVALID")
        x_local = np.rint(np.clip(u, 0., 1.) * inner).astype(np.int32)
        y_local = np.rint(np.clip(v, 0., 1.) * inner).astype(np.int32)
        x = ox + x_local
        y = oy + y_local
        target_bary_u = x_local / inner
        target_bary_v = y_local / inner
        sqdist = (u - target_bary_u)**2 + (v - target_bary_v)**2
        flat = ((sample_views.astype(np.int64) * height + y) * width + x)
        # A texel may receive many original pixels. Use the nearest barycentric
        # pixel, breaking ties by original pixel Y then X, never mixing colors.
        order = np.lexsort((
            pixel_xy[:, 0], pixel_xy[:, 1], sqdist, flat,
        ))
        selected = order[np.concatenate((
            [True], flat[order][1:] != flat[order][:-1],
        ))]
        vy, yy, xx = sample_views[selected], y[selected], x[selected]
        texture[vy, yy, xx] = sample_rgba[selected]
        has_color[vy, yy, xx] = 1
        np.add.at(counts, (sample_faces, sample_views.astype(np.int32)), 1)
        both = (has_color[0] == 1) & (has_color[1] == 1)
        conflicts[both] = np.any(texture[0, both] != texture[1, both], axis=-1)
    generated_candidate = {}
    generated_metrics = {}
    if has_generated_rgb:
        from .rss_vnext_generated_rgb_uv_donor_v1 import (
            project_generated_views_to_canonical_uv_v1,
        )
        generated_candidate, generated_metrics = (
            project_generated_views_to_canonical_uv_v1(
                vertex_xyz=np.asarray([row.P for row in mesh.vertices],
                                      dtype=np.float64),
                face_indices=face_indices,
                charts=charts,
                source_mask=has_color,
                generated_rgba=generated_view_rgba,
                generated_cameras=generated_virtual_cameras,
                global_face_indices=global_face_indices if page is not None else None,
                first_global_face=first_global_face,
                _visibility_cache=_visibility_cache,
            )
        )
    n_known = [int(has_color[i].sum()) for i in range(2)]
    n_conflicts = int(conflicts.sum())
    manifest = {
        "schema": (
            GENERATED_SCHEMA if has_generated_rgb
            else SEMANTIC_SCHEMA if has_presentation_roles else SCHEMA
        ),
        "generated_rgb_uv_donor_present": bool(has_generated_rgb),
        "generated_views_content_sha256": (
            generated_views_content_sha256 if has_generated_rgb else None
        ),
        "generated_views_are_original_observations": False,
        "generated_rgb_never_overwrites_original_texels": True,
        "generated_rgb_cannot_mint_source_visibility": True,
        **generated_metrics,
        "semantic_role_sublayer_is_model_candidate_not_source_truth": bool(has_presentation_roles),
        "semantic_role_sublayer_never_overrides_original_rgba": True,
        "semantic_role_sublayer_does_not_assert_visibility_or_draw_order": True,
        "semantic_role_schema_id": (
            presentation_role_schema_id if has_presentation_roles else None
        ),
        "semantic_role_count": (
            int(face_role_probs.shape[-1]) if has_presentation_roles else 0
        ),
        "semantic_role_selection_policy": (
            "FACE_MEAN_VERTEX_SOFTMAX_ARGMAX_WITH_ABSTENTION_V1"
            if has_presentation_roles else "UNAVAILABLE"
        ),
        "semantic_role_min_win_probability": (
            ROLE_MIN_WIN_PROB if has_presentation_roles else None
        ),
        "semantic_role_min_margin": (
            ROLE_MIN_MARGIN if has_presentation_roles else None
        ),
        "semantic_face_probability_sha256": (
            sha256(face_role_probs.tobytes(order="C")).hexdigest()
            if has_presentation_roles else None
        ),
        "semantic_face_abstention_count": (
            int(np.count_nonzero(face_role_primary == 255))
            if has_presentation_roles else None
        ),
        "canonical_mesh_lineage_hash": mesh.mesh_lineage_hash,
        "original_rgb_candidate_sha256": sha256(source_rgb_candidates).hexdigest(),
        "original_source_binding_sha256": original["source_binding_sha256"],
        "face_count": face_count,
        "chart_policy": "FACE_LOCAL_BARYCENTRIC_DISCONTINUOUS_UV_CHART_V1",
        "atlas_size": [width, height],
        "face_tile_size": side,
        "requested_face_tile_size": min(
            _TILE_OPTIONS[-1],
            max(_TILE_OPTIONS[0], math.ceil(math.sqrt(int(per_face.max(initial=0))))),
        ),
        "texel_density_limited_by_atlas_budget": (
            side < min(_TILE_OPTIONS[-1],
                       max(_TILE_OPTIONS[0],
                           math.ceil(math.sqrt(int(per_face.max(initial=0))))))
        ),
        "per_face_chart_gutter_px": _GUTTER,
        "source_view_count": len(original["view_summaries"]),
        "view_color_layer_provenance": "OBSERVED_RGBA_WITH_FITTED_CAMERA_FACE_ASSOCIATION",
        "source_view_color_texel_counts": n_known,
        "source_view_conflict_texel_count": n_conflicts,
        "source_rgb_values_from_original_files": True,
        "source_to_face_correspondence_camera_hypothesis": True,
        "inferred_surface_texture_completion_performed": bool(has_neural_field),
        "neural_graphics_field_source": (
            "SAME_UNIFIED_H_TESSA_VERTEX_GRAPHICS_LOGITS"
            if has_neural_field else "UNAVAILABLE_NO_NEURAL_COMPLETION"
        ),
        "neural_graphics_scene_content_sha256": graphics_scene_content_sha256,
        "neural_graphics_logits_sha256": (
            sha256(np.asarray(graphics_vertex_logits).tobytes(order="C")).hexdigest()
            if has_neural_field else None
        ),
        "neural_graphics_color_texel_count": int(neural_mask.sum()),
        "neural_graphics_rgb_is_inferred_not_observed": True,
        "neural_graphics_untrained_checkpoint_may_be_invalid": True,
        "neural_completion_never_overwrites_original_rgb_layers": True,
        "source_3d_surface_ownership_verified": False,
        "draw_order_is_not_texture_atlas_authority": True,
        "pose_conditioned_occlusion_qualified": False,
        "native_renderer_texture_parity_qualified": False,
        "unfilled_texture_texels_are_unknown": True,
        "canonical_uv_topology_is_mesh_face_addressed": True,
        "product_revision_minted": False,
    }
    if surface_lattice:
        manifest.update({
            "neural_graphics_field_source":("MATERIAL_ADDRESSED_FACE_INTERIOR_LATTICE"
                if material_addressed else "SAME_UNIFIED_H_FACE_INTERIOR_LATTICE"),
            "surface_appearance_policy":appearance_policy,
            "surface_appearance_subdivision":n,
            "surface_appearance_logits_sha256":lattice_digest,
            "surface_appearance_source_authority":False,
        })
    if material:
        manifest.update({
            "surface_material_opacity_policy":("MATERIAL_ADDRESSED_SURFACE_OPACITY_V1"
                if material_addressed else "SAME_H_SURFACE_MATERIAL_OPACITY_PREVIEW_V1"),
            "surface_material_opacity_logits_sha256":opacity_digest,
            "surface_material_opacity_source_authority":False,
            "surface_material_opacity_inferred_layer_only":True,
        })
    if page is not None:
        manifest.update({
            "page_plan_sha256": _page_plan.plan_sha256,
            "page_index": _page_index,
            "first_global_face_id": first_global_face,
            "global_face_count": global_face_count,
            "page_count": _page_plan.page_count,
            "page_is_not_component_or_draw_order": True,
            "global_generated_occlusion": bool(has_generated_rgb),
        })
    manifest_buf = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    arrays = {
        "manifest_utf8": np.frombuffer(manifest_buf, dtype=np.uint8).copy(),
        "texture_rgba_u8": texture,
        "texture_source_sample_mask_u8": has_color,
        "source_view_conflict_u8": conflicts,
        "face_chart_xywh_i32": charts,
        "face_vertex_uv_f32": uv,
        "face_source_sample_counts_i32": counts,
        "neural_rgb_candidate_rgba_u8": neural_texture,
        "neural_rgb_candidate_mask_u8": neural_mask,
        "neural_rgb_log_uncertainty_f16": neural_log_uncertainty,
    }
    if has_generated_rgb:
        arrays.update(generated_candidate)
    if has_presentation_roles:
        arrays["face_presentation_role_probabilities_f32"] = np.ascontiguousarray(
            face_role_probs, dtype="<f4",
        )
        arrays["face_presentation_role_primary_u8"] = np.ascontiguousarray(
            face_role_primary, dtype=np.uint8,
        )
    if _adaptive_flat or _adaptive_detail:
        if _adaptive_detail:
            from .rss_vnext_uv_detail_allocation_v1 import allocate_detail_page_v1
            arrays,manifest=allocate_detail_page_v1(arrays,manifest,
                local_lattice if surface_lattice else None,
                n if surface_lattice else None,local_opacity if material else None)
        else:
            from .rss_vnext_uv_flat_compaction_v1 import compact_flat_inferred_page_v1
            arrays,manifest=compact_flat_inferred_page_v1(arrays,manifest)
        arrays["manifest_utf8"]=np.frombuffer(json.dumps(manifest,sort_keys=True,
            separators=(",", ":"),allow_nan=False).encode("utf-8"),dtype=np.uint8).copy()
    return _archive(arrays), manifest


def compile_rss_vnext_uv_texture_pages_v1(
    *, mesh: CanonicalMeshIR, source_rgb_candidates: bytes,
    tile_px: int = 32, page_dimension_px: int = 1024, adaptive_flat: bool = False,
    adaptive_detail: bool = False, **kwargs,
):
    """Bake every page from the SAME global mesh and source sample archive.

    No mesh partition/reindex, no per-page visibility authority. A fixed
    explicitly requested texel density is used across pages. This is a
    bounded candidate producer; downstream ProductProof remains separate.
    """
    from .rss_vnext_uv_page_plan_v1 import plan_canonical_uv_pages_v1, MAX_GLOBAL_PREVIEW_FACES
    if (len(mesh.faces) > MAX_GLOBAL_PREVIEW_FACES or page_dimension_px > 1024
            or tile_px not in _TILE_OPTIONS or type(adaptive_flat) is not bool
            or type(adaptive_detail) is not bool or (adaptive_flat and adaptive_detail)
             or ((adaptive_flat or adaptive_detail) and tile_px!=32)):
        raise RuntimeError("TEXTURE_ATLAS_PAGED_PRODUCER_BUDGET")
    plan = plan_canonical_uv_pages_v1(
        canonical_mesh_lineage_hash=mesh.mesh_lineage_hash,
        face_count=len(mesh.faces), tile_px=tile_px,
        page_dimension_px=page_dimension_px,
    )
    # Each RSUVT003 pixel costs up to 25 bytes before archive overhead.
    # Fail explicitly rather than silently downsample.
    if sum(p.atlas_width_px*p.atlas_height_px*25 + p.face_count*96 + 512
           for p in plan.pages) > 512*1024*1024:
        raise RuntimeError("TEXTURE_ATLAS_PAGED_TOTAL_BUDGET")
    from .rss_vnext_generated_rgb_uv_donor_v1 import _PagedVisibilityCacheV1
    visibility_cache=_PagedVisibilityCacheV1() if plan.page_count>1 else None
    pages = tuple(compile_rss_vnext_uv_texture_atlas_v1(
        mesh=mesh, source_rgb_candidates=source_rgb_candidates,
        _page_plan=plan, _page_index=i, _visibility_cache=visibility_cache,
        _adaptive_flat=adaptive_flat, _adaptive_detail=adaptive_detail, **kwargs,
    )[0] for i in range(plan.page_count))
    return plan, pages


def reopen_rss_vnext_uv_texture_atlas_v1(
    blob: bytes,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if type(blob) is not bytes or not 1 <= len(blob) <= MAX_ARTIFACT_BYTES:
        raise RuntimeError("TEXTURE_ATLAS_REOPEN_CAS_SIZE")
    try:
        with ZipFile(io.BytesIO(blob)) as archive:
            records = archive.infolist()
            if (
                len(records) not in (
                    len(_KEYS), len(_KEYS | _ROLE_KEYS),
                    len(_KEYS | _GENERATED_KEYS),
                    len(_KEYS | _ROLE_KEYS | _GENERATED_KEYS),
                )
                or {r.filename for r in records} not in (
                    {key + ".npy" for key in keys}
                    for keys in (
                        _KEYS, _KEYS | _ROLE_KEYS,
                        _KEYS | _GENERATED_KEYS,
                        _KEYS | _ROLE_KEYS | _GENERATED_KEYS,
                    )
                )
                or any(r.file_size > 96 * 1024 * 1024 or r.compress_type != ZIP_DEFLATED
                       for r in records)
                or sum(r.file_size for r in records) > 96 * 1024 * 1024
            ):
                raise RuntimeError("TEXTURE_ATLAS_REOPEN_ARCHIVE_DOMAIN")
        with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
            if set(archive.files) not in (
                _KEYS, _KEYS | _ROLE_KEYS,
                _KEYS | _GENERATED_KEYS,
                _KEYS | _ROLE_KEYS | _GENERATED_KEYS,
            ):
                raise RuntimeError("TEXTURE_ATLAS_REOPEN_ARCHIVE_KEYS")
            arrays = {k: archive[k] for k in sorted(archive.files)}
        meta = json.loads(arrays["manifest_utf8"].tobytes().decode("utf-8"))
    except (UnicodeDecodeError, KeyError, ValueError, OSError) as exc:
        raise RuntimeError("TEXTURE_ATLAS_REOPEN_PARSE_ERROR") from exc
    if type(meta) is not dict or meta.get("schema") not in (
        SCHEMA, SEMANTIC_SCHEMA, GENERATED_SCHEMA,
    ):
        raise RuntimeError("TEXTURE_ATLAS_REOPEN_MANIFEST_SCHEMA")
    surface_keys={"surface_appearance_policy","surface_appearance_subdivision",
                  "surface_appearance_logits_sha256","surface_appearance_source_authority"}
    if surface_keys.intersection(meta):
        digest=meta.get("surface_appearance_logits_sha256")
        if (not surface_keys<=set(meta)
            or meta.get("surface_appearance_policy") not in (
                "SHARED_H_TRIANGULAR_SURFACE_LATTICE_V1","MATERIAL_ADDRESSED_TRIANGULAR_SURFACE_LATTICE_V1")
            or type(meta.get("surface_appearance_subdivision")) is not int
            or meta["surface_appearance_subdivision"] not in (2,4,8,16)
            or meta.get("surface_appearance_source_authority") is not False
            or meta.get("neural_graphics_field_source")!=(
                "MATERIAL_ADDRESSED_FACE_INTERIOR_LATTICE"
                if meta.get("surface_appearance_policy")=="MATERIAL_ADDRESSED_TRIANGULAR_SURFACE_LATTICE_V1"
                else "SAME_UNIFIED_H_FACE_INTERIOR_LATTICE")
            or meta.get("inferred_surface_texture_completion_performed") is not True
            or type(digest) is not str or len(digest)!=64
            or any(c not in "0123456789abcdef" for c in digest)):
            raise RuntimeError("TEXTURE_ATLAS_SURFACE_APPEARANCE_MANIFEST")
    elif meta.get("neural_graphics_field_source")=="SAME_UNIFIED_H_FACE_INTERIOR_LATTICE":
        raise RuntimeError("TEXTURE_ATLAS_SURFACE_APPEARANCE_MANIFEST")
    material_keys={"surface_material_opacity_policy","surface_material_opacity_logits_sha256",
                   "surface_material_opacity_source_authority","surface_material_opacity_inferred_layer_only"}
    if material_keys.intersection(meta):
        digest=meta.get("surface_material_opacity_logits_sha256")
        if (not material_keys<=set(meta) or not surface_keys<=set(meta)
            or meta.get("surface_material_opacity_policy")!=(
                "MATERIAL_ADDRESSED_SURFACE_OPACITY_V1"
                if meta.get("surface_appearance_policy")=="MATERIAL_ADDRESSED_TRIANGULAR_SURFACE_LATTICE_V1"
                else "SAME_H_SURFACE_MATERIAL_OPACITY_PREVIEW_V1")
            or meta.get("surface_material_opacity_source_authority") is not False
            or meta.get("surface_material_opacity_inferred_layer_only") is not True
            or type(digest) is not str or len(digest)!=64
            or any(c not in "0123456789abcdef" for c in digest)):
            raise RuntimeError("TEXTURE_ATLAS_MATERIAL_OPACITY_MANIFEST")
    has_generated = meta["schema"] == GENERATED_SCHEMA
    has_roles = (
        meta["schema"] == SEMANTIC_SCHEMA
        or (has_generated and meta.get(
            "semantic_role_sublayer_is_model_candidate_not_source_truth"
        ) is True)
    )
    expected = (_KEYS | (_ROLE_KEYS if has_roles else frozenset())
                | (_GENERATED_KEYS if has_generated else frozenset()))
    if set(arrays) != expected:
        raise RuntimeError("TEXTURE_ATLAS_REOPEN_SEMANTIC_ARRAY_SCHEMA")
    n = meta.get("face_count")
    shape = meta.get("atlas_size")
    if (
        type(n) is not int or not 1 <= n <= MAX_FACES
        or type(shape) is not list or len(shape) != 2
        or any(type(x) is not int or not 1 <= x <= MAX_DIMENSION for x in shape)
    ):
        raise RuntimeError("TEXTURE_ATLAS_REOPEN_FACE_DIMENSION")
    w, h = shape
    t = arrays["texture_rgba_u8"]
    m = arrays["texture_source_sample_mask_u8"]
    c = arrays["source_view_conflict_u8"]
    uv = arrays["face_vertex_uv_f32"]
    charts = arrays["face_chart_xywh_i32"]
    counts = arrays["face_source_sample_counts_i32"]
    neural_texture = arrays["neural_rgb_candidate_rgba_u8"]
    neural_mask = arrays["neural_rgb_candidate_mask_u8"]
    neural_uncertainty = arrays["neural_rgb_log_uncertainty_f16"]
    if (
        t.shape != (2, h, w, 4) or t.dtype != np.uint8
        or m.shape != (2, h, w) or m.dtype != np.uint8
        or c.shape != (h, w) or c.dtype != np.uint8
        or charts.shape != (n, 4) or charts.dtype != np.int32
        or uv.shape != (n, 3, 2) or uv.dtype != np.float32
        or counts.shape != (n, 2) or counts.dtype != np.int32
        or neural_texture.shape != (h, w, 4) or neural_texture.dtype != np.uint8
        or neural_mask.shape != (h, w) or neural_mask.dtype != np.uint8
        or neural_uncertainty.shape != (h, w) or neural_uncertainty.dtype != np.float16
        or np.any((neural_mask != 0) & (neural_mask != 1))
        or not np.isfinite(neural_uncertainty).all()
        or np.any(neural_texture[neural_mask == 0] != 0)
        or type(meta.get("neural_graphics_color_texel_count")) is not int
        or meta["neural_graphics_color_texel_count"] != int(neural_mask.sum())
        or meta.get("neural_graphics_rgb_is_inferred_not_observed") is not True
        or meta.get("neural_completion_never_overwrites_original_rgb_layers") is not True
        or np.any((m != 0) & (m != 1))
        or np.any((c != 0) & (c != 1))
        or np.any(t[m == 0] != 0)
        or not np.isfinite(uv).all()
        or not ((uv >= 0.) & (uv <= 1.)).all()
        or meta.get("source_3d_surface_ownership_verified") is not False
        or meta.get("pose_conditioned_occlusion_qualified") is not False
        or meta.get("product_revision_minted") is not False
        or meta.get(
            "semantic_role_sublayer_never_overrides_original_rgba",
            not has_roles,
        ) is not True
        or meta.get(
            "semantic_role_sublayer_does_not_assert_visibility_or_draw_order",
            not has_roles,
        ) is not True
        or meta.get(
            "semantic_role_sublayer_is_model_candidate_not_source_truth", False,
        ) is not has_roles
    ):
        raise RuntimeError("TEXTURE_ATLAS_REOPEN_DTYPE_OR_FALSE_AUTHORITY")
    if meta.get("source_view_count",2) not in (1,2):
        raise RuntimeError("TEXTURE_ATLAS_SOURCE_OBSERVATION_COUNT")
    if meta.get("source_view_count")==1 and (np.any(m[1]) or np.any(t[1]) or np.any(counts[:,1]) or np.any(c)):
        raise RuntimeError("TEXTURE_ATLAS_SINGLE_SOURCE_SLOT_DRIFT")
    if not material_keys.intersection(meta) and np.any(neural_texture[...,3][neural_mask==1]!=255):
        raise RuntimeError("TEXTURE_ATLAS_MATERIAL_OPACITY_POLICY_REQUIRED")
    if has_generated:
        from_generated = arrays["generated_rgb_candidate_rgba_u8"]
        known_generated = arrays["generated_rgb_candidate_mask_u8"]
        confidence = arrays["generated_rgb_candidate_confidence_u8"]
        source_view = arrays["generated_rgb_candidate_view_u8"]
        if (
            from_generated.shape != (h, w, 4)
            or from_generated.dtype != np.uint8
            or known_generated.shape != (h, w)
            or known_generated.dtype != np.uint8
            or confidence.shape != (h, w)
            or confidence.dtype != np.uint8
            or source_view.shape != (h, w)
            or source_view.dtype != np.uint8
            or not np.isin(known_generated, (0, 1)).all()
            or np.any(from_generated[known_generated == 0] != 0)
            or np.any(confidence[known_generated == 0] != 0)
            or np.any(source_view[known_generated == 0] != 255)
            or np.any(source_view[known_generated == 1] > 5)
            or np.any(confidence[known_generated == 1] < 1)
            or np.any(known_generated &
                      (m[0].astype(bool) | m[1].astype(bool)))
            or meta.get("generated_rgb_uv_donor_present") is not True
            or meta.get("generated_views_are_original_observations") is not False
            or meta.get("generated_rgb_never_overwrites_original_texels") is not True
            or meta.get("generated_rgb_cannot_mint_source_visibility") is not True
            or meta.get("generated_texels_are_predicted_not_observed") is not True
            or meta.get("generated_rgb_texture_surface_ownership_qualified") is not False
            or meta.get("generated_rgb_source_presentation_parity_qualified") is not False
            or meta.get("generated_view_candidate_texels") != int(known_generated.sum())
            or type(meta.get("generated_views_content_sha256")) is not str
            or len(meta["generated_views_content_sha256"]) != 64
        ):
            raise RuntimeError("TEXTURE_ATLAS_REOPEN_GENERATED_FALSE_AUTHORITY_OR_ABI")
    elif meta.get("generated_rgb_uv_donor_present") not in (None, False):
        raise RuntimeError("TEXTURE_ATLAS_REOPEN_GENERATED_SCHEMA_REQUIRED")
    if has_roles:
        probs = arrays["face_presentation_role_probabilities_f32"]
        roles = arrays["face_presentation_role_primary_u8"]
        k = meta.get("semantic_role_count")
        if (
            type(k) is not int or not 2 <= k <= 16
            or probs.shape != (n, k) or probs.dtype != np.dtype("<f4")
            or roles.shape != (n,) or roles.dtype != np.uint8
            or not np.isfinite(probs).all()
            or np.any(probs < 0) or np.any(probs > 1)
            or not np.allclose(probs.sum(axis=1), 1.0, rtol=0, atol=1.e-6)
            or type(meta.get("semantic_role_schema_id")) is not str
            or not 1 <= len(meta["semantic_role_schema_id"]) <= 192
            or meta.get("semantic_role_selection_policy")
                != "FACE_MEAN_VERTEX_SOFTMAX_ARGMAX_WITH_ABSTENTION_V1"
            or meta.get("semantic_role_min_win_probability") != ROLE_MIN_WIN_PROB
            or meta.get("semantic_role_min_margin") != ROLE_MIN_MARGIN
            or sha256(probs.tobytes(order="C")).hexdigest()
                != meta.get("semantic_face_probability_sha256")
        ):
            raise RuntimeError("TEXTURE_ATLAS_REOPEN_SEMANTIC_FACE_ABI")
        order = np.argsort(-probs, axis=-1, kind="stable")
        best = np.take_along_axis(probs, order[:, :1], axis=-1)[:, 0]
        second = np.take_along_axis(probs, order[:, 1:2], axis=-1)[:, 0]
        expected = np.where(
            (best >= ROLE_MIN_WIN_PROB) & ((best-second) >= ROLE_MIN_MARGIN),
            order[:, 0], 255,
        ).astype(np.uint8)
        if (
            not np.array_equal(roles, expected)
            or meta.get("semantic_face_abstention_count")
                != int(np.count_nonzero(roles == 255))
        ):
            raise RuntimeError("TEXTURE_ATLAS_REOPEN_SEMANTIC_ROLE_SELECTION_DRIFT")
    elif meta.get("semantic_role_count", 0) != 0:
        raise RuntimeError("TEXTURE_ATLAS_REOPEN_LEGACY_SEMANTIC_AUTHORITY")
    from .rss_vnext_uv_detail_allocation_v1 import POLICY as DETAIL_POLICY,validate_detail_page_v1
    if meta.get("adaptive_uv_policy")==DETAIL_POLICY:
        validate_detail_page_v1(arrays,meta)
    else:
        if any(k.startswith("detail_") for k in meta):
            raise RuntimeError("UV_DETAIL_POLICY_REQUIRED")
        from .rss_vnext_uv_flat_compaction_v1 import validate_compacted_page_v1
        validate_compacted_page_v1(arrays,meta)
    return arrays, meta


__all__ = [
    "SCHEMA", "ARTIFACT_TYPE", "MAX_ARTIFACT_BYTES",
    "compile_rss_vnext_uv_texture_atlas_v1", "compile_rss_vnext_uv_texture_pages_v1",
    "reopen_rss_vnext_uv_texture_atlas_v1",
]
