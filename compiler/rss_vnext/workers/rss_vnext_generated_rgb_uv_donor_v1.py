from __future__ import annotations

"""Project six *generated-only* Stage-B RGB views to an existing canonical UV.

This is an image-driven texture HYPOTHESIS, not original observed RGB,
source visibility, a material/semantic component, or reconstructed geometry.

The source-court texture remains byte-identical and has priority. Generated
pixels are proposed only at UV texels with no source color from either image.
A six-camera orthographic z-test independently rejects hidden triangles and
same-depth competing faces. No recoloring, interpolation from unsupported
image pixels, source-candidate promotion, or learned drawable entity occurs.

The output is deliberately face-addressed on the caller's exact canonical
M*/UV charts and must be hash-bound to the original generated-view CAS.
"""

import math
from hashlib import sha256
import numpy as np

MAX_VIEW_PIXELS = 2048 * 2048
MAX_FACES = 4096
from .rss_vnext_uv_page_plan_v1 import MAX_GLOBAL_PREVIEW_FACES
MAX_GLOBAL_FACES = MAX_GLOBAL_PREVIEW_FACES
VIEW_COUNT = 6
_TILE_GUTTER = 2
_MIN_ALPHA = 128
_MIN_CONFIDENCE = .20


# Cache lifetime is ONE compiler bake, never global or persisted.
# 12 bytes/pixel/view (float64 nearest depth + int32 unique owner).
_MAX_VISIBILITY_CACHE_BYTES = 96 * 1024 * 1024


class _PagedVisibilityCacheV1:
    def __init__(self, *, byte_budget: int = _MAX_VISIBILITY_CACHE_BYTES):
        if type(byte_budget) is not int or not 0 <= byte_budget <= _MAX_VISIBILITY_CACHE_BYTES:
            raise ValueError("GENERATED_UV_DONOR_CACHE_BUDGET")
        self.byte_budget = byte_budget
        self.binding = None
        self.views = {}
        self.build_count = 0
        self.hit_count = 0
        self.bytes_used = 0

    def bind(self, xyz, faces, cameras, height, width, tile):
        h=sha256()
        for arr in (xyz,faces,cameras):
            a=np.ascontiguousarray(arr)
            h.update(str((a.shape,a.dtype.str)).encode())
            h.update(a.tobytes())
        h.update(str((height,width,tile)).encode())
        digest=h.hexdigest()
        if self.binding is None:
            self.binding=digest
        elif self.binding!=digest:
            raise RuntimeError("GENERATED_UV_DONOR_CACHE_BINDING_DRIFT")

    def remember(self, view, depth, owner):
        self.build_count+=1
        size=depth.nbytes+owner.nbytes
        if self.bytes_used+size<=self.byte_budget:
            depth.setflags(write=False)
            owner.setflags(write=False)
            self.views[view]=(depth,owner)
            self.bytes_used+=size


def _reject(code: str):
    raise RuntimeError("GENERATED_UV_DONOR_" + code)


def project_generated_views_to_canonical_uv_v1(
    *, vertex_xyz: np.ndarray, face_indices: np.ndarray,
    charts: np.ndarray, source_mask: np.ndarray,
    generated_rgba: np.ndarray, generated_cameras: np.ndarray,
    global_face_indices: np.ndarray | None = None,
    first_global_face: int = 0,
    _visibility_cache: _PagedVisibilityCacheV1 | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, object]]:
    xyz = np.asarray(vertex_xyz)
    faces = np.asarray(face_indices)
    charts = np.asarray(charts)
    original_mask = np.asarray(source_mask)
    rgba = np.asarray(generated_rgba)
    cameras = np.asarray(generated_cameras)
    if rgba.ndim == 5 and rgba.shape[0] == 1:
        rgba = rgba[0]
    if cameras.ndim == 3 and cameras.shape[0] == 1:
        cameras = cameras[0]
    if (
        xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) < 3
        or faces.ndim != 2 or faces.shape[1] != 3
        or not 1 <= len(faces) <= MAX_FACES
        or faces.dtype.kind not in "iu"
        or np.any(faces < 0) or np.any(faces >= len(xyz))
        or charts.shape != (len(faces), 4)
        or charts.dtype.kind not in "iu"
        or original_mask.ndim != 3 or original_mask.shape[0] != 2
        or original_mask.dtype != np.uint8
        or rgba.ndim != 4 or rgba.shape[:2] != (VIEW_COUNT, 4)
        or rgba.shape[-2] < 14 or rgba.shape[-1] < 14
        or rgba.shape[-2] * rgba.shape[-1] > MAX_VIEW_PIXELS
        or rgba.dtype.kind != "f"
        or cameras.shape != (VIEW_COUNT, 13)
        or cameras.dtype.kind != "f"
        or not np.isfinite(xyz).all()
        or not np.isfinite(rgba).all()
        or not np.isfinite(cameras).all()
        or np.any((rgba < 0.) | (rgba > 1.))
        or not np.isin(original_mask, (0, 1)).all()
    ):
        _reject("INPUT_ABI")
    # A UV page is an address range, not an independent visibility domain.
    # All global faces participate in the donor's depth/owner pass, including
    # faces whose texels are not resident on the page being baked.
    paged = global_face_indices is not None
    all_faces = np.asarray(global_face_indices) if paged else faces
    if (
        type(first_global_face) is not int or first_global_face < 0
        or all_faces.ndim != 2 or all_faces.shape[1] != 3
        or all_faces.dtype.kind not in "iu"
        or not 1 <= len(all_faces) <= MAX_GLOBAL_FACES
        or np.any(all_faces < 0) or np.any(all_faces >= len(xyz))
        or first_global_face + len(faces) > len(all_faces)
        or not np.array_equal(
            all_faces[first_global_face:first_global_face+len(faces)], faces)
        or (not paged and first_global_face != 0)
        or (paged and not np.all(charts[:, 2] == charts[0, 2]))
    ):
        _reject("GLOBAL_FACE_ADDRESS")
    tex_h, tex_w = original_mask.shape[-2:]
    if tex_h == 0 or tex_w == 0 or tex_h > 2048 or tex_w > 2048:
        _reject("ATLAS_DIMENSIONS")
    if any(
        int(row[2]) != int(row[3]) or int(row[2]) < 2 * _TILE_GUTTER + 2
        or int(row[0]) < 0 or int(row[1]) < 0
        or int(row[0] + row[2]) > tex_w
        or int(row[1] + row[3]) > tex_h
        for row in charts
    ):
        _reject("FACE_CHART_ADDRESS")
    basis = np.stack((cameras[:, 3:6], cameras[:, 6:9],
                      cameras[:, 9:12]), axis=-2)
    identity = np.eye(3)
    if (
        np.any(cameras[:, 12] <= .05)
        or not np.allclose(basis @ np.swapaxes(basis, 1, 2),
                           identity, atol=1e-3, rtol=0.)
        or np.any(np.linalg.det(basis) < .99)
    ):
        _reject("VIRTUAL_CAMERA_ORTHONORMALITY")
    if any(
        np.allclose(cameras[i, 9:12], cameras[j, 9:12],
                    atol=1.e-3, rtol=0.)
        for i in range(VIEW_COUNT)
        for j in range(i + 1, VIEW_COUNT)
    ):
        _reject("REPEATED_PREDICTED_CAMERA")

    if _visibility_cache is not None:
        if not paged or type(_visibility_cache) is not _PagedVisibilityCacheV1:
            _reject("CACHE_PAGED_ONLY")
        _visibility_cache.bind(xyz,all_faces,cameras,*rgba.shape[-2:],int(charts[0,2]))

    # Every face has its own DISJOINT UV tile; xyz is always canonical rest M*.
    # Source colors are read-only. No generated donor can own a source texel.
    out_rgb = np.zeros((tex_h, tex_w, 4), dtype=np.uint8)
    out_mask = np.zeros((tex_h, tex_w), dtype=np.uint8)
    out_confidence = np.zeros((tex_h, tex_w), dtype=np.uint8)
    out_view = np.full((tex_h, tex_w), 255, dtype=np.uint8)
    flat_rgb = out_rgb.reshape(-1, 4)
    flat_mask = out_mask.ravel()
    flat_confidence = out_confidence.ravel()
    flat_view = out_view.ravel()
    available = ~(original_mask[0].astype(bool) | original_mask[1].astype(bool))
    available = available.ravel()

    triangles = xyz[all_faces].astype(np.float64, copy=False)
    edges_a = triangles[:, 1] - triangles[:, 0]
    edges_b = triangles[:, 2] - triangles[:, 0]
    normals = np.cross(edges_a, edges_b)
    sizes = np.linalg.norm(normals, axis=1)
    normal_ok = sizes > 1.e-10
    normals[normal_ok] /= sizes[normal_ok, None]
    normals[~normal_ok] = 0.

    # Batch face samples, avoiding a full F*texels*6 memory allocation.
    # Two camera passes: first nearest depth and face ownership, then RGB.
    # Tile-local coordinates and barycentrics depend on tile size alone.
    # Reuse them across faces and both visibility passes.
    tile_samples={}
    def samples_in_face_chunk(start: int, end: int, *, all_surfaces: bool = False):
        keys = []
        positions = []
        owners = []
        for f in range(start, end):
            # All pages use the same tile sampling density. During the
            # global visibility pass the atlas coordinates are irrelevant.
            local = f - first_global_face
            if all_surfaces and paged:
                ox, oy, side = 0, 0, int(charts[0, 2])
            else:
                ox, oy, side, _ = (int(x) for x in charts[local])
            if side not in tile_samples:
                inner = side - 2 * _TILE_GUTTER - 1
                xx, yy = np.meshgrid(
                    np.arange(inner + 1), np.arange(inner + 1), indexing="xy",
                )
                inside = (xx + yy <= inner)
                xx, yy = xx[inside], yy[inside]
                bary = np.stack((
                    1. - xx / inner - yy / inner,
                    xx / inner, yy / inner,
                ), axis=1)
                tile_samples[side]=(xx,yy,bary)
            xx,yy,bary=tile_samples[side]
            uv_x = ox + _TILE_GUTTER + xx
            uv_y = oy + _TILE_GUTTER + yy
            atlas_flat = (uv_y * tex_w + uv_x).astype(np.int64)
            assert len(np.unique(atlas_flat)) == len(atlas_flat)
            selected = (
                np.ones(len(atlas_flat), dtype=bool)
                if all_surfaces else available[atlas_flat]
            )
            if not selected.any() or not normal_ok[f]:
                continue
            keys.append(atlas_flat[selected])
            positions.append(bary[selected] @ triangles[f])
            owners.append(np.full(selected.sum(), f, dtype=np.int32))
        if not keys:
            return (np.empty(0, dtype=np.int64),
                    np.empty((0, 3), dtype=np.float64),
                    np.empty(0, dtype=np.int32))
        return np.concatenate(keys), np.concatenate(positions), np.concatenate(owners)

    def projected(candidate_xyz, camera, image_w, image_h):
        rel = candidate_xyz - camera[:3]
        extent = camera[12]
        sx = .5 + (rel @ camera[3:6]) / (2. * extent)
        sy = .5 - (rel @ camera[6:9]) / (2. * extent)
        depth = rel @ camera[9:12]
        valid = (
            (sx >= 0.) & (sx < 1.) & (sy >= 0.) & (sy < 1.)
            & (depth > 1.e-7)
        )
        ix = np.floor(np.clip(sx, 0., 1. - 1.e-12) * image_w).astype(np.int32)
        iy = np.floor(np.clip(sy, 0., 1. - 1.e-12) * image_h).astype(np.int32)
        return (iy * image_w + ix, depth, valid)

    inconsistent_hits = 0
    occluded_samples = 0
    texel_candidates = 0
    image_h, image_w = rgba.shape[-2:]
    for v in range(VIEW_COUNT):
        camera = cameras[v].astype(np.float64, copy=False)
        # Track the nearest depth in this predicted camera's image, not an
        # original measured view. Equal-depth *different faces* stay UNKNOWN.
        tolerance = max(1.e-5, float(camera[12]) * 1.e-4)
        cached=(_visibility_cache.views.get(v) if _visibility_cache is not None else None)
        if cached is not None:
            zmin,unique_owner=cached
            _visibility_cache.hit_count+=1
        else:
            zmin = np.full(image_w * image_h, np.inf, dtype=np.float64)
            for begin in range(0, len(all_faces), 48):
                atlas, pos, owner = samples_in_face_chunk(
                    begin, min(begin + 48, len(all_faces)), all_surfaces=True
                )
                if len(atlas) == 0:
                    continue
                idx, depth, good = projected(pos, camera, image_w, image_h)
                if good.any():
                    np.minimum.at(zmin, idx[good], depth[good])
            owner_lo = np.full(image_w * image_h, len(all_faces), dtype=np.int32)
            owner_hi = np.full(image_w * image_h, -1, dtype=np.int32)
            for begin in range(0, len(all_faces), 48):
                _, pos, owner = samples_in_face_chunk(
                    begin, min(begin + 48, len(all_faces)), all_surfaces=True
                )
                if len(owner) == 0:
                    continue
                idx, depth, good = projected(pos, camera, image_w, image_h)
                near = good & (depth <= zmin[idx] + tolerance)
                if near.any():
                    np.minimum.at(owner_lo, idx[near], owner[near])
                    np.maximum.at(owner_hi, idx[near], owner[near])
    
            unique_owner=np.where(owner_lo==owner_hi,owner_lo,-1).astype(np.int32)
            if _visibility_cache is not None:
                _visibility_cache.remember(v,zmin,unique_owner)

        image = np.rint(rgba[v].transpose(1, 2, 0) * 255.).astype(np.uint8)
        image_flat = image.reshape(-1, 4)
        page_end = first_global_face + len(faces)
        for begin in range(first_global_face, page_end, 48):
            atlas, pos, owner = samples_in_face_chunk(
                begin, min(begin + 48, page_end)
            )
            if not len(owner):
                continue
            idx, depth, good = projected(pos, camera, image_w, image_h)
            visible = (
                good & (depth <= zmin[idx] + tolerance)
                & (unique_owner[idx] == owner)
            )
            occluded_samples += int((good & ~visible).sum())
            visible &= image_flat[idx, 3] >= _MIN_ALPHA
            if not visible.any():
                continue
            facing = np.abs(normals[owner] @ camera[9:12])
            confidence = (image_flat[idx, 3].astype(np.float64) / 255.
                          * facing)
            qualified = visible & (confidence >= _MIN_CONFIDENCE)
            if not qualified.any():
                continue
            positions = atlas[qualified]
            colors = image_flat[idx[qualified]]
            scores = np.rint(confidence[qualified] * 255.).astype(np.uint8)
            texel_candidates += len(positions)
            # Deterministic max-confidence view choice; no RGB averaging.
            # Equal-confidence ties retain lower view ordinal.
            better = scores > flat_confidence[positions]
            if better.any():
                hits = positions[better]
                # Each atlas texel belongs to ONE face+local raster address,
                # so there are no duplicate positions within a camera.
                flat_rgb[hits] = colors[better]
                flat_mask[hits] = 1
                flat_confidence[hits] = scores[better]
                flat_view[hits] = v

    if np.any(flat_mask & ~available):
        _reject("GENERATED_PIXEL_OVERWROTE_ORIGINAL_SOURCE")
    metrics = {
        "generated_view_count": VIEW_COUNT,
        "generated_view_candidate_texels": int(flat_mask.sum()),
        "generated_candidate_samples": int(texel_candidates),
        "generated_sample_occluded_or_ambiguous": int(occluded_samples),
        "generated_texels_are_predicted_not_observed": True,
        "generated_occlusion_test_is_virtual_not_source": True,
        "generated_rgb_per_texel_selected_single_view": True,
        "generated_rgb_cannot_override_original_source": True,
        "generated_rgb_texture_surface_ownership_qualified": False,
        "generated_rgb_source_presentation_parity_qualified": False,
    }
    return {
        "generated_rgb_candidate_rgba_u8": out_rgb,
        "generated_rgb_candidate_mask_u8": out_mask,
        "generated_rgb_candidate_confidence_u8": out_confidence,
        "generated_rgb_candidate_view_u8": out_view,
    }, metrics


__all__ = ["project_generated_views_to_canonical_uv_v1"]
