from __future__ import annotations

"""Original-RGB, source-alpha-gated *candidate* addressing on CanonicalMesh.

This is deliberately a weaker claim than authoritative texture ownership:
the camera is fitted from the silhouette and no source depth is observed.
Only pixels strictly inside original alpha, hit by exactly ONE projected face
under that hypothesis, receive a barycentric face candidate. Occluded,
overlapping, boundary, uncovered and opaque-scene pixels stay unassigned.
The output is a deterministic bounded CAS NPZ artifact. No GPU/model work.
"""

from hashlib import sha256
import io
import json
import math
import zlib
from typing import Any
from zipfile import ZIP_DEFLATED, BadZipFile, ZipFile, ZipInfo

import numpy as np
from PIL import Image

from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
    CanonicalMeshIR, canonical_mesh_lineage_hash_v1,
    validate_canonical_mesh_domain_v1,
)
from compiler.realsas_compiler_core.rss_vnext_uncalibrated_upload_v1 import (
    RSSvNextUncalibratedTwoImageSourceV1,
)
from compiler.rss_vnext.workers.rss_vnext_raw_mesh_admission_v1 import (
    _observed_alpha, _project_fitted, _MAX_FACE_RASTER_VISITS, _MAX_VIEW_SIDE,
)

SCHEMA = "RealSaS.RSSvNext.SourceRGBImagePlaneCandidates.v1"
SINGLE_SCHEMA = "RealSaS.RSSvNext.SourceRGBSingleObservationCandidates.v1"
ARTIFACT_TYPE = "RealSaS.RSSvNextSourceRGBImagePlaneCandidates"
MAX_PER_VIEW = 65536
MAX_ARTIFACT_BYTES = 12 * 1024 * 1024

_KEYS = frozenset({
    "manifest_utf8", "view_index_u8", "pixel_xy_u16",
    "face_index_i32", "barycentric_f32", "source_rgba_u8",
})


def _orient(a: np.ndarray, b: np.ndarray, px, py):
    return (b[0] - a[0]) * (py - a[1]) - (b[1] - a[1]) * (px - a[0])


def _top_left(a: np.ndarray, b: np.ndarray) -> bool:
    dx, dy = float(b[0] - a[0]), float(b[1] - a[1])
    return dy < 0. or (dy == 0. and dx > 0.)


def _inside_edge(value: np.ndarray, include_boundary: bool) -> np.ndarray:
    return (value > 1.e-12) | ((np.abs(value) <= 1.e-12) & include_boundary)


def _owner_map(
    points: np.ndarray, faces: np.ndarray, *, width: int, height: int,
) -> tuple[np.ndarray, np.ndarray]:
    owner = np.full((height, width), -1, dtype=np.int32)
    visits = np.zeros((height, width), dtype=np.uint8)
    bary = np.zeros((height, width, 3), dtype=np.float32)
    total_visits = 0
    for face_index, indices in enumerate(faces):
        a, b, c = (points[int(i)] for i in indices)
        area = float(_orient(a, b, c[0], c[1]))
        if abs(area) <= 1.e-12:
            continue
        x0 = max(0, math.floor(float(min(a[0], b[0], c[0])) - .5))
        x1 = min(width - 1, math.ceil(float(max(a[0], b[0], c[0])) - .5))
        y0 = max(0, math.floor(float(min(a[1], b[1], c[1])) - .5))
        y1 = min(height - 1, math.ceil(float(max(a[1], b[1], c[1])) - .5))
        if x1 < x0 or y1 < y0:
            continue
        total_visits += (x1 - x0 + 1) * (y1 - y0 + 1)
        if total_visits > _MAX_FACE_RASTER_VISITS:
            raise RuntimeError("SOURCE_RGB_RASTER_VISIT_BUDGET")
        xx = np.arange(x0, x1 + 1, dtype=np.float64)[None, :] + .5
        yy = np.arange(y0, y1 + 1, dtype=np.float64)[:, None] + .5
        sign = 1. if area > 0 else -1.
        e0 = _orient(b, c, xx, yy)
        e1 = _orient(c, a, xx, yy)
        e2 = _orient(a, b, xx, yy)
        inside = (
            _inside_edge(sign * e0, _top_left(b, c) if sign > 0 else _top_left(c, b))
            & _inside_edge(sign * e1, _top_left(c, a) if sign > 0 else _top_left(a, c))
            & _inside_edge(sign * e2, _top_left(a, b) if sign > 0 else _top_left(b, a))
        )
        if not inside.any():
            continue
        seen = visits[y0:y1 + 1, x0:x1 + 1]
        slots = owner[y0:y1 + 1, x0:x1 + 1]
        first = inside & (seen == 0)
        repeated = inside & (seen != 0)
        slots[first] = face_index
        slots[repeated] = -2
        seen[inside] = np.minimum(seen[inside].astype(np.uint16) + 1, 2).astype(np.uint8)
        weights = bary[y0:y1 + 1, x0:x1 + 1]
        weights[:, :, 0][first] = (e0 / area)[first]
        weights[:, :, 1][first] = (e1 / area)[first]
        weights[:, :, 2][first] = (e2 / area)[first]
    return owner, bary


def _interior(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    inside = np.zeros((h, w), dtype=np.bool_)
    if h <= 2 or w <= 2:
        return inside
    core = np.ones((h - 2, w - 2), dtype=np.bool_)
    for dy in range(3):
        for dx in range(3):
            core &= mask[dy:dy + h - 2, dx:dx + w - 2]
    inside[1:-1, 1:-1] = core
    return inside


def _encode_npz_deterministic(arrays: dict[str, np.ndarray]) -> bytes:
    out = io.BytesIO()
    with ZipFile(out, "w") as archive:
        for name, array in sorted(arrays.items()):
            if name not in _KEYS or array.dtype.hasobject:
                raise RuntimeError("SOURCE_RGB_ARTIFACT_ARRAY_SCHEMA_INVALID")
            buf = io.BytesIO()
            np.lib.format.write_array(buf, array, allow_pickle=False)
            record = ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            record.compress_type = ZIP_DEFLATED
            archive.writestr(record, buf.getvalue(), compress_type=ZIP_DEFLATED, compresslevel=6)
    packed = out.getvalue()
    if len(packed) > MAX_ARTIFACT_BYTES:
        raise RuntimeError("SOURCE_RGB_ARTIFACT_CAS_BUDGET")
    return packed


def build_raw_source_rgb_image_plane_candidates_v1(
    *, source: RSSvNextUncalibratedTwoImageSourceV1,
    mesh: CanonicalMeshIR,
) -> tuple[bytes, dict[str, Any]]:
    """Replay real original pixels; forbid ambiguous face ownership.

    Every colored sample is a *fitted-camera image-plane correspondence*,
    NOT verified surface texture, UV, z-order, native color or product proof.
    """
    source.validate()
    validate_canonical_mesh_domain_v1(mesh)
    if mesh.mesh_lineage_hash != canonical_mesh_lineage_hash_v1(mesh):
        raise RuntimeError("SOURCE_RGB_CANONICAL_MESH_LINEAGE_DRIFT")
    if source.view_claims != ("FRONT", "BACK"):
        raise RuntimeError("SOURCE_RGB_FRONT_BACK_CLAIMS_REQUIRED")
    if len(mesh.faces) > 65536 or len(mesh.vertices) > 65536:
        raise RuntimeError("SOURCE_RGB_CANONICAL_MESH_BUDGET")
    vertices = np.array([v.P for v in mesh.vertices], dtype=np.float64)
    index = {v.canonical_mesh_vertex_id: i for i, v in enumerate(mesh.vertices)}
    faces = np.array([
        [index[vertex_id] for vertex_id in face]
        for face in mesh.faces
    ], dtype=np.int32)
    records = []
    summaries = []
    for view in range(2):
        alpha, error = _observed_alpha(source, view)
        if error is not None:
            raise RuntimeError("SOURCE_RGB_ORIGINAL_ALPHA_UNAVAILABLE:" + error)
        height, width = alpha.shape
        with Image.open(io.BytesIO(source.original_files[view])) as image:
            rgba = image.convert("RGBA")
            if rgba.size != (width, height):
                rgba = rgba.resize((width, height), resample=Image.Resampling.NEAREST)
            original = np.asarray(rgba, dtype=np.uint8)
        projected, camera = _project_fitted(vertices, alpha, view)
        owners, bary = _owner_map(projected, faces, width=width, height=height)
        interior = _interior(alpha) & (original[:, :, 3] == 255)
        eligible = interior & (owners >= 0)
        pixels = np.argwhere(eligible)
        stride = max(1, math.ceil(len(pixels) / MAX_PER_VIEW))
        pixels = pixels[::stride]
        yy = pixels[:, 0]
        xx = pixels[:, 1]
        records.append({
            "view": np.full(len(pixels), view, dtype=np.uint8),
            "xy": np.column_stack((xx, yy)).astype(np.uint16),
            "face": owners[yy, xx].astype(np.int32),
            "bary": bary[yy, xx].astype(np.float32),
            "rgba": original[yy, xx].astype(np.uint8),
        })
        summaries.append({
            "view_index": view,
            "source_file_sha256": sha256(source.original_files[view]).hexdigest(),
            "derived_nearest_rgba_sha256": sha256(original.tobytes(order="C")).hexdigest(),
            "alpha_interior_opaque_pixel_count": int(interior.sum()),
            "fitted_unique_face_pixel_count": int(eligible.sum()),
            "fitted_overlap_ambiguous_pixel_count": int((interior & (owners == -2)).sum()),
            "fitted_uncovered_pixel_count": int((interior & (owners == -1)).sum()),
            "stored_sample_count": len(pixels),
            "deterministic_sample_stride": stride,
            "raster_width": width, "raster_height": height,
            "projection": camera,
            "source_camera_observed": False,
            "source_depth_observed": False,
            "source_visible_surface_id_known": False,
        })
    manifest = {
        "schema": SCHEMA,
        "source_binding_sha256": source.source_binding_sha256,
        "mesh_lineage_hash": mesh.mesh_lineage_hash,
        "mesh_face_count": len(mesh.faces),
        "view_summaries": summaries,
        "source_original_rgb_observation": True,
        "rgb_values_are_nearest_resampled_original_pixels": True,
        "face_correspondence_is_hypothesis_conditioned": True,
        "overlapping_face_pixel_ownership_unqualified": True,
        "unobserved_hidden_surfaces_color_unqualified": True,
        "source_rgb_surface_ownership_qualified": False,
        "source_camera_observed": False,
        "source_depth_observed": False,
        "pose_conditioned_source_visibility_qualified": False,
        "native_source_rgb_render_parity_qualified": False,
        "product_revision_minted": False,
        "sample_count": sum(len(x["view"]) for x in records),
        "max_samples_per_original_view": MAX_PER_VIEW,
    }
    encoded_manifest = json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")
    arrays = {
        "manifest_utf8": np.frombuffer(encoded_manifest, dtype=np.uint8).copy(),
        "view_index_u8": np.concatenate([r["view"] for r in records]),
        "pixel_xy_u16": np.concatenate([r["xy"] for r in records], axis=0),
        "face_index_i32": np.concatenate([r["face"] for r in records]),
        "barycentric_f32": np.concatenate([r["bary"] for r in records], axis=0),
        "source_rgba_u8": np.concatenate([r["rgba"] for r in records], axis=0),
    }
    if arrays["barycentric_f32"].size and (
        not np.isfinite(arrays["barycentric_f32"]).all()
        or not np.allclose(arrays["barycentric_f32"].sum(axis=1), 1, atol=5.e-5)
    ):
        raise RuntimeError("SOURCE_RGB_BARYCENTRIC_NOT_FINITE_OR_SIMPLEX")
    return _encode_npz_deterministic(arrays), manifest


def decode_raw_source_rgb_image_plane_candidates_v1(
    data: bytes,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if type(data) is not bytes or len(data) > MAX_ARTIFACT_BYTES:
        raise RuntimeError("SOURCE_RGB_REOPEN_CAS_BUDGET")
    try:
        with ZipFile(io.BytesIO(data)) as check:
            records = check.infolist()
            if (
                len(records) != len(_KEYS)
                or {r.filename for r in records} != {k + ".npy" for k in _KEYS}
                or any(r.file_size > 8 * 1024 * 1024 or r.compress_type != ZIP_DEFLATED
                       for r in records)
                or sum(r.file_size for r in records) > 10 * 1024 * 1024
            ):
                raise RuntimeError("SOURCE_RGB_REOPEN_ZIP_RESOURCE_OR_KEYS")
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            if set(archive.files) != _KEYS:
                raise RuntimeError("SOURCE_RGB_REOPEN_ARRAY_KEYS")
            arrays = {key: archive[key] for key in sorted(_KEYS)}
        manifest = json.loads(arrays["manifest_utf8"].tobytes().decode("utf-8"))
    except (ValueError, OSError, KeyError, UnicodeDecodeError, BadZipFile, EOFError, zlib.error) as exc:
        raise RuntimeError("SOURCE_RGB_REOPEN_INVALID_ARCHIVE") from exc
    count = manifest.get("sample_count") if type(manifest) is dict else None
    if (
        type(manifest) is not dict
        or manifest.get("schema") not in (SCHEMA,SINGLE_SCHEMA)
        or type(count) is not int or not 0 <= count <= 2 * MAX_PER_VIEW
        or type(manifest.get("mesh_face_count")) is not int
        or not 1 <= manifest["mesh_face_count"] <= (81920 if manifest["schema"]==SINGLE_SCHEMA else 65536)
        or arrays["view_index_u8"].shape != (count,)
        or arrays["view_index_u8"].dtype != np.uint8
        or arrays["pixel_xy_u16"].shape != (count, 2)
        or arrays["pixel_xy_u16"].dtype != np.uint16
        or arrays["face_index_i32"].shape != (count,)
        or arrays["face_index_i32"].dtype != np.int32
        or not ((arrays["face_index_i32"] >= 0)
                & (arrays["face_index_i32"] < manifest["mesh_face_count"])).all()
        or arrays["barycentric_f32"].shape != (count, 3)
        or arrays["barycentric_f32"].dtype != np.float32
        or arrays["source_rgba_u8"].shape != (count, 4)
        or arrays["source_rgba_u8"].dtype != np.uint8
        or not np.isin(arrays["view_index_u8"], [0, 1]).all()
        or (arrays["source_rgba_u8"][:, 3] != 255).any()
        or type(manifest.get("view_summaries")) is not list
        or len(manifest["view_summaries"]) != (1 if manifest.get("schema")==SINGLE_SCHEMA else 2)
        or (manifest.get("schema")==SINGLE_SCHEMA and (
            manifest.get("original_observation_count")!=1
            or manifest.get("address_pose")!="OBSERVATION_LBS_SAME_BIND_FACE"
            or count>MAX_PER_VIEW or np.any(arrays["view_index_u8"]!=0)))
        or not np.isfinite(arrays["barycentric_f32"]).all()
        or not np.allclose(arrays["barycentric_f32"].sum(axis=1), 1., atol=5.e-5)
        or manifest.get("source_rgb_surface_ownership_qualified") is not False
        or manifest.get("native_source_rgb_render_parity_qualified") is not False
        or manifest.get("product_revision_minted") is not False
    ):
        raise RuntimeError("SOURCE_RGB_REOPEN_TYPED_OR_AUTHORITY_INVALID")
    if "raster_coverage" in manifest:
        if manifest["schema"]!=SINGLE_SCHEMA:raise RuntimeError("SOURCE_RGB_SINGLE_COVERAGE_DOMAIN")
        _validate_single_rgb_coverage_v1(manifest["raster_coverage"],arrays,manifest)
    return arrays, manifest



def _single_rgb_coverage_v1(mask,original,owners,stored_faces,face_count):
    """Disjoint reasons over original raster, not inferred surface coverage."""
    interior=_interior(mask)
    opaque=interior&(original[...,3]==255)
    unique=opaque&(owners>=0)
    n=int(len(stored_faces))
    counts=dict(background=int((~mask).sum()),
        foreground_boundary=int((mask&~interior).sum()),
        interior_nonopaque=int((interior&~opaque).sum()),
        interior_overlap=int((opaque&(owners==-2)).sum()),
        interior_uncovered=int((opaque&(owners==-1)).sum()),
        unique_not_stored=int(unique.sum())-n,stored_original_rgb=n)
    if min(counts.values())<0 or sum(counts.values())!=mask.size:
        raise RuntimeError("SOURCE_RGB_SINGLE_COVERAGE_PARTITION")
    return dict(schema="RealSaS.SourceRGBRasterCoverage.v1",pixel_counts=counts,
        raster_pixels=int(mask.size),foreground_pixels=int(mask.sum()),
        eligible_unique_pixels=int(unique.sum()),stored_face_count=int(len(np.unique(stored_faces))),
        mesh_face_count=int(face_count),surface_area_coverage_measured=False,
        surface_ownership_qualified=False,original_rgb_is_not_intrinsic_albedo=True)


def _validate_single_rgb_coverage_v1(coverage,arrays,manifest):
    keys={"background","foreground_boundary","interior_nonopaque","interior_overlap",
        "interior_uncovered","unique_not_stored","stored_original_rgb"}
    if not isinstance(coverage,dict):raise RuntimeError("SOURCE_RGB_SINGLE_COVERAGE_DOMAIN")
    counts=coverage.get("pixel_counts")
    view=manifest["view_summaries"][0]
    if (coverage.get("schema")!="RealSaS.SourceRGBRasterCoverage.v1"
            or not isinstance(counts,dict) or set(counts)!=keys
            or any(type(x) is not int or x<0 for x in counts.values())
            or coverage.get("raster_pixels")!=view["raster_width"]*view["raster_height"]
            or sum(counts.values())!=coverage["raster_pixels"]
            or coverage.get("foreground_pixels")!=coverage["raster_pixels"]-counts["background"]
            or coverage.get("eligible_unique_pixels")!=counts["unique_not_stored"]+counts["stored_original_rgb"]
            or counts["stored_original_rgb"]!=manifest["sample_count"]
            or coverage.get("eligible_unique_pixels")!=view["fitted_unique_face_pixel_count"]
            or counts["interior_overlap"]!=view["fitted_overlap_ambiguous_pixel_count"]
            or counts["interior_uncovered"]!=view["fitted_uncovered_pixel_count"]
            or sum(counts[k] for k in ("interior_overlap","interior_uncovered","unique_not_stored","stored_original_rgb"))!=view["alpha_interior_opaque_pixel_count"]
            or coverage.get("mesh_face_count")!=manifest["mesh_face_count"]
            or coverage.get("stored_face_count")!=len(np.unique(arrays["face_index_i32"]))
            or coverage.get("surface_area_coverage_measured") is not False
            or coverage.get("surface_ownership_qualified") is not False
            or coverage.get("original_rgb_is_not_intrinsic_albedo") is not True):
        raise RuntimeError("SOURCE_RGB_SINGLE_COVERAGE_DOMAIN")


def build_single_observation_rgb_candidates_v1(*,source,mesh,observation_xyz,faces,policy):
    """Original RGB samples on posed indexed faces, addressed to bind charts.

    Only one source file is decoded. This operation recomputes the accepted
    alpha/camera hypothesis; overlapping projected faces remain unknown.
    The fixed native UV ABI has two color storage slots; slot 1 stays empty.
    """
    from PIL import ImageOps
    from .rss_vnext_raw_mesh_admission_v1 import (
        measure_single_observation_alpha_v1,_single_original_alpha,
    )
    validate_canonical_mesh_domain_v1(mesh)
    if mesh.mesh_lineage_hash!=canonical_mesh_lineage_hash_v1(mesh):
        raise RuntimeError("SOURCE_RGB_SINGLE_MESH_HASH_DRIFT")
    xyz=np.asarray(observation_xyz,dtype=np.float64);f=np.asarray(faces)
    index={v.canonical_mesh_vertex_id:i for i,v in enumerate(mesh.vertices)}
    expected=np.asarray([[index[v] for v in face] for face in mesh.faces],dtype=np.int64)
    if (xyz.shape!=(len(mesh.vertices),3) or f.dtype.kind not in "iu"
            or not np.array_equal(f,expected) or not 1<=len(f)<=81920):
        raise RuntimeError("SOURCE_RGB_SINGLE_FACE_ADDRESS_DRIFT")
    court=measure_single_observation_alpha_v1(source=source,observation_xyz=xyz,faces=f,policy=policy)
    if not court["accepted"]:
        raise RuntimeError("SOURCE_RGB_SINGLE_ALPHA_HOLD")
    mask,blocker=_single_original_alpha(source,policy)
    if blocker: raise RuntimeError("SOURCE_RGB_SINGLE_ALPHA_HOLD")
    height,width=mask.shape
    with Image.open(io.BytesIO(source.original_file)) as image:
        rgba=ImageOps.exif_transpose(image).convert("RGBA")
        if rgba.size!=(width,height):
            rgba=rgba.resize((width,height),resample=Image.Resampling.NEAREST)
        original=np.asarray(rgba,dtype=np.uint8)
    if not np.array_equal(original[...,3]>=128,mask):
        raise RuntimeError("SOURCE_RGB_SINGLE_ALPHA_REPLAY_DRIFT")
    selected=court["selected_hypothesis"]
    yaw=math.radians(selected["yaw_degrees"]);rotated=xyz.copy()
    rotated[:,0]=math.cos(yaw)*xyz[:,0]+math.sin(yaw)*xyz[:,2]
    projected,camera=_project_fitted(rotated,mask,0)
    owners,bary=_owner_map(projected,f,width=width,height=height)
    interior=_interior(mask)&(original[...,3]==255)
    eligible=interior&(owners>=0)
    pixels=np.argwhere(eligible)
    stride=max(1,math.ceil(len(pixels)/MAX_PER_VIEW));pixels=pixels[::stride]
    yy,xx=pixels[:,0],pixels[:,1];count=len(pixels)
    manifest=dict(schema=SINGLE_SCHEMA,source_binding_sha256=source.source_binding_sha256,
        mesh_lineage_hash=mesh.mesh_lineage_hash,mesh_face_count=len(f),
        original_observation_count=1,address_pose="OBSERVATION_LBS_SAME_BIND_FACE",
        view_summaries=[dict(view_index=0,source_file_sha256=sha256(source.original_file).hexdigest(),
            derived_nearest_rgba_sha256=sha256(original.tobytes(order="C")).hexdigest(),
            alpha_interior_opaque_pixel_count=int(interior.sum()),
            fitted_unique_face_pixel_count=int(eligible.sum()),
            fitted_overlap_ambiguous_pixel_count=int((interior&(owners==-2)).sum()),
            fitted_uncovered_pixel_count=int((interior&(owners==-1)).sum()),
            stored_sample_count=count,deterministic_sample_stride=stride,raster_width=width,raster_height=height,
            projection=selected["camera_hypothesis"],source_camera_observed=False,
            source_depth_observed=False,source_visible_surface_id_known=False)],
        source_original_rgb_observation=True,rgb_values_are_nearest_resampled_original_pixels=True,
        face_correspondence_is_hypothesis_conditioned=True,overlapping_face_pixel_ownership_unqualified=True,
        unobserved_hidden_surfaces_color_unqualified=True,source_rgb_surface_ownership_qualified=False,
        source_camera_observed=False,source_depth_observed=False,
        pose_conditioned_source_visibility_qualified=False,native_source_rgb_render_parity_qualified=False,
        product_revision_minted=False,sample_count=count,max_samples_per_original_view=MAX_PER_VIEW,
        raster_coverage=_single_rgb_coverage_v1(mask,original,owners,owners[yy,xx],len(f)))
    arrays=dict(manifest_utf8=np.frombuffer(json.dumps(manifest,sort_keys=True,separators=(",",":"),
        allow_nan=False).encode(),dtype=np.uint8).copy(),view_index_u8=np.zeros(count,dtype=np.uint8),
        pixel_xy_u16=np.column_stack((xx,yy)).astype(np.uint16),face_index_i32=owners[yy,xx].astype(np.int32),
        barycentric_f32=bary[yy,xx].astype(np.float32),source_rgba_u8=original[yy,xx].astype(np.uint8))
    blob=_encode_npz_deterministic(arrays)
    decode_raw_source_rgb_image_plane_candidates_v1(blob)
    return blob,manifest

__all__ = [
    "SINGLE_SCHEMA","build_single_observation_rgb_candidates_v1",
    "SCHEMA", "ARTIFACT_TYPE", "MAX_ARTIFACT_BYTES",
    "build_raw_source_rgb_image_plane_candidates_v1",
    "decode_raw_source_rgb_image_plane_candidates_v1",
]
