from __future__ import annotations

"""Reuse the existing canonical UV pages for a single-front native reference run.

The final indexed mesh must already have its own qualified canonical lineage.
Generated views are donors, never original observations or opacity truth.
"""
from hashlib import sha256
import json
import numpy as np
from .rss_vnext_source_rgb_projection_candidate_v1 import build_single_front_rgb_candidates_v1
from .rss_vnext_uv_texture_atlas_v1 import compile_rss_vnext_uv_texture_pages_v1

SCHEMA="BUSTED.ReferenceGeneratedUVBridge.v1"


def tensor_digest(x):
    a=np.ascontiguousarray(x)
    return sha256(json.dumps({"dtype":str(a.dtype),"shape":list(a.shape)},
                   sort_keys=True,separators=(",",":")).encode()+b"\0"+a.tobytes()).hexdigest()


def generated_normal_support_v1(normal_rgb):
    """Released StdGEN background-color heuristic, not measured alpha."""
    n=np.asarray(normal_rgb)
    if n.ndim!=4 or n.shape[:2]!=(6,3) or not np.isfinite(n).all() or np.any((n<0)|(n>1)):
        raise ValueError("REFERENCE_UV_NORMAL_BANK")
    u=np.rint(n*255).astype(np.int16)
    mask=(np.abs(u-u[:,:,:1,:1]).sum(axis=1)>80)
    # Reference color projection erodes one pixel; out-of-image treated as
    # unknown support instead of extrapolating alpha beyond the generated view.
    pad=np.pad(mask,((0,0),(1,1),(1,1)),constant_values=False)
    h,w=mask.shape[1:]
    eroded=np.logical_and.reduce([pad[:,dy:dy+h,dx:dx+w] for dy in range(3) for dx in range(3)])
    return eroded[:,None].astype(np.float32)


def compile_reference_single_front_uv_v1(*, original_file,mesh,generated_rgb,normal_rgb,
                                        generated_cameras,receipt,tile_px=32,page_dimension_px=1024):
    rgb=np.asarray(generated_rgb,dtype=np.float32)
    normals=np.asarray(normal_rgb,dtype=np.float32)
    cameras=np.asarray(generated_cameras,dtype=np.float32)
    if (rgb.ndim!=4 or rgb.shape[:2]!=(6,3) or normals.shape!=rgb.shape
        or cameras.shape!=(6,13) or not np.isfinite(rgb).all()
        or np.any((rgb<0)|(rgb>1))):
        raise ValueError("REFERENCE_UV_BANK_SHAPE")
    support=generated_normal_support_v1(normals)
    rgba=np.concatenate((rgb,support),axis=1)
    identity=dict(schema=SCHEMA,source_file_sha256=sha256(original_file).hexdigest(),
                  mesh_lineage_hash=mesh.mesh_lineage_hash,generated_rgb_sha256=tensor_digest(rgb),
                  normal_rgb_sha256=tensor_digest(normals),generated_cameras_sha256=tensor_digest(cameras),
                  generated_camera_projection_independently_qualified=True,
                  generated_views_are_original_observations=False,
                  generated_support_policy="NORMAL_CORNER_RGB_L1_80_ERODE1_INFERRED",
                  generated_model_prediction_as_teacher=False)
    if any(receipt.get(k)!=v for k,v in identity.items()):
        raise ValueError("REFERENCE_UV_RECEIPT_DRIFT")
    source,manifest=build_single_front_rgb_candidates_v1(original_file=original_file,mesh=mesh)
    view_sha=sha256(json.dumps(identity,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    plan,pages=compile_rss_vnext_uv_texture_pages_v1(mesh=mesh,source_rgb_candidates=source,
        tile_px=tile_px,page_dimension_px=page_dimension_px,generated_view_rgba=rgba,
        generated_virtual_cameras=cameras,generated_views_content_sha256=view_sha,
        generated_source_binding_sha256=manifest["source_binding_sha256"])
    return dict(plan=plan,pages=pages,source_rgb_candidates=source,
                generated_bank_sha256=view_sha,authority="UNQUALIFIED_REFERENCE_UV_CANDIDATE",
                source_view_count=1,generated_view_count=6,material_opacity_qualified=False)
