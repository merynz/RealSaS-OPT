from __future__ import annotations

"""Transport the *existing* CAS UV atlas into a native 2D compositor.

This is a byte-level adapter, not new canonical evidence or a second UV
authority. The source/learned color separation and uncertainty survive the
round trip. RuntimeGraphics remains the independent visibility/order owner.
"""

from hashlib import sha256
import struct

import numpy as np

from .rss_vnext_uv_texture_atlas_v1 import (
    reopen_rss_vnext_uv_texture_atlas_v1,
)

MAGIC = b"RSUVT001"
VERSION = 1
MAX_NATIVE_BYTES = 128 * 1024 * 1024
_ASSET_KIND = "RSS_VNEXT_UV_TEXTURE_CANDIDATE_NOT_SOURCE_SURFACE_TRUTH"


def _text(value: str) -> bytes:
    body = value.encode("ascii")
    if len(body) != 64 or any(byte not in b"0123456789abcdef" for byte in body):
        raise RuntimeError("RSS_NATIVE_UV_SHA256_FORMAT")
    return struct.pack("<I", len(body)) + body


def encode_native_rss_vnext_uv_v1(
    *, uv_atlas_cas: bytes,
    canonical_mesh_lineage_hash: str,
    _page_transport: bool = False,
) -> bytes:
    arrays, receipt = reopen_rss_vnext_uv_texture_atlas_v1(uv_atlas_cas)
    if ("page_plan_sha256" in receipt) != _page_transport:
        raise RuntimeError("RSS_NATIVE_UV_PAGE_REQUIRES_BOUND_ENVELOPE")
    if (
        receipt["canonical_mesh_lineage_hash"] != canonical_mesh_lineage_hash
        or receipt.get("source_3d_surface_ownership_verified") is not False
        or receipt.get("draw_order_is_not_texture_atlas_authority") is not True
        or receipt.get("neural_graphics_rgb_is_inferred_not_observed") is not True
        or receipt.get("neural_completion_never_overwrites_original_rgb_layers")
        is not True
        or receipt.get("product_revision_minted") is not False
    ):
        raise RuntimeError("RSS_NATIVE_UV_PARENT_OR_AUTHORITY_DRIFT")

    width, height = receipt["atlas_size"]
    faces = receipt["face_count"]
    has_roles = (
        receipt.get("semantic_role_sublayer_is_model_candidate_not_source_truth")
        is True
    )
    has_generated=receipt.get("generated_rgb_uv_donor_present") is True
    # V3 keeps both source layers, independent same-H inference and a THIRD
    # generated-only RGB hypothesis. Older V1/V2 archives are byte compatible.
    output = bytearray(
        b"RSUVT003" if has_generated else b"RSUVT002" if has_roles else MAGIC
    )
    output.extend(struct.pack(
        "<IIIII", 3 if has_generated else 2 if has_roles else VERSION,
        width, height, faces, 3,
    ))
    output.extend(_text(canonical_mesh_lineage_hash))
    output.extend(_text(sha256(uv_atlas_cas).hexdigest()))
    output.extend(_text(
        receipt["original_source_binding_sha256"]
    ))

    # Preserve the face-local indexed UV coordinates for every canonical
    # triangle. Vertex/frame motion never changes these texture addresses.
    raw_fields = (
        ("face_vertex_uv_f32", "<f4"),
        ("texture_rgba_u8", "u1"),
        ("texture_source_sample_mask_u8", "u1"),
        ("neural_rgb_candidate_rgba_u8", "u1"),
        ("neural_rgb_candidate_mask_u8", "u1"),
        ("source_view_conflict_u8", "u1"),
        ("neural_rgb_log_uncertainty_f16", "<f2"),
    )
    for key, dtype in raw_fields:
        field = np.ascontiguousarray(arrays[key], dtype=np.dtype(dtype))
        output.extend(field.tobytes(order="C"))
    if has_roles or has_generated:
        output.extend(struct.pack("<I", receipt["semantic_role_count"]
                                  if has_roles else 0))
    if has_roles:
        role_probs = np.ascontiguousarray(
            arrays["face_presentation_role_probabilities_f32"], dtype="<f4",
        )
        chosen = np.ascontiguousarray(
            arrays["face_presentation_role_primary_u8"], dtype=np.uint8,
        )
        if (
            role_probs.shape != (faces, receipt["semantic_role_count"])
            or chosen.shape != (faces,)
        ):
            raise RuntimeError("RSS_NATIVE_UV_SEMANTIC_FACE_ADDRESS_DRIFT")
        output.extend(_text(sha256(
            receipt["semantic_role_schema_id"].encode("ascii"),
        ).hexdigest()))
        output.extend(role_probs.tobytes(order="C"))
        output.extend(chosen.tobytes(order="C"))
    if has_generated:
        for key, dtype in (
            ("generated_rgb_candidate_rgba_u8", "u1"),
            ("generated_rgb_candidate_mask_u8", "u1"),
            ("generated_rgb_candidate_confidence_u8", "u1"),
            ("generated_rgb_candidate_view_u8", "u1"),
        ):
            output.extend(np.ascontiguousarray(
                arrays[key], dtype=np.dtype(dtype),
            ).tobytes(order="C"))
    if not len(output) <= MAX_NATIVE_BYTES:
        raise RuntimeError("RSS_NATIVE_UV_TRANSPORT_RESOURCE_BUDGET")
    return bytes(output)


PAGED_MAGIC = b"RSUVP001"
MAX_PAGED_NATIVE_BYTES = 512 * 1024 * 1024


def encode_native_rss_vnext_uv_pages_v1(*, plan, page_atlas_cas: tuple[bytes, ...]) -> bytes:
    """Bind contiguous global face ranges to individual native texture pages.

    This candidate transport does not change global mesh identity, draw order
    or semantic roles. Every page must match the same bake plan and original
    source binding; missing, duplicated, reordered and foreign pages fail.
    """
    from .rss_vnext_uv_page_plan_v1 import qualify_canonical_uv_page_plan_v1
    qualify_canonical_uv_page_plan_v1(plan)
    if len(page_atlas_cas) != plan.page_count or not 1 <= plan.global_face_count <= 32768:
        raise RuntimeError("RSS_NATIVE_UV_PAGED_CARDINALITY")
    output = bytearray(PAGED_MAGIC)
    output.extend(struct.pack("<III",1,plan.global_face_count,plan.page_count))
    output.extend(_text(plan.canonical_mesh_lineage_hash))
    output.extend(_text(plan.plan_sha256))
    shared = None
    for page, blob in zip(plan.pages, page_atlas_cas, strict=True):
        _, meta = reopen_rss_vnext_uv_texture_atlas_v1(blob)
        if (
            meta.get("page_plan_sha256") != plan.plan_sha256
            or meta.get("page_index") != page.page_id
            or meta.get("first_global_face_id") != page.first_global_face_id
            or meta.get("face_count") != page.face_count
            or meta.get("global_face_count") != plan.global_face_count
            or meta.get("page_count") != plan.page_count
            or meta.get("atlas_size") != [page.atlas_width_px,page.atlas_height_px]
            or meta.get("face_tile_size") != page.face_tile_px
            or meta.get("page_is_not_component_or_draw_order") is not True
            or meta.get("global_generated_occlusion") is not
                meta.get("generated_rgb_uv_donor_present")
        ):
            raise RuntimeError("RSS_NATIVE_UV_PAGED_PLAN_DRIFT")
        binding = tuple(meta.get(k) for k in (
            "original_source_binding_sha256","original_rgb_candidate_sha256",
            "neural_graphics_scene_content_sha256","neural_graphics_logits_sha256",
            "generated_views_content_sha256","generated_rgb_uv_donor_present",
            "semantic_role_schema_id","semantic_role_count",
        ))
        if shared is None:
            shared = binding
            output.extend(_text(binding[0]))
        elif binding != shared:
            raise RuntimeError("RSS_NATIVE_UV_PAGED_SOURCE_OR_MODEL_DRIFT")
        native = encode_native_rss_vnext_uv_v1(
            uv_atlas_cas=blob, canonical_mesh_lineage_hash=plan.canonical_mesh_lineage_hash,
            _page_transport=True,
        )
        if len(output) + 8 + len(native) > MAX_PAGED_NATIVE_BYTES:
            raise RuntimeError("RSS_NATIVE_UV_PAGED_TOTAL_BUDGET")
        output.extend(struct.pack("<II",page.first_global_face_id,len(native)))
        output.extend(native)
    return bytes(output)


__all__ = ["MAGIC", "VERSION", "encode_native_rss_vnext_uv_v1",
           "PAGED_MAGIC", "encode_native_rss_vnext_uv_pages_v1"]
