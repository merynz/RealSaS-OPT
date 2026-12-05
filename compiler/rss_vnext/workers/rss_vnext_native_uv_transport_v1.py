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


def iter_native_rss_vnext_uv_pages_v1(*, plan, page_atlas_cas: tuple[bytes, ...]):
    """Bind contiguous global face ranges to individual native texture pages.

    This candidate transport does not change global mesh identity, draw order
    or semantic roles. Every page must match the same bake plan and original
    source binding; missing, duplicated, reordered and foreign pages fail.
    """
    from .rss_vnext_uv_page_plan_v1 import qualify_canonical_uv_page_plan_v1, MAX_GLOBAL_PREVIEW_FACES
    qualify_canonical_uv_page_plan_v1(plan)
    if len(page_atlas_cas) != plan.page_count or not 1 <= plan.global_face_count <= MAX_GLOBAL_PREVIEW_FACES:
        raise RuntimeError("RSS_NATIVE_UV_PAGED_CARDINALITY")
    output = bytearray(PAGED_MAGIC)
    output.extend(struct.pack("<III",1,plan.global_face_count,plan.page_count))
    output.extend(_text(plan.canonical_mesh_lineage_hash))
    output.extend(_text(plan.plan_sha256))
    shared = None
    total = 0
    for page, blob in zip(plan.pages, page_atlas_cas, strict=True):
        arrays, meta = reopen_rss_vnext_uv_texture_atlas_v1(blob)
        del arrays
        if (
            meta.get("page_plan_sha256") != plan.plan_sha256
            or meta.get("page_index") != page.page_id
            or meta.get("first_global_face_id") != page.first_global_face_id
            or meta.get("face_count") != page.face_count
            or meta.get("global_face_count") != plan.global_face_count
            or meta.get("page_count") != plan.page_count
            or meta.get("adaptive_reference_atlas_size",meta.get("atlas_size")) != [page.atlas_width_px,page.atlas_height_px]
            or meta.get("face_tile_size") != page.face_tile_px
            or meta.get("page_is_not_component_or_draw_order") is not True
            or meta.get("global_generated_occlusion") is not
                meta.get("generated_rgb_uv_donor_present")
        ):
            raise RuntimeError("RSS_NATIVE_UV_PAGED_PLAN_DRIFT")
        binding = tuple(meta.get(k) for k in (
            "original_source_binding_sha256","original_rgb_candidate_sha256","source_view_count",
            "neural_graphics_scene_content_sha256","neural_graphics_logits_sha256",
            "surface_appearance_policy","surface_appearance_subdivision","surface_appearance_logits_sha256",
            "surface_material_opacity_policy","surface_material_opacity_logits_sha256",
            "adaptive_uv_policy",
            "generated_views_content_sha256","generated_rgb_uv_donor_present",
            "semantic_role_schema_id","semantic_role_count",
        ))
        if shared is None:
            shared = binding
            output.extend(_text(binding[0]))
            total=len(output)
            yield bytes(output)
        elif binding != shared:
            raise RuntimeError("RSS_NATIVE_UV_PAGED_SOURCE_OR_MODEL_DRIFT")
        native = encode_native_rss_vnext_uv_v1(
            uv_atlas_cas=blob, canonical_mesh_lineage_hash=plan.canonical_mesh_lineage_hash,
            _page_transport=True,
        )
        total+=8+len(native)
        if total > MAX_PAGED_NATIVE_BYTES:
            raise RuntimeError("RSS_NATIVE_UV_PAGED_TOTAL_BUDGET")
        yield struct.pack("<II",page.first_global_face_id,len(native))
        yield native
        del native


def encode_native_rss_vnext_uv_pages_v1(*, plan, page_atlas_cas: tuple[bytes, ...]) -> bytes:
    """Compatibility byte materialization for legacy callers and witnesses."""
    output=bytearray()
    for chunk in iter_native_rss_vnext_uv_pages_v1(plan=plan,page_atlas_cas=page_atlas_cas):
        output.extend(chunk)
    return bytes(output)


PAGED_CAS_MAGIC = b"RSUVPC01"
MAX_PAGED_CAS_BYTES = 96 * 1024 * 1024
from .rss_vnext_uv_page_plan_v1 import (
    plan_product_uv_pages_v1, reopen_product_uv_plan_v1,
    LEGACY_PRODUCT_PAGE_TILE as PRODUCT_PAGE_TILE, COMPACT_PRODUCT_PAGE_TILE,
    PRODUCT_PAGE_DIMENSION, MAX_PAGES,
)


def compile_product_uv_candidate_v1(*, mesh, source_rgb_candidates: bytes,
                                    paged: bool = False, adaptive_flat: bool = False,
                                    adaptive_detail: bool = False,
                                    native_preview_required: bool = False, compact16: bool = False, **kwargs):
    from .rss_vnext_uv_texture_atlas_v1 import (
        compile_rss_vnext_uv_texture_atlas_v1, compile_rss_vnext_uv_texture_pages_v1)
    if (type(compact16) is not bool or (compact16 and (not paged or adaptive_flat or adaptive_detail))
        or type(native_preview_required) is not bool or type(adaptive_flat) is not bool or type(adaptive_detail) is not bool
        or (adaptive_flat and adaptive_detail) or ((adaptive_flat or adaptive_detail) and not paged)):
        raise RuntimeError("UV_FLAT_COMPACTION_PAGED_ONLY")
    if not paged:
        return compile_rss_vnext_uv_texture_atlas_v1(
            mesh=mesh,source_rgb_candidates=source_rgb_candidates,**kwargs)
    if native_preview_required:
        from .rss_vnext_uv_page_plan_v1 import (plan_canonical_uv_pages_v1,
            preview_uv_decoded_lower_bound_v1, MAX_GLOBAL_PREVIEW_FACES)
        if len(mesh.faces)>MAX_GLOBAL_PREVIEW_FACES:
            raise RuntimeError("RSS_UV_PREVIEW_GLOBAL_ADDRESS_BUDGET")
        preflight=plan_product_uv_pages_v1(
            canonical_mesh_lineage_hash=mesh.mesh_lineage_hash, face_count=len(mesh.faces),compact=compact16)
        minimum=preview_uv_decoded_lower_bound_v1(preflight,
            generated=kwargs.get("generated_view_rgba") is not None,
            adaptive=adaptive_flat or adaptive_detail)
        if minimum>MAX_PAGED_NATIVE_BYTES:
            raise RuntimeError(f"RSS_UV_PREVIEW_DECODED_BUDGET_LOWER_BOUND:{minimum}>{MAX_PAGED_NATIVE_BYTES}")
    plan,pages=compile_rss_vnext_uv_texture_pages_v1(
        mesh=mesh,source_rgb_candidates=source_rgb_candidates,
        tile_px=COMPACT_PRODUCT_PAGE_TILE if compact16 else PRODUCT_PAGE_TILE,page_dimension_px=PRODUCT_PAGE_DIMENSION,
        adaptive_flat=adaptive_flat,adaptive_detail=adaptive_detail,**kwargs)
    output=bytearray(PAGED_CAS_MAGIC)
    output.extend(struct.pack("<II",plan.global_face_count,plan.page_count))
    output.extend(_text(plan.canonical_mesh_lineage_hash))
    output.extend(_text(plan.plan_sha256))
    for page in pages:
        if len(output)+4+len(page)>MAX_PAGED_CAS_BYTES:
            raise RuntimeError("RSS_UV_PAGED_CAS_BUDGET")
        output.extend(struct.pack("<I",len(page)))
        output.extend(page)
    blob=bytes(output)
    _,_,meta=reopen_product_uv_pages_v1(blob)
    return blob,meta


def reopen_product_uv_pages_v1(blob: bytes):
    from .rss_vnext_uv_page_plan_v1 import plan_canonical_uv_pages_v1, MAX_GLOBAL_PREVIEW_FACES
    if (type(blob) is not bytes or not blob.startswith(PAGED_CAS_MAGIC)
            or not 152<=len(blob)<=MAX_PAGED_CAS_BYTES):
        raise RuntimeError("RSS_UV_PAGED_CAS_FORMAT")
    faces,count=struct.unpack_from("<II",blob,8)
    if not 1<=faces<=MAX_GLOBAL_PREVIEW_FACES or not 1<=count<=MAX_PAGES:
        raise RuntimeError("RSS_UV_PAGED_CAS_CARDINALITY")
    pos=16
    def read_digest():
        nonlocal pos
        if pos+68>len(blob) or struct.unpack_from("<I",blob,pos)[0]!=64:
            raise RuntimeError("RSS_UV_PAGED_CAS_DIGEST")
        value=blob[pos+4:pos+68].decode("ascii")
        if _text(value)!=blob[pos:pos+68]:
            raise RuntimeError("RSS_UV_PAGED_CAS_DIGEST")
        pos+=68
        return value
    mesh_hash=read_digest()
    plan_hash=read_digest()
    plan=reopen_product_uv_plan_v1(canonical_mesh_lineage_hash=mesh_hash,
        face_count=faces,page_count=count,plan_sha256=plan_hash)
    pages=[]
    manifests=[]
    for page in plan.pages:
        if pos+4>len(blob):
            raise RuntimeError("RSS_UV_PAGED_CAS_TRUNCATED")
        size=struct.unpack_from("<I",blob,pos)[0]
        pos+=4
        if not 1<=size<=MAX_PAGED_CAS_BYTES or pos+size>len(blob):
            raise RuntimeError("RSS_UV_PAGED_CAS_TRUNCATED")
        part=blob[pos:pos+size]
        pos+=size
        _,meta=reopen_rss_vnext_uv_texture_atlas_v1(part)
        if (meta.get("canonical_mesh_lineage_hash")!=mesh_hash
            or meta.get("page_plan_sha256")!=plan_hash
            or meta.get("page_index")!=page.page_id
            or meta.get("first_global_face_id")!=page.first_global_face_id
            or meta.get("face_count")!=page.face_count
            or meta.get("global_face_count")!=faces
            or meta.get("page_count")!=count
            or meta.get("adaptive_reference_atlas_size",meta.get("atlas_size"))!=[page.atlas_width_px,page.atlas_height_px]
            or meta.get("face_tile_size")!=page.face_tile_px
            or meta.get("page_is_not_component_or_draw_order") is not True
            or meta.get("global_generated_occlusion") is not
                meta.get("generated_rgb_uv_donor_present")):
            raise RuntimeError("RSS_UV_PAGED_CAS_PAGE_PARENT")
        if manifests:
            for key in ("original_source_binding_sha256","original_rgb_candidate_sha256","source_view_count",
                        "neural_graphics_scene_content_sha256","neural_graphics_logits_sha256",
            "surface_appearance_policy","surface_appearance_subdivision","surface_appearance_logits_sha256",
            "surface_material_opacity_policy","surface_material_opacity_logits_sha256",
            "adaptive_uv_policy",
                        "generated_views_content_sha256","generated_rgb_uv_donor_present",
                        "semantic_role_schema_id","semantic_role_count"):
                if meta.get(key)!=manifests[0].get(key):
                    raise RuntimeError("RSS_UV_PAGED_CAS_SHARED_PARENT")
        pages.append(part)
        manifests.append(meta)
    if pos!=len(blob):
        raise RuntimeError("RSS_UV_PAGED_CAS_TRAILING")
    first=manifests[0]
    summary={
        "schema":"RealSaS.RSSvNext.MeshUVTexturePagesCandidate.v1",
        "canonical_mesh_lineage_hash":mesh_hash,
        "original_rgb_candidate_sha256":first["original_rgb_candidate_sha256"],
        "original_source_binding_sha256":first["original_source_binding_sha256"],
        "face_count":faces,"page_count":count,"page_plan_sha256":plan_hash,
        "atlas_size":None,"page_atlas_sizes":[m["atlas_size"] for m in manifests],
        "page_chart_policy":"FIXED16_V1" if plan.pages[0].face_tile_px==COMPACT_PRODUCT_PAGE_TILE else "LEGACY32_V1",
        "source_view_count":first.get("source_view_count",2),
        "source_view_color_texel_counts":[sum(m["source_view_color_texel_counts"][i]
                                             for m in manifests) for i in range(2)],
        "source_view_conflict_texel_count":sum(m["source_view_conflict_texel_count"] for m in manifests),
        "neural_graphics_color_texel_count":sum(m["neural_graphics_color_texel_count"] for m in manifests),
        "neural_graphics_scene_content_sha256":first["neural_graphics_scene_content_sha256"],
        "semantic_role_sublayer_is_model_candidate_not_source_truth":first["semantic_role_sublayer_is_model_candidate_not_source_truth"],
        "semantic_role_schema_id":first["semantic_role_schema_id"],
        "semantic_role_count":first["semantic_role_count"],
        "semantic_face_abstention_count":(
            sum(m["semantic_face_abstention_count"] for m in manifests)
            if first["semantic_role_count"] else None),
        "generated_rgb_uv_donor_present":first["generated_rgb_uv_donor_present"],
        "generated_view_candidate_texels":sum(m.get("generated_view_candidate_texels",0) for m in manifests),
        "source_3d_surface_ownership_verified":False,
        "product_revision_minted":False,
        "draw_order_is_not_texture_atlas_authority":True,
    }
    for key in ("surface_appearance_policy","surface_appearance_subdivision",
                "surface_appearance_logits_sha256","surface_appearance_source_authority"):
        if key in first:
            summary[key]=first[key]
    for key in ("surface_material_opacity_policy","surface_material_opacity_logits_sha256",
                "surface_material_opacity_source_authority","surface_material_opacity_inferred_layer_only"):
        if key in first:
            summary[key]=first[key]
    if "adaptive_uv_policy" in first:
        summary.update({"adaptive_uv_policy":first["adaptive_uv_policy"],
            "adaptive_reduced_face_count":sum(m["adaptive_reduced_face_count"] for m in manifests),
            "adaptive_saved_texels":sum(m["adaptive_saved_texels"] for m in manifests),
            "adaptive_reference_atlas_sizes":[m["adaptive_reference_atlas_size"] for m in manifests],
            "adaptive_source_quality_qualified":False})
    if first.get("adaptive_uv_policy")=="DETAIL_RESIDUAL_UV_ALLOCATION_V1":
        for key in ("detail_upgraded_face_count","detail_probe_count",
                    "detail_accepted_residual_before_sum","detail_accepted_residual_after_sum"):
            summary[key]=sum(m[key] for m in manifests)
        summary["detail_residual_domain"]=first["detail_residual_domain"]
    return plan,tuple(pages),summary


def reopen_product_uv_candidate_v1(blob: bytes):
    if blob.startswith(PAGED_CAS_MAGIC):
        return None,reopen_product_uv_pages_v1(blob)[2]
    return reopen_rss_vnext_uv_texture_atlas_v1(blob)


def encode_product_stored_uv_v1(*, uv_atlas_cas: bytes,canonical_mesh_lineage_hash: str):
    """Active lossless preview path: page-local native conversion and encoding."""
    from .rss_vnext_texture_archive_codec_v1 import encode_texture_archive_stream_v1
    if uv_atlas_cas.startswith(PAGED_CAS_MAGIC):
        plan,pages,meta=reopen_product_uv_pages_v1(uv_atlas_cas)
        if plan.canonical_mesh_lineage_hash!=canonical_mesh_lineage_hash:
            raise RuntimeError("RSS_NATIVE_UV_PAGED_PARENT")
        stored,receipt=encode_texture_archive_stream_v1(
            iter_native_rss_vnext_uv_pages_v1(plan=plan,page_atlas_cas=pages))
        return stored,meta,receipt,True
    from .rss_vnext_texture_archive_codec_v1 import (
        encode_texture_archive_v1,texture_archive_manifest_v1)
    raw,meta=encode_product_native_uv_v1(uv_atlas_cas=uv_atlas_cas,
        canonical_mesh_lineage_hash=canonical_mesh_lineage_hash)
    stored=encode_texture_archive_v1(raw)
    return stored,meta,texture_archive_manifest_v1(raw,stored),False


def encode_product_native_uv_v1(*, uv_atlas_cas: bytes,canonical_mesh_lineage_hash: str):
    if uv_atlas_cas.startswith(PAGED_CAS_MAGIC):
        plan,pages,meta=reopen_product_uv_pages_v1(uv_atlas_cas)
        if plan.canonical_mesh_lineage_hash!=canonical_mesh_lineage_hash:
            raise RuntimeError("RSS_NATIVE_UV_PAGED_PARENT")
        return encode_native_rss_vnext_uv_pages_v1(plan=plan,page_atlas_cas=pages),meta
    _,meta=reopen_rss_vnext_uv_texture_atlas_v1(uv_atlas_cas)
    return encode_native_rss_vnext_uv_v1(
        uv_atlas_cas=uv_atlas_cas,canonical_mesh_lineage_hash=canonical_mesh_lineage_hash),meta


__all__ = ["MAGIC", "VERSION", "encode_native_rss_vnext_uv_v1",
           "PAGED_MAGIC", "encode_native_rss_vnext_uv_pages_v1",
           "PAGED_CAS_MAGIC", "compile_product_uv_candidate_v1",
           "reopen_product_uv_candidate_v1", "reopen_product_uv_pages_v1",
           "encode_product_native_uv_v1"]
