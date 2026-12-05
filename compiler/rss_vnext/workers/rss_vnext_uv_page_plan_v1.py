from __future__ import annotations

"""Pieta-scale face-address-preserving UV paging preflight.

One M* and one global face order. Each UV page has independent texel space;
page IDs are NOT component, surface, visibility or drawable IDs. This module
defines a deterministic bounded page partition; it cannot assert that an old
RSUVT003 single-page player supports the new product scale.
"""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from typing import Sequence

SCHEMA = "RealSaS.RSSvNext.CanonicalUVPagePlan.v1"
MAX_PAGE_DIMENSION = 2048
MAX_PAGE_FACES = 4096
MAX_PAGES = 64
MAX_GLOBAL_PREVIEW_FACES = 81920
# Face address limit is distinct from the existing vertex/pose budget.
LEGACY_PRODUCT_PAGE_TILE = 32
COMPACT_PRODUCT_PAGE_TILE = 16
PRODUCT_PAGE_DIMENSION = 1024
DEFAULT_FACE_TILE = 32
DEFAULT_GUTTER = 2


@dataclass(frozen=True)
class CanonicalUVPageV1:
    page_id: int
    first_global_face_id: int
    face_count: int
    face_tile_px: int
    atlas_width_px: int
    atlas_height_px: int
    first_face_component_id: str | None
    last_face_component_id: str | None


@dataclass(frozen=True)
class CanonicalUVPagePlanV1:
    canonical_mesh_lineage_hash: str
    global_face_count: int
    page_count: int
    pages: tuple[CanonicalUVPageV1, ...]
    plan_sha256: str
    schema: str = SCHEMA
    one_canonical_mesh: bool = True
    page_index_is_not_component_identity: bool = True
    page_index_is_not_draw_order: bool = True
    global_depth_merge_required: bool = True
    product_graphics_runtime_paging_qualified: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pages"] = [asdict(p) for p in self.pages]
        return d


def _hash_payload(payload: dict) -> str:
    return sha256(json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()


def plan_canonical_uv_pages_v1(
    *, canonical_mesh_lineage_hash: str, face_count: int,
    face_component_ids: Sequence[str] | None = None,
    tile_px: int = DEFAULT_FACE_TILE,
    gutter_px: int = DEFAULT_GUTTER,
    page_dimension_px: int = MAX_PAGE_DIMENSION,
) -> CanonicalUVPagePlanV1:
    if (
        type(canonical_mesh_lineage_hash) is not str
        or len(canonical_mesh_lineage_hash) != 64
        or any(c not in "0123456789abcdef" for c in canonical_mesh_lineage_hash)
    ):
        raise ValueError("RSS_UV_PAGE_CANONICAL_MESH_LINEAGE_REQUIRED")
    if (
        type(face_count) is not int or face_count < 1
        or face_count > MAX_PAGES * MAX_PAGE_FACES
        or type(tile_px) is not int or tile_px < 8
        or type(gutter_px) is not int or gutter_px < 1
        or tile_px <= 2 * gutter_px + 1
        or type(page_dimension_px) is not int
        or not 1 <= page_dimension_px <= MAX_PAGE_DIMENSION
        or page_dimension_px // tile_px < 1
    ):
        raise ValueError("RSS_UV_PAGE_RESOURCE_POLICY")
    if face_component_ids is not None and (
        len(face_component_ids) != face_count
        or any(type(x) is not str or not x or len(x) > 192 for x in face_component_ids)
    ):
        raise ValueError("RSS_UV_PAGE_COMPONENT_ADDRESS_DRIFT")

    per_row = page_dimension_px // tile_px
    per_page = min(per_row * per_row, MAX_PAGE_FACES)
    if per_page < 1 or (face_count + per_page - 1) // per_page > MAX_PAGES:
        raise ValueError("RSS_UV_PAGE_RESOURCE_POLICY")
    pages = []
    for first in range(0, face_count, per_page):
        size = min(per_page, face_count - first)
        columns = min(per_row, size)
        rows = (size + columns - 1) // columns
        pages.append(CanonicalUVPageV1(
            page_id=len(pages), first_global_face_id=first,
            face_count=size, face_tile_px=tile_px,
            atlas_width_px=columns * tile_px,
            atlas_height_px=rows * tile_px,
            first_face_component_id=(
                face_component_ids[first] if face_component_ids is not None else None
            ),
            last_face_component_id=(
                face_component_ids[first + size - 1]
                if face_component_ids is not None else None
            ),
        ))
    unsigned = {
        "schema": SCHEMA,
        "canonical_mesh_lineage_hash": canonical_mesh_lineage_hash,
        "global_face_count": face_count,
        "pages": [asdict(p) for p in pages],
        "global_depth_merge_required": True,
        "product_graphics_runtime_paging_qualified": False,
    }
    return CanonicalUVPagePlanV1(
        canonical_mesh_lineage_hash=canonical_mesh_lineage_hash,
        global_face_count=face_count,
        page_count=len(pages), pages=tuple(pages),
        plan_sha256=_hash_payload(unsigned),
    )


def preview_uv_decoded_lower_bound_v1(plan: CanonicalUVPagePlanV1, *,
                                       generated: bool, adaptive: bool) -> int:
    """Conservative native preview byte lower bound, never a fit guarantee.

    RSUVT001/2 has 18 bytes per texel; RSUVT003 adds seven. The current
    adaptive policies cannot use less than a nonoverlapping 16px chart.
    Ignore optional role bytes and headers: the actual transport must
    still check its exact encoded size after baking.
    """
    qualify_canonical_uv_page_plan_v1(plan)
    if type(generated) is not bool or type(adaptive) is not bool:
        raise ValueError("RSS_UV_PREVIEW_CAPACITY_POLICY")
    if adaptive and any(p.face_tile_px!=32 for p in plan.pages):
        raise ValueError("RSS_UV_PREVIEW_CAPACITY_POLICY")
    texels=sum(p.face_count*16*16 if adaptive else
               p.atlas_width_px*p.atlas_height_px for p in plan.pages)
    return texels*(25 if generated else 18)+24*plan.global_face_count


def plan_product_uv_pages_v1(*, canonical_mesh_lineage_hash, face_count, compact=False):
    """Explicit fixed-density policies, with the same page-plan identity ABI."""
    if type(compact) is not bool or type(face_count) is not int or not 1<=face_count<=MAX_GLOBAL_PREVIEW_FACES:
        raise ValueError("RSS_UV_PRODUCT_PAGE_POLICY")
    return plan_canonical_uv_pages_v1(canonical_mesh_lineage_hash=canonical_mesh_lineage_hash,
        face_count=face_count, tile_px=COMPACT_PRODUCT_PAGE_TILE if compact else LEGACY_PRODUCT_PAGE_TILE,
        page_dimension_px=PRODUCT_PAGE_DIMENSION)


def reopen_product_uv_plan_v1(*, canonical_mesh_lineage_hash, face_count, page_count, plan_sha256):
    """Old CAS layout stores the plan hash; resolve only the two supported policies."""
    matches=[]
    for compact in (False,True):
        try:
            plan=plan_product_uv_pages_v1(canonical_mesh_lineage_hash=canonical_mesh_lineage_hash,
                face_count=face_count,compact=compact)
        except ValueError:
            continue
        if plan.page_count==page_count and plan.plan_sha256==plan_sha256:
            matches.append(plan)
    if len(matches)!=1:
        raise RuntimeError("RSS_UV_PAGED_CAS_PLAN")
    return matches[0]


def qualify_canonical_uv_page_plan_v1(plan: CanonicalUVPagePlanV1) -> None:
    if type(plan) is not CanonicalUVPagePlanV1:
        raise ValueError("RSS_UV_PAGE_PLAN_TYPE")
    rebuilt = plan_canonical_uv_pages_v1(
        canonical_mesh_lineage_hash=plan.canonical_mesh_lineage_hash,
        face_count=plan.global_face_count,
        tile_px=plan.pages[0].face_tile_px,
        page_dimension_px=MAX_PAGE_DIMENSION,
    )
    # A custom page dimension is validated by the original plan digest
    # below rather than assuming the default packing is always equivalent.
    unsigned = {
        "schema": SCHEMA,
        "canonical_mesh_lineage_hash": plan.canonical_mesh_lineage_hash,
        "global_face_count": plan.global_face_count,
        "pages": [asdict(p) for p in plan.pages],
        "global_depth_merge_required": True,
        "product_graphics_runtime_paging_qualified": False,
    }
    if (
        not plan.one_canonical_mesh
        or not plan.page_index_is_not_component_identity
        or not plan.page_index_is_not_draw_order
        or not plan.global_depth_merge_required
        or plan.product_graphics_runtime_paging_qualified
        or plan.page_count != len(plan.pages)
        or _hash_payload(unsigned) != plan.plan_sha256
        or sum(p.face_count for p in plan.pages) != plan.global_face_count
    ):
        raise ValueError("RSS_UV_PAGE_PLAN_INTEGRITY_DRIFT")
    expected = 0
    for i, p in enumerate(plan.pages):
        if (
            p.page_id != i or p.first_global_face_id != expected
            or not 1 <= p.face_count <= MAX_PAGE_FACES
            or p.atlas_width_px > MAX_PAGE_DIMENSION
            or p.atlas_height_px > MAX_PAGE_DIMENSION
            or p.face_tile_px <= 2*DEFAULT_GUTTER+1
            or p.atlas_width_px % p.face_tile_px
            or p.atlas_height_px % p.face_tile_px
            or p.atlas_width_px // p.face_tile_px
               * (p.atlas_height_px // p.face_tile_px) < p.face_count
        ):
            raise ValueError("RSS_UV_PAGE_FACE_COVERAGE_DRIFT")
        expected += p.face_count
    if expected != plan.global_face_count:
        raise ValueError("RSS_UV_PAGE_FACE_COVERAGE_DRIFT")


__all__ = [
    "SCHEMA", "MAX_PAGE_FACES", "MAX_PAGES", "CanonicalUVPageV1",
    "CanonicalUVPagePlanV1", "plan_canonical_uv_pages_v1",
    "qualify_canonical_uv_page_plan_v1",
]
