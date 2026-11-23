from __future__ import annotations

from dataclasses import replace
import pytest

from compiler.rss_vnext.workers.rss_vnext_uv_page_plan_v1 import (
    plan_canonical_uv_pages_v1,
    qualify_canonical_uv_page_plan_v1,
)


def test_pieta_full_source_faces_covered_without_lod_or_collapsed_identity():
    labels = ["armor"] * 30_050 + ["cloth"] * 12_528 + ["other"] * (72_781 - 42_578)
    plan = plan_canonical_uv_pages_v1(
        canonical_mesh_lineage_hash="a" * 64,
        face_count=72_781, face_component_ids=labels,
    )
    assert plan.page_count == 18
    assert plan.pages[0].face_count == 4096
    assert plan.pages[-1].face_count == 72_781 - 4096 * 17
    assert plan.pages[-1].first_global_face_id == 4096 * 17
    assert max(p.atlas_width_px for p in plan.pages) <= 2048
    assert max(p.atlas_height_px for p in plan.pages) <= 2048
    assert plan.global_depth_merge_required
    assert not plan.product_graphics_runtime_paging_qualified
    qualify_canonical_uv_page_plan_v1(plan)


def test_page_identity_is_not_mesh_component_identity():
    plan = plan_canonical_uv_pages_v1(
        canonical_mesh_lineage_hash="b" * 64,
        face_count=5000, face_component_ids=["wing"] * 5000,
    )
    assert plan.page_count == 2
    assert all(p.first_face_component_id == "wing" for p in plan.pages)
    assert all(p.last_face_component_id == "wing" for p in plan.pages)


@pytest.mark.parametrize("kwargs", [
    {"face_count": 0}, {"face_count": 262_145},
    {"face_count": 100, "tile_px": 4},
    {"face_count": 100, "gutter_px": 16},
    {"face_count": 100, "page_dimension_px": 3000},
    {"face_count": 10, "face_component_ids": ["armor"] * 9},
])
def test_invalid_page_inputs_fail_closed(kwargs):
    with pytest.raises(ValueError):
        plan_canonical_uv_pages_v1(
            canonical_mesh_lineage_hash="0" * 64, **kwargs,
        )


def test_reordered_or_forged_page_receipt_rejected():
    p = plan_canonical_uv_pages_v1(
        canonical_mesh_lineage_hash="e" * 64, face_count=8000,
    )
    forged = replace(p, pages=(p.pages[1], p.pages[0]))
    with pytest.raises(ValueError, match="INTEGRITY_DRIFT|FACE_COVERAGE"):
        qualify_canonical_uv_page_plan_v1(forged)
    with pytest.raises(ValueError, match="INTEGRITY_DRIFT"):
        qualify_canonical_uv_page_plan_v1(
            replace(p, product_graphics_runtime_paging_qualified=True),
        )
