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


def test_dense_address_plan_does_not_promise_decoded_texture_fit():
    from compiler.rss_vnext.workers.rss_vnext_uv_page_plan_v1 import (
        MAX_GLOBAL_PREVIEW_FACES, preview_uv_decoded_lower_bound_v1,
    )
    plan=plan_canonical_uv_pages_v1(
        canonical_mesh_lineage_hash="a"*64,face_count=65536,
        tile_px=32,page_dimension_px=1024)
    assert plan.global_face_count==65536 and plan.page_count==64
    assert plan.pages[-1].first_global_face_id==64512
    assert preview_uv_decoded_lower_bound_v1(plan,generated=True,adaptive=False)==65536*(1024*25+24)
    assert preview_uv_decoded_lower_bound_v1(plan,generated=True,adaptive=True)==65536*(256*25+24)
    assert preview_uv_decoded_lower_bound_v1(plan,generated=False,adaptive=True)>128*1024*1024
    with pytest.raises(ValueError,match="RESOURCE_POLICY"):
        plan_canonical_uv_pages_v1(canonical_mesh_lineage_hash="a"*64,
                                  face_count=65537,tile_px=32,page_dimension_px=1024)


def test_impossible_dense_preview_rejected_before_atlas_bake(monkeypatch):
    from types import SimpleNamespace
    from compiler.rss_vnext.workers.rss_vnext_native_uv_transport_v1 import compile_product_uv_candidate_v1
    from compiler.rss_vnext.workers import rss_vnext_uv_texture_atlas_v1 as atlas
    class BakeReached(Exception):
        pass
    def reached(**kwargs):
        raise BakeReached()
    monkeypatch.setattr(atlas,"compile_rss_vnext_uv_texture_pages_v1",reached)
    mesh=SimpleNamespace(faces=range(33338),mesh_lineage_hash="a"*64)
    with pytest.raises(RuntimeError,match="RSS_UV_PREVIEW_DECODED_BUDGET_LOWER_BOUND"):
        compile_product_uv_candidate_v1(mesh=mesh,source_rgb_candidates=b"",
            paged=True,native_preview_required=True,generated_view_rgba=object())
    # The adaptive lower bound now fits the decoded paged envelope.
    # This permits baking, NOT a stored archive or GPU residency guarantee.
    for policy in ("adaptive","detail"):
        with pytest.raises(BakeReached):
            compile_product_uv_candidate_v1(mesh=mesh,source_rgb_candidates=b"",
                paged=True,native_preview_required=True,adaptive_flat=policy=="adaptive",
                adaptive_detail=policy=="detail",generated_view_rgba=object())


def test_dense_appearance_lattice_keeps_fixed_query_budget():
    from models.rss_vnext.surface_appearance_lattice_v1 import lattice_subdivision_v1,MAX_QUERIES,MAX_LATTICE_FACES
    for count in (32768,32769,65536,72781,MAX_LATTICE_FACES):
        n=lattice_subdivision_v1(count)
        assert count*(n+1)*(n+2)//2<=MAX_QUERIES
    with pytest.raises(ValueError,match="FACE_BUDGET"):
        lattice_subdivision_v1(MAX_LATTICE_FACES+1)


def test_compact_product_page_plan_reopens_pieta_without_dropping_faces():
    from compiler.rss_vnext.workers.rss_vnext_uv_page_plan_v1 import (
        plan_product_uv_pages_v1,reopen_product_uv_plan_v1,preview_uv_decoded_lower_bound_v1,
        MAX_GLOBAL_PREVIEW_FACES,
    )
    import pytest
    n=72781
    with pytest.raises(ValueError,match="RESOURCE_POLICY"):
        plan_product_uv_pages_v1(canonical_mesh_lineage_hash="a"*64,face_count=n)
    p=plan_product_uv_pages_v1(canonical_mesh_lineage_hash="a"*64,face_count=n,compact=True)
    assert p.page_count==18 and p.pages[-1].first_global_face_id==69632
    assert sum(x.face_count for x in p.pages)==n
    assert all(x.face_tile_px==16 for x in p.pages)
    assert sum(x.atlas_width_px*x.atlas_height_px*25+x.face_count*96+512 for x in p.pages)<512*1024*1024
    assert preview_uv_decoded_lower_bound_v1(p,generated=False,adaptive=False)<512*1024*1024
    assert reopen_product_uv_plan_v1(canonical_mesh_lineage_hash="a"*64,face_count=n,
        page_count=p.page_count,plan_sha256=p.plan_sha256)==p
    with pytest.raises(RuntimeError,match="CAS_PLAN"):
        reopen_product_uv_plan_v1(canonical_mesh_lineage_hash="a"*64,face_count=n,
            page_count=p.page_count,plan_sha256="b"*64)
    with pytest.raises(ValueError,match="PRODUCT_PAGE_POLICY"):
        plan_product_uv_pages_v1(canonical_mesh_lineage_hash="a"*64,
            face_count=MAX_GLOBAL_PREVIEW_FACES+1,compact=True)
