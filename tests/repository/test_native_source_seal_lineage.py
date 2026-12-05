from copy import deepcopy
import pytest

from tools import verify_native_runtime_source_seal_v2 as seal


def chain():
    return seal._load_json(seal.BASE), [seal._load_json(path) for path in seal.EXTENSION_PATHS]


def test_immutable_v4_without_closure_metadata_keeps_exact_subtree_verification():
    base, extensions = chain()
    assert "subtree_closure" not in extensions[3]["authority"]
    seal._verify_chain(base, extensions)
    assert seal.verify()["status"] == "PASS__NATIVE_RUNTIME_SOURCE_SEAL_CHAIN"


@pytest.mark.parametrize("version", [3, 5, 16])
def test_later_closure_claim_cannot_be_omitted(version):
    base, extensions = chain()
    del extensions[version - 1]["authority"]["subtree_closure"]
    with pytest.raises(RuntimeError, match=f"EXT{version}_SUBTREE_CLOSURE_DRIFT"):
        seal._verify_chain(base, extensions)


def test_v4_exception_does_not_accept_an_incorrect_claim_or_skip_an_extension():
    base, extensions = chain()
    wrong = deepcopy(extensions)
    wrong[3]["authority"]["subtree_closure"] = "PARTIAL"
    with pytest.raises(RuntimeError, match="EXT4_SUBTREE_CLOSURE_DRIFT"):
        seal._verify_chain(base, wrong)
    with pytest.raises(RuntimeError, match="CHAIN_LENGTH_DRIFT"):
        seal._verify_chain(base, extensions[:-1])


def test_historical_bytes_and_unsealed_native_files_still_fail(monkeypatch):
    base, extensions = chain()
    wrong = deepcopy(extensions)
    wrong[4]["prior_extension"]["git_blob_sha1"] = "0" * 40
    with pytest.raises(RuntimeError, match="EXT5_PRIOR_BLOB_DRIFT"):
        seal._verify_chain(base, wrong)
    original = seal.subprocess.check_output

    def with_unsealed_file(args, **kwargs):
        if args[:2] == ["git", "ls-files"]:
            return original(args, **kwargs) + "runtime/realsas_cpp/unsealed.cpp\n"
        return original(args, **kwargs)

    monkeypatch.setattr(seal.subprocess, "check_output", with_unsealed_file)
    with pytest.raises(RuntimeError, match="SUBTREE.*DRIFT|UNSEALED"):
        seal.verify()


def test_v22_seals_existing_uv_consumers_without_rewriting_prior_authority():
    base, extensions = chain()
    ext = extensions[21]
    assert ext["schema"] == "realsas.compiler_runtime_source_extension_seal.v22"
    assert ext["replacements"] == []
    assert {row["path"] for row in ext["additions"]} == {
        "runtime/realsas_cpp/src/rss_vnext_uv_presentation_player.cpp",
        "runtime/realsas_cpp/src/rss_vnext_uv_presentation_v1.hpp",
        "runtime/realsas_cpp/tests/rss_vnext_raw_graphics_cas_probe.cpp",
    }
    assert ext["authority"]["product_pass_claimed"] is False
    assert ext["authority"]["scientific_pass_claimed"] is False
    assert ext["closure"]["resulting_sealed_blob_count"] == 34
    seal._verify_chain(base, extensions)


def test_v23_reconciles_existing_main_runtime_without_rewriting_prior_seals():
    base, extensions = chain()
    ext = extensions[22]
    assert ext["schema"] == "realsas.compiler_runtime_source_extension_seal.v23"
    assert {row["path"] for row in ext["replacements"]} == set(["runtime/realsas_cpp/CMakeLists.txt","runtime/realsas_cpp/src/rss_vnext_uv_presentation_player.cpp","runtime/realsas_cpp/src/rss_vnext_uv_presentation_v1.hpp"])
    assert {row["path"] for row in ext["additions"]} == set(["runtime/realsas_cpp/src/rss_vnext_browser_preview_v1.cpp","runtime/realsas_cpp/src/rss_vnext_gpu_exterior_ink_shader_v1.hpp","runtime/realsas_cpp/src/rss_vnext_gpu_presentation_shader_v1.hpp","runtime/realsas_cpp/src/rss_vnext_gpu_presentation_v1.hpp","runtime/realsas_cpp/src/rss_vnext_gpu_texel_storage_v1.hpp","runtime/realsas_cpp/src/rss_vnext_illustration_presentation_v1.hpp","runtime/realsas_cpp/src/rss_vnext_texture_archive_codec_v1.hpp","runtime/realsas_cpp/src/rss_vnext_xpbd_closest_triangle_v1.inc","runtime/realsas_cpp/src/rss_vnext_xpbd_distance_kernel_v1.cpp","runtime/realsas_cpp/src/rss_vnext_xpbd_snapshot_bvh_v1.inc"])
    assert ext["authority"]["source_main_commit_sha1"] == "c0d52dfc4149a3dab97f89c37cd11ba8d805666e"
    assert ext["authority"]["product_pass_claimed"] is False
    assert ext["authority"]["scientific_pass_claimed"] is False
    assert ext["closure"]["resulting_sealed_blob_count"] == 44
    seal._verify_chain(base, extensions)
    assert seal.verify()["status"] == "PASS__NATIVE_RUNTIME_SOURCE_SEAL_CHAIN"


def test_v24_seals_paged_uv_runtime_consumers_without_promoting_product():
    base, extensions = chain()
    ext = extensions[23]
    assert ext["schema"] == "realsas.compiler_runtime_source_extension_seal.v24"
    assert ext["additions"] == []
    assert {row["path"] for row in ext["replacements"]} == {"runtime/realsas_cpp/src/rss_vnext_browser_preview_v1.cpp","runtime/realsas_cpp/src/rss_vnext_gpu_presentation_v1.hpp","runtime/realsas_cpp/src/rss_vnext_uv_presentation_player.cpp","runtime/realsas_cpp/src/rss_vnext_uv_presentation_v1.hpp"}
    assert ext["authority"]["product_pass_claimed"] is False
    assert ext["authority"]["scientific_pass_claimed"] is False
    assert ext["closure"]["resulting_sealed_blob_count"] == 44
    seal._verify_chain(base, extensions)
    assert seal.verify()["extension_v24_change_count"] == 4


def test_v25_seals_depth_only_fragment_consumers_without_promoting_product():
    base, extensions = chain()
    ext = extensions[24]
    assert ext["schema"] == "realsas.compiler_runtime_source_extension_seal.v25"
    assert ext["additions"] == []
    assert {row["path"] for row in ext["replacements"]} == {"runtime/realsas_cpp/src/graphics_v1.hpp","runtime/realsas_cpp/src/rss_vnext_browser_preview_v1.cpp","runtime/realsas_cpp/src/rss_vnext_gpu_presentation_v1.hpp","runtime/realsas_cpp/src/rss_vnext_uv_presentation_player.cpp","runtime/realsas_cpp/tests/graphics_v1_contract_test.cpp"}
    assert ext["authority"]["product_pass_claimed"] is False
    assert ext["authority"]["scientific_pass_claimed"] is False
    seal._verify_chain(base, extensions)
    assert seal.verify()["extension_v25_change_count"] == 5
