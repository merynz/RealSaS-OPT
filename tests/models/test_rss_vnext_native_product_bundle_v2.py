from __future__ import annotations

"""CPU contract tests for EXACT native Stage A + Stage B + one H(x) release.

Tiny bytes exercise versioned packaging/ancestry, not task-trained weights.
A passing manifest preflight is NEVER a product success or permission.
"""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from models.rss_vnext.realsas_product_neural_bundle_v2 import (
    SCHEMA, CONSTRUCTION_ABI, AUTHORITY,
    inspect_native_bundle_manifest_v2, _rehydrate_pin,
    load_native_product_bundle_v2,
)
from models.rss_vnext.unified_character_model import (
    RSSvNextUnifiedCharacterModel,
)
from models.rss_vnext.realsas_sdxl_stage_a_sampler_v2 import (
    SDXLCanonicalTaskWeightsV2,
)
from models.rss_vnext.realsas_mvadapter_stage_b_sampler_v2 import (
    MVAdapterPairedTaskCheckpointV2,
)
from models.rss_vnext.realsas_sdxl_mvadapter_pretrain_v1 import (
    StrongSDXLMVAdapterPinV1,
)
from models.rss_vnext.realsas_mvadapter_sdxl_vae_pin_v1 import (
    PinnedMVAdapterSDXLVAEV1,
)


def _manifest():
    blobs={
        "reconstruction":b"STRUCTURE_TEST_NOT_A_TRAINED_CHECKPOINT",
        "stage_a":b"TRAINED_STAGE_A_PLACEHOLDER_NOT_TRAINED",
        "stage_b":b"TRAINED_STAGE_B_PLACEHOLDER_NOT_TRAINED",
    }
    shas={k:sha256(v).hexdigest() for k,v in blobs.items()}
    vae="a"*64
    corpus="c"*64
    unet="d"*64
    adapter="e"*64
    a=SDXLCanonicalTaskWeightsV2(
        checkpoint_path="THIS_IS_NOT_A_CHECKPOINT",
        checkpoint_sha256=shas["stage_a"],
        pretrained_unet_sha256=unet,
        vae_checkpoint_sha256=vae,
        qualified_corpus_sha256=corpus,trained_steps=15,
    )
    b=MVAdapterPairedTaskCheckpointV2(
        checkpoint_file="THIS_IS_NOT_A_CHECKPOINT",
        checkpoint_sha256=shas["stage_b"],
        pretrained_base_unet_sha256=unet,
        pretrained_mv_adapter_sha256=adapter,
        training_noise_schedule_sha256="f"*64,
        guidance_policy_sha256="1"*64,
        vae_checkpoint_sha256=vae,
        qualified_corpus_sha256=corpus,trained_steps=15,
    )
    strong=StrongSDXLMVAdapterPinV1(
        base_snapshot_dir="/nonexistent/base",base_revision="a"*40,
        base_tree_sha256="2"*64,base_unet_sha256=unet,
        adapter_snapshot_dir="/nonexistent/adapter",adapter_revision="b"*40,
        adapter_weight_sha256=adapter,
        upstream_code_dir="/nonexistent/code",
        upstream_code_revision="c"*40,
        upstream_code_tree_sha256="3"*64,
        commercial_review_record_sha256="4"*64,
    )
    v= PinnedMVAdapterSDXLVAEV1(
        snapshot_dir="/nonexistent/vae",
        pinned_revision="d"*40,
        checkpoint_sha256=vae,
        model_config_sha256="5"*64,
        independent_license_review_sha256="6"*64,
    )
    strong=asdict(strong)
    for k in ("base_snapshot_dir","adapter_snapshot_dir","upstream_code_dir"):
        strong.pop(k)
    v=asdict(v)
    v.pop("snapshot_dir")
    ra=asdict(a)
    ra.pop("checkpoint_path")
    rb=asdict(b)
    rb.pop("checkpoint_file")
    return {
        "schema":SCHEMA,
        "authority":AUTHORITY,
        "architecture_id":RSSvNextUnifiedCharacterModel.architecture_id,
        "construction_abi":CONSTRUCTION_ABI,
        "source_observations":2,
        "generated_views":6,
        "generated_normals_are_source_truth":False,
        "image_size":1024,"denoise_steps":30,
        "pose_program_sha256":"7"*64,
        "pose_queries":torch.zeros(1,2,32),
        "stage_a_recipe":{
            "lora_rank":16,"pose_dim":32,"hidden_dim":256,
            "queries":16,"heads":8,
        },
        "stage_a_receipt":ra,
        "stage_b_receipt":rb,
        "strong_pin":strong,
        "vae_pin":v,
        "component_bytes":blobs,
        "component_sha256":shas,
    }


def test_native_release_preflight_is_versioned_exact_and_never_productproof():
    receipt=inspect_native_bundle_manifest_v2(
        _manifest(),outer_digest="8"*64,
    )
    assert receipt["schema"]==SCHEMA
    assert receipt["construction_abi"]==CONSTRUCTION_ABI
    assert receipt["source_3d_training_is_runtime_input"] is False
    assert receipt["trained_checkpoint_metadata_not_automatically_quality_proof"] is True
    assert receipt["product_revision_minted"] is False
    assert receipt["stage_a_sha256"]!=receipt["stage_b_sha256"]


@pytest.mark.parametrize("field,value,reason",[
    ("schema","RealSaS.RSSvNext.UnifiedThreeStageNeuralRelease.v1","RELEASE_ARCHITECTURE_DRIFT"),
    ("construction_abi","RealSaS.RSSvNext.PairedTwoStageConstruction.v1","RELEASE_ARCHITECTURE_DRIFT"),
    ("generated_normals_are_source_truth",True,"RELEASE_ARCHITECTURE_DRIFT"),
    ("source_observations",6,"RELEASE_ARCHITECTURE_DRIFT"),
    ("generated_views",2,"RELEASE_ARCHITECTURE_DRIFT"),
    ("pose_queries",torch.zeros(2,32),"SOURCE_INDEPENDENT_POSE_ABI"),
])
def test_wrong_stage_abi_or_forged_truth_cannot_pass(field,value,reason):
    package=_manifest()
    package[field]=value
    with pytest.raises(RuntimeError,match=reason):
        inspect_native_bundle_manifest_v2(package,outer_digest="8"*64)


def test_native_v2_rejects_mixed_teacher_ancestor_training_or_swapped_component_bytes():
    package=_manifest()
    package["stage_b_receipt"]["qualified_corpus_sha256"]="9"*64
    with pytest.raises(RuntimeError,match="TRAINED_ANCESTRY_OR_TEACHER_DRIFT"):
        inspect_native_bundle_manifest_v2(package,outer_digest="8"*64)
    package=_manifest()
    package["component_bytes"]["stage_a"]=package["component_bytes"]["stage_b"]
    with pytest.raises(RuntimeError,match="RELEASE_COMPONENT_CAS_DRIFT"):
        inspect_native_bundle_manifest_v2(package,outer_digest="8"*64)
    package=_manifest()
    package["stage_b_receipt"]["rgb_normal_pair_trained"]=False
    with pytest.raises(RuntimeError,match="TRAINED_ANCESTRY_OR_TEACHER_DRIFT"):
        inspect_native_bundle_manifest_v2(package,outer_digest="8"*64)
    package=_manifest()
    package["stage_a_receipt"]["trained_steps"]=0
    with pytest.raises(RuntimeError,match="TRAINED_ANCESTRY_OR_TEACHER_DRIFT"):
        inspect_native_bundle_manifest_v2(package,outer_digest="8"*64)


def test_native_v2_never_invents_local_pretrained_snapshots_or_untrusted_paths():
    package=_manifest()
    with pytest.raises(RuntimeError,match="DEPLOY_SNAPSHOT_MISSING"):
        _rehydrate_pin(package["strong_pin"],kind="strong",paths={})
    package["strong_pin"]["base_snapshot_dir"]="/tmp/user-submitted-unsafe-path"
    with pytest.raises(RuntimeError,match="PIN_METADATA_INVALID"):
        _rehydrate_pin(package["strong_pin"],kind="strong",paths={})


def test_native_v2_model_release_requires_exact_file_sha_before_any_gpu(monkeypatch,tmp_path):
    path=tmp_path/"not-a-release.pt"
    torch.save(_manifest(),path)
    with pytest.raises(RuntimeError,match="RELEASE_BYTES_DRIFT"):
        load_native_product_bundle_v2(
            path,expected_sha256="f"*64,vision_encoder=None,
            snapshot_directories={},
        )
    digest=sha256(path.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError,match="PRODUCTION_VISION_REQUIRED"):
        load_native_product_bundle_v2(
            path,expected_sha256=digest,vision_encoder=None,
            snapshot_directories={},
        )


def test_checkpoint_loader_dispatches_native_v2_instead_of_legacy_latent_row(
    monkeypatch,tmp_path,
):
    from types import SimpleNamespace
    import models.rss_vnext.realsas_product_neural_bundle_v2 as native
    from models.rss_vnext.inference_checkpoint_v1 import (
        load_inference_checkpoint_v1,
    )
    from tests.models.test_rss_vnext_uncalibrated_neural_scene_v1 import _bundle
    model=_bundle(tmp_path).model
    assert not model.training
    called=[]
    def exact_native_loader(path,**kwargs):
        called.append((str(path),kwargs["expected_sha256"]))
        return SimpleNamespace(model=model,checkpoint_sha256=kwargs["expected_sha256"])
    monkeypatch.setattr(native,"load_native_product_bundle_v2",exact_native_loader)
    path=tmp_path/"native-release.pt"
    torch.save({"schema":SCHEMA},path)
    digest=sha256(path.read_bytes()).hexdigest()
    got=load_inference_checkpoint_v1(
        path,expected_sha256=digest,vision_encoder=None,product_mode=True,
    )
    assert got is model
    assert called==[(str(path),digest)]
    assert got._pinned_neural_bundle.checkpoint_sha256==digest


def test_product_shape_required_native_abi_cannot_run_legacy_v1_release(
    monkeypatch,tmp_path,
):
    from tests.compiler.test_rss_vnext_raw_product_input_shape_v4 import (
        MemoryCAS,_source,_shape_req,
    )
    from tests.models.test_rss_vnext_uncalibrated_neural_scene_v1 import _bundle
    from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import (
        execute_rss_vnext_shape_capability_v4,
    )
    import compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 as executor
    import models.rss_vnext.inference_checkpoint_v1 as loader
    cas=MemoryCAS()
    src,_=_source(cas)
    bundle=_bundle(tmp_path)
    bundle.model._pinned_neural_bundle=bundle
    checkpoint=tmp_path/"legacy-bundle.pt"
    checkpoint.write_bytes(b"test-injected-legacy")
    release=[{
        "family":"RSSVNEXT",
        "architecture_id":"RSS.vNext.UnifiedCharacterCompiler.v1",
        "behavior_identity_sha256":"c"*64,
        "checkpoint":{
            "artifact_type":"RealSaS.RSSvNextUnifiedInferenceCheckpoint",
            "schema_version":"v2",
            "path":str(checkpoint),"content_sha256":"b"*64,
        },
    }]
    monkeypatch.setattr(executor,"materialize_model_releases",lambda **kw:release)
    monkeypatch.setattr(loader,"load_inference_checkpoint_v1",lambda *a,**k:bundle.model)
    request=_shape_req(src)
    request["goal_parameters"]["required_generation_backend"]=CONSTRUCTION_ABI
    with pytest.raises(RuntimeError,match="GENERATION_BACKEND_RELEASE_MISMATCH"):
        execute_rss_vnext_shape_capability_v4(
            request,read_object=cas.read_object,
            put_bytes=cas.put_bytes,test_vision_encoder_factory=lambda:object(),
        )


def test_native_single_release_atomically_populates_exact_immutable_task_cache(tmp_path):
    from models.rss_vnext.realsas_product_neural_bundle_v2 import (
        materialize_native_task_cache_v2,
    )
    package=_manifest()
    inspect_native_bundle_manifest_v2(package,outer_digest="8"*64)
    paths=materialize_native_task_cache_v2(package,cache_directory=tmp_path)
    assert set(paths)=={"stage_a","stage_b"}
    for stage,filename in paths.items():
        assert filename.name==package["component_sha256"][stage]+".pt"
        assert filename.read_bytes()==package["component_bytes"][stage]
    assert paths==materialize_native_task_cache_v2(
        package,cache_directory=tmp_path,
    )
    paths["stage_a"].write_bytes(b"CORRUPTED_CACHE_SHOULD_NEVER_BE_OVERWRITTEN")
    with pytest.raises(RuntimeError,match="TASK_CACHE_SHA_DRIFT"):
        materialize_native_task_cache_v2(package,cache_directory=tmp_path)


def test_native_task_cache_rejects_untrusted_symlink_paths(tmp_path):
    from models.rss_vnext.realsas_product_neural_bundle_v2 import (
        materialize_native_task_cache_v2,
    )
    package=_manifest()
    other=tmp_path/"bad_target"
    other.write_bytes(b"wrong")
    entry=tmp_path/(package["component_sha256"]["stage_a"]+".pt")
    entry.symlink_to(other)
    with pytest.raises(RuntimeError,match="TASK_CACHE_SYMLINK"):
        materialize_native_task_cache_v2(package,cache_directory=tmp_path)
