"""Real tiny RSS model regression only; no corpus or GPU claim."""
from dataclasses import replace
import pytest
import torch
from models.rss_vnext import RSSvNextConfig,RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
from models.rss_vnext.hybrid_surface_field_v3 import HybridSurfaceTeacherV3
from models.rss_vnext.hybrid_field_bootstrap_trainer_v3 import HybridFieldBootstrapBatchV3,HybridFieldBootstrapTrainerV3
from models.rss_vnext.training_engine import source_surface_tensor_sha256 as digest
from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
from models.rss_vnext.realsas_two_source_construction_v1 import paired_generation_binding_sha256_v1

def test_actual_hybrid_network_global_only_optimizer_and_receipt_refusal():
    torch.manual_seed(17);torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),hybrid_scoped_fields_v3=True,
                constructed_total_views=0,component_signed_field_enabled=False)
    cfg.validate()
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim)).train()
    rgba=torch.rand(1,2,4,16,16)
    generated=torch.rand(1,6,4,16,16);normals=torch.zeros(1,6,3,16,16)
    _,cam=target_canonical_and_six_cameras_v1(1,device="cpu",dtype=rgba.dtype)
    manifest="a"*64;asset="b"*64;source="c"*64;ca="d"*64;mv="e"*64
    gen=paired_generation_binding_sha256_v1(canonical_checkpoint_sha256=ca,
              multiview_checkpoint_sha256=mv,source_binding_sha256=source)
    q=torch.tensor([[[-.3,0.,0.],[.3,0.,0.],[.4,.1,0.]]])
    teacher=HybridSurfaceTeacherV3.global_only_v4(q,torch.tensor([[.1,.2,.03]]),
             torch.ones(1,3,dtype=torch.bool),admission_key="field")
    batch=HybridFieldBootstrapBatchV3(rgba,generated,normals,cam,asset,"qualified",source,
               ca,mv,gen,"conditioning",teacher,product_generation_abi="V1_LATENT_ROW")
    cond=dict(admission_status="PINNED_GENERATOR_OUTPUT_NOT_SOURCE_TEACHER",
        dataset_manifest_sha256=manifest,source_qualification_key="qualified",
        source_observed_rgba_sha256=digest(rgba),original_camera_is_model_input=False,
        generated_rgba_sha256=digest(generated),generated_normals_sha256=digest(normals),
        generated_cameras_sha256=digest(cam),source_binding_sha256=source,
        canonical_stage_checkpoint_sha256=ca,multiview_stage_checkpoint_sha256=mv,
        combined_generation_checkpoint_sha256=gen,generated_views_are_observed_source=False)
    field=dict(schema="RealSaS.RSSvNext.HybridSurfaceTeacher.v3",
        admission_status="QUALIFIED_HYBRID_SCOPED_NATIVE_FIELDS",
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,source_qualification_key="qualified",
        source_binding_sha256=source,generation_checkpoint_sha256=gen,
        observed_rgba_sha256=digest(rgba),original_camera_sha256=None,
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",partition_complete=False,
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        exact_distance_independently_verified=True,closed_solid_independently_verified=False,
        scope_presence_independently_verified=False,source_geometry_as_encoder_input=False,
        native_component_ids_as_model_inputs=False,generated_views_as_geometry_teacher=False,
        tensor_sha256={k:digest(v) for k,v in teacher.tensor_fields().items()})
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-3)
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},field_registry={"field":field},chunk_size=2)
    previous=model.udf.weight.detach().clone()
    result=tr.step(batch)
    assert result["step"]==1 and set(result["losses"])=={"global_udf","total"}
    assert not torch.equal(previous,model.udf.weight.detach())
    assert model.iris.field.field_head.weight.grad is None
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        tr.step(replace(batch,product_generated_rgba=generated.flip(-1)))
    assert tr.global_step==1
