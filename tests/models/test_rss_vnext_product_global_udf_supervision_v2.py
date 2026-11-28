"""Synthetic independently authored fixture; not corpus admission."""
from dataclasses import replace
import pytest
import torch
from models.rss_vnext.training_engine import RSSvNextStructuralTrainer,source_surface_tensor_sha256
from models.rss_vnext.training_seeded_tessa_v1 import SeededTESSALossWeightsV1
from tests.models.test_rss_vnext_product_seeded_training_route_v1 import _scenario
from tools.truth_foundry.component_distance_measure_v2 import triangle_union_udf

def test_global_udf_reuses_live_seeded_trainer_and_checkpoint(monkeypatch,tmp_path):
    net,batch,make,native,generated=_scenario(monkeypatch)
    baseline=make()
    with torch.no_grad():
        state=net.encode_generated_multiview(
            batch.rgba,None,generated_rgba=batch.product_generated_rgba,
            generated_cameras=batch.product_generated_cameras,
            generated_normals=batch.product_generated_normals,
            generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
            source_binding_sha256=batch.product_source_binding_sha256,
        )
    # Exact triangle union of the independent fixture's tetra, no slot labels.
    xyz=batch.seeded_tessa_source_teacher.source_xyz
    faces=torch.tensor([[0,2,1],[0,3,2],[0,1,3],[1,2,3]])
    target=torch.as_tensor(triangle_union_udf(state.query_xyz[0].cpu().numpy(),xyz[faces].numpy()),dtype=state.query_xyz.dtype)[None]
    mask=torch.ones_like(target,dtype=torch.bool)
    digest=source_surface_tensor_sha256
    key="fixture-global-native-udf"
    row=dict(schema="RealSaS.RSSvNext.GlobalNativeUDF.v2",
        admission_status="QUALIFIED_SOURCE_QUERY_DISTANCE_FIELDS",dataset_manifest_sha256="f"*64,
        source_qualification_key=batch.source_qualification_key,source_asset_sha256=batch.seeded_tessa_source_teacher.source_asset_sha256,
        observed_rgba_sha256=digest(batch.rgba),original_camera_sha256=digest(batch.camera_features),
        source_binding_sha256=batch.product_source_binding_sha256,generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        query_xyz_sha256=digest(state.query_xyz),udf_target_sha256=digest(target),udf_mask_sha256=digest(mask),
        source_coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",teacher_semantics="SOURCE_UDF_AND_OPTIONAL_NEGATIVE_INSIDE_SIGN",
        signed_domain="OPEN_OR_UNKNOWN_UNSIGNED_ONLY",complete_selected_face_inventory=True,
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        exact_triangle_distance_independently_verified=True,generated_views_as_geometry_teacher=False,
        source_component_ids_as_model_inputs=False,inside_target_sha256=None,inside_mask_sha256=None,
        sdf_target_sha256=None,sdf_mask_sha256=None)
    def trainer(weight=.7):
        return RSSvNextStructuralTrainer(net,torch.optim.AdamW(net.parameters(),lr=1e-3),
            dataset_manifest_sha256="f"*64,scene_conditioning_policy="PRODUCT_GENERATED_SIX_VIEW",
            training_profile="PRODUCT_SEEDED_IRIS_TESSA_V1",
            seeded_tessa_weights=replace(SeededTESSALossWeightsV1(),boundary=0.),
            trusted_seeded_tessa_registry=native,trusted_generated_conditioning_registry=generated,
            trusted_signed_source_registry={k:dict(v) for k,v in baseline.trusted_signed_source_registry.items()},
            product_global_udf_weight=weight,trusted_source_field_registry={key:row})
    labelled=replace(batch,source_udf_target=target,source_udf_mask=mask,source_field_admission_key=key)
    active=trainer()
    with pytest.raises(ValueError,match="PRODUCT_GLOBAL_UDF_RECEIPT_DRIFT"):
        active.objective(replace(labelled,source_udf_target=target+.01))
    with pytest.raises(ValueError,match="UNCONSUMED_SOURCE_TEACHER"):
        active.objective(replace(labelled,source_signed_sdf_target=target))
    before=[p.detach().clone() for p in net.udf.parameters()]
    result=active.train_step(labelled)
    assert result.source_udf_loss is not None and result.source_udf_loss.isfinite()
    assert result.eligible_source_udf_queries==target.numel()
    assert any(not torch.equal(a,b) for a,b in zip(before,net.udf.parameters()))
    assert result.component_udf_loss is None and active.global_step==1
    assert "global_native_udf" in active.source_supervision_requirements_v1()["loss_required_source_families"]
    checkpoint=tmp_path/"global.pt"
    active.save_checkpoint(checkpoint,sampler_cursor=1)
    assert active.load_checkpoint(checkpoint)==1
    assert trainer(.8).objective_policy_sha256!=active.objective_policy_sha256
