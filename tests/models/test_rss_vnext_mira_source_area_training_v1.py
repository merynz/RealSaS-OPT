from __future__ import annotations

from dataclasses import replace
import copy

import pytest
import torch

from models.rss_vnext.mira_embedded_codec_source_training_v1 import (
    RSSvNextEmbeddedMIRASourceCodecTrainerV1,
)
from models.rss_vnext.training_engine import (
    axis_mesh_teacher_address_digest_v1,
    source_surface_tensor_sha256,
)
from models.rss_vnext.training_gradient_interference_v1 import (
    RSSvNextGradientCourtPolicyV1,
)
from tests.models.test_rss_vnext_mira_embedded_codec_source_training_v1 import (
    DATASET,_fixture,
)


@pytest.fixture(autouse=True)
def deterministic():
    torch.manual_seed(283)
    torch.set_num_threads(1)


def source_case(mode="DOT_PRODUCT_BASELINE"):
    model,batch,skin_registry=_fixture(mode)
    with torch.no_grad():
        mesh=model.build_mesh_candidate(
            batch.scene,batch.topology_teacher_tokens[0],
            source_authority="TEACHER_FORCED_TRAINING_ONLY",
        )
    rest=mesh.rest_vertices_iris.detach().clone()
    faces=mesh.faces.detach().clone()
    mask=torch.ones((faces.shape[0],),dtype=torch.bool)
    if faces.shape[0]>1:
        mask[0]=False
    batch=replace(
        batch,source_area_rest_vertices=rest,
        source_area_faces=faces,
        source_area_face_mask=mask,
        source_area_admission_key="qualified-source-surface",
    )
    receipt={"qualified-source-surface":{
        "admission_status":"QUALIFIED_SOURCE_TESSA_REINDEXED_SKIN_AREA",
        "dataset_manifest_sha256":DATASET,
        "source_qualification_key":batch.source_qualification_key,
        "source_binding_sha256":batch.source_binding_sha256,
        "scene_generator_binding_sha256":batch.scene.generating_checkpoint_sha256,
        "mesh_teacher_address_digest":axis_mesh_teacher_address_digest_v1(mesh),
        "source_dense_weights_sha256":source_surface_tensor_sha256(batch.source_dense_weights),
        "source_rest_vertices_sha256":source_surface_tensor_sha256(rest),
        "source_faces_sha256":source_surface_tensor_sha256(faces),
        "source_face_mask_sha256":source_surface_tensor_sha256(mask),
        "reindexed_tessa_vertices_and_faces_proven":True,
        "source_area_authority":"INDEPENDENT_SOURCE_NATIVE_REST_MESH",
        "generated_view_is_source_area_teacher":False,
    }}
    return model,batch,skin_registry,receipt


def trainer(model,skin_registry,area_registry,area_weight=1.,court=None,kl_weight=0.):
    return RSSvNextEmbeddedMIRASourceCodecTrainerV1(
        model,torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),lr=1e-3,
        ),
        dataset_manifest_sha256=DATASET,
        trusted_source_skin_registry=skin_registry,
        trusted_source_area_registry=area_registry,
        source_area_skin_weight=area_weight,
        source_area_skin_simplex_kl_weight=kl_weight,
        gradient_court_policy=court or RSSvNextGradientCourtPolicyV1(),
    )


def test_source_native_faces_contribute_gradients_to_exact_embedded_codec():
    model,batch,skin,area=source_case()
    engine=trainer(model,skin,area)
    result=engine.train_step(batch)
    assert result.source_area_skin_loss is not None
    assert torch.isfinite(result.source_area_skin_loss)
    assert float(result.source_area_skin_loss)>0
    assert result.qualified_source_area_faces==int(batch.source_area_face_mask.sum())
    assert result.qualified_source_surface_area>0
    assert result.hard_decoder_replay_max_abs_error<=1e-5
    assert model.mira.codec.bias_head.weight.grad is not None
    assert model.mira.codec.bias_head.weight.grad.abs().sum()>0.
    assert model.axis.kind_head.weight.grad is None
    assert not result.product_skin_qualified


def test_area_quadrature_is_a_real_separate_loss_not_a_report_only():
    model,batch,skin,area=source_case()
    ignored=replace(
        batch,source_area_rest_vertices=None,source_area_faces=None,
        source_area_face_mask=None,source_area_admission_key="",
    )
    without=trainer(model,skin,{},area_weight=0.)
    model.mira.codec.zero_grad(set_to_none=True)
    base=without.objective(ignored)
    base.loss.backward()
    g0=model.mira.codec.bias_head.weight.grad.detach().clone()
    model.mira.codec.zero_grad(set_to_none=True)
    with_area=trainer(model,skin,area,area_weight=3.).objective(batch)
    with_area.loss.backward()
    g1=model.mira.codec.bias_head.weight.grad.detach().clone()
    assert not torch.allclose(g0,g1,atol=1e-8)
    assert float(with_area.loss)>float(base.loss)


def test_predicted_tessa_mesh_cannot_replace_independent_source_face_teacher():
    model,batch,skin,area=source_case()
    altered=batch.source_area_faces.clone()
    altered[0]=altered[0].roll(1)
    signed={"qualified-source-surface":{
        **area["qualified-source-surface"],
        "source_faces_sha256":source_surface_tensor_sha256(altered),
    }}
    with pytest.raises(ValueError,match="SOURCE_AREA_FACE_REINDEX_DRIFT"):
        trainer(model,skin,signed).objective(
            replace(batch,source_area_faces=altered),
        )
    missing=replace(batch,source_area_rest_vertices=None)
    with pytest.raises(ValueError,match="SOURCE_AREA_INCOMPLETE"):
        trainer(model,skin,area).objective(missing)


def test_unqualified_source_area_and_missing_coverage_fail_closed():
    model,batch,skin,area=source_case()
    forged={"qualified-source-surface":{
        **area["qualified-source-surface"],
        "generated_view_is_source_area_teacher":True,
    }}
    with pytest.raises(ValueError,match="SOURCE_AREA_RECEIPT_DRIFT"):
        trainer(model,skin,forged).objective(batch)
    missing_mask=batch.source_area_face_mask.clone()
    missing_mask[:]=False
    signed={"qualified-source-surface":{
        **area["qualified-source-surface"],
        "source_face_mask_sha256":source_surface_tensor_sha256(missing_mask),
    }}
    with pytest.raises(ValueError,match="NO_ELIGIBLE_FACES"):
        trainer(model,skin,signed).objective(
            replace(batch,source_area_face_mask=missing_mask),
        )
    with pytest.raises(ValueError,match="SOURCE_AREA_POLICY"):
        trainer(model,skin,area,area_weight=-1.)


def test_source_area_teacher_does_not_receive_gradient_and_is_checkpoint_bound(tmp_path):
    model,batch,skin,area=source_case()
    rest=batch.source_area_rest_vertices.detach().clone().requires_grad_(True)
    weights=batch.source_dense_weights.detach().clone().requires_grad_(True)
    changed=replace(
        batch,source_area_rest_vertices=rest,
        source_dense_weights=weights,
    )
    # Same bytes, differing autograd metadata: valid receipt with no gradient
    # authority over source tensors.
    engine=trainer(model,skin,area)
    result=engine.train_step(changed)
    assert result.source_area_skin_loss is not None
    assert rest.grad is None
    assert weights.grad is None
    path=tmp_path/"mira-area-stage.pt"
    engine.save_checkpoint(path)
    clone=trainer(model,skin,area)
    clone.load_checkpoint(path)
    assert clone.step==1
    no_area=trainer(model,skin,{},area_weight=0.)
    with pytest.raises(ValueError,match="SOURCE_CODEC_RESUME_DRIFT"):
        no_area.load_checkpoint(path)



def test_codec_gradient_court_qualifies_loss_interference_without_altering_optimizer_step(tmp_path):
    base,batch,skin,area=source_case()
    observed=copy.deepcopy(base)
    control=copy.deepcopy(base)
    policy=RSSvNextGradientCourtPolicyV1(
        every_n_steps=1,max_parameters_per_owner=24,
        max_elements_per_owner=65536,
    )
    audited=trainer(observed,skin,area,court=policy)
    plain=trainer(control,skin,area)
    torch.manual_seed(919)
    audit_result=audited.train_step(batch)
    torch.manual_seed(919)
    baseline=plain.train_step(batch)
    report=audit_result.gradient_interference_report
    assert report is not None
    assert report["authority"]=="OBSERVED_SAMPLED_GRADIENTS_NOT_FULL_MODEL_OR_QUALITY"
    assert "MIRA_FSQ_CODEC" in report["owners"]
    assert set(report["loss_families"])=={
        "source_dense_weights","source_area_skin","fsq_quantization",
    }
    assert report["owners"]["MIRA_FSQ_CODEC"]["sampled_scalar_elements"]>0
    assert report["owners"]["MIRA_FSQ_CODEC"]["eligible_parameter_count"]>0
    assert report["modifies_gradient"] is False
    assert float(audit_result.loss)==pytest.approx(float(baseline.loss),abs=1e-7)
    for a,b in zip(observed.mira.codec.parameters(),control.mira.codec.parameters()):
        assert torch.equal(a,b)
    ckpt=tmp_path/"mira-audit.pt"
    audited.save_checkpoint(ckpt)
    with pytest.raises(ValueError,match="SOURCE_CODEC_RESUME_DRIFT"):
        plain.load_checkpoint(ckpt)



def test_pose_and_area_source_rest_teachers_cannot_disagree_on_same_asset():
    model,batch,skin,area=source_case()
    # The same source binding / TESSA face index does not suffice if two
    # teachers bring different continuous canonical rest positions.
    unrelated_rest=batch.source_area_rest_vertices.clone()
    unrelated_rest[0,0,0]+=.1
    with pytest.raises(ValueError,match="SOURCE_REST_FAMILY_CONFLICT"):
        trainer(model,skin,area).objective(
            replace(
                batch,source_rest_vertices=unrelated_rest,
                source_pose_admission_key="pose-source-receipt",
            ),
        )

def test_native_source_area_kl_is_real_codec_objective_and_checkpoint_pinned(tmp_path):
    model,batch,skin,area=source_case()
    without=trainer(model,skin,area,area_weight=1.)
    before=without.objective(batch)
    model.mira.codec.zero_grad(set_to_none=True)
    before.loss.backward()
    g0=model.mira.codec.bias_head.weight.grad.detach().clone()
    model.mira.codec.zero_grad(set_to_none=True)

    engine=trainer(
        model,skin,area,area_weight=1.,kl_weight=2.,
        court=RSSvNextGradientCourtPolicyV1(
            every_n_steps=1,max_parameters_per_owner=24,
            max_elements_per_owner=65536,
        ),
    )
    with_kl=engine.objective(batch)
    assert with_kl.source_area_skin_simplex_kl_loss is not None
    assert float(with_kl.source_area_skin_simplex_kl_loss)>0
    with_kl.loss.backward()
    g1=model.mira.codec.bias_head.weight.grad.detach().clone()
    assert not torch.allclose(g0,g1,atol=1e-8)
    model.mira.codec.zero_grad(set_to_none=True)
    outcome=engine.train_step(batch)
    report=outcome.gradient_interference_report
    assert "source_area_skin_simplex_kl" in report["loss_families"]
    assert outcome.hard_decoder_replay_max_abs_error<=1.e-5
    target=tmp_path/"area-simplex-kl.pt"
    engine.save_checkpoint(target)
    clone=trainer(model,skin,area,area_weight=1.,kl_weight=2.)
    # The gradient court policy is also part of resume identity.
    with pytest.raises(ValueError,match="SOURCE_CODEC_RESUME_DRIFT"):
        clone.load_checkpoint(target)
    clone=trainer(
        model,skin,area,area_weight=1.,kl_weight=2.,
        court=engine.gradient_court_policy,
    )
    clone.load_checkpoint(target)
    changed=trainer(
        model,skin,area,area_weight=1.,kl_weight=1.,
        court=engine.gradient_court_policy,
    )
    with pytest.raises(ValueError,match="SOURCE_CODEC_RESUME_DRIFT"):
        changed.load_checkpoint(target)


def test_area_kl_cannot_run_without_independent_source_area_receipt():
    model,batch,skin,area=source_case()
    missing=replace(
        batch,source_area_rest_vertices=None,source_area_faces=None,
        source_area_face_mask=None,source_area_admission_key="",
    )
    engine=trainer(model,skin,area,area_weight=0.,kl_weight=1.)
    with pytest.raises(ValueError,match="SOURCE_AREA_INCOMPLETE"):
        engine.objective(missing)
    with pytest.raises(ValueError,match="SOURCE_AREA_KL_POLICY"):
        trainer(model,skin,area,area_weight=0.,kl_weight=-1.)


def test_spatial_fsq_source_area_and_simplex_kl_train_actual_point_decoder():
    model,batch,skin,area=source_case("POINT_QUERY_CROSS_ATTENTION")
    engine=trainer(
        model,skin,area,area_weight=1.0,kl_weight=1.0,
    )
    result=engine.train_step(batch)
    assert result.source_area_skin_loss is not None
    assert result.source_area_skin_simplex_kl_loss is not None
    assert torch.isfinite(result.source_area_skin_loss)
    assert torch.isfinite(result.source_area_skin_simplex_kl_loss)
    assert result.qualified_source_area_faces==int(batch.source_area_face_mask.sum())
    assert result.qualified_source_surface_area>0.
    assert result.hard_decoder_replay_max_abs_error<=1e-5
    assert model.mira.spatial_decoder.pair_score[-1].weight.grad is not None
    assert model.mira.spatial_decoder.pair_score[-1].weight.grad.abs().sum()>0
    assert model.mira.codec.bias_head.weight.grad is None
    assert model.axis.kind_head.weight.grad is None
    assert not result.product_skin_qualified
