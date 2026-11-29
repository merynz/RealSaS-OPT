from __future__ import annotations

from dataclasses import replace
from hashlib import sha256

import pytest
import torch

from models.axis.rig_program_model_v6 import (
    RigTokenKindV6, RigProgramEventV6, AXISSequenceV6,
)
from models.rss_vnext import (
    RSSvNextConfig, RSSvNextPatchEncoderForTests, RSSvNextUnifiedCharacterModel,
)
from models.rss_vnext.realsas_virtual_camera_policy_v1 import (
    target_canonical_and_six_cameras_v1,
)
from models.rss_vnext.skin_surface_mass_v1 import POOLING_ABI
from models.rss_vnext.mira_embedded_codec_source_training_v1 import (
    RSSvNextEmbeddedMIRACodecBatchV1,
    RSSvNextEmbeddedMIRASourceCodecTrainerV1,
)
from models.rss_vnext.training_engine import (
    axis_mesh_teacher_address_digest_v1,
    axis_teacher_sequence_sha256_v6, source_surface_tensor_sha256,
)
from tests.models.test_rss_vnext_structural_trainer import make_sample


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(101)
    torch.set_num_threads(1)


DATASET=sha256(b"source-qualified-synthetic-codec-test").hexdigest()


def two_joints(cfg):
    frame=(1.,0.,0.,0.,1.,0.)
    dof=(0.,0.,0.,1.,1.,1.,0.,0.,0.)
    events=[
        RigProgramEventV6(RigTokenKindV6.BOS),
        RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=(1,2,3)),
        RigProgramEventV6(RigTokenKindV6.JOINT,coord_indices=(4,5,6),pointer_a=0),
        RigProgramEventV6(RigTokenKindV6.FRAMES_START),
        RigProgramEventV6(RigTokenKindV6.FRAME,pointer_a=0,frame_6d=frame,dof_mask=dof),
        RigProgramEventV6(RigTokenKindV6.FRAME,pointer_a=1,frame_6d=frame,dof_mask=dof),
        RigProgramEventV6(RigTokenKindV6.CONTROLS_START),
        RigProgramEventV6(RigTokenKindV6.CHAINS_START),
        RigProgramEventV6(RigTokenKindV6.CONSTRAINTS_START),
        RigProgramEventV6(RigTokenKindV6.ANCHORS_START),
        RigProgramEventV6(RigTokenKindV6.SKIN_START),
    ]
    events.extend(
        RigProgramEventV6(RigTokenKindV6.SKIN_CODE,skin_code_id=i)
        for i in range(cfg.skin_tokens_per_joint*2)
    )
    events.append(RigProgramEventV6(RigTokenKindV6.EOS))
    return AXISSequenceV6.from_events(events,device=torch.device("cpu"))


def _fixture(mode="DOT_PRODUCT_BASELINE",**config):
    cfg=replace(RSSvNextConfig.tiny_for_test(),skin_decoder_mode=mode,**config)
    model=RSSvNextUnifiedCharacterModel(
        cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim),
    )
    # Like a staged VQ/token codec, do not allow the latent feature producer
    # to learn or to change dropout statistics during codec bootstrap.
    model.eval()
    for name, parameter in model.named_parameters():
        if mode == "POINT_QUERY_CROSS_ATTENTION":
            selected=(
                name.startswith(("mira.codec.vertex_encode.",
                                 "mira.codec.joint_encode.",
                                 "mira.codec.latent_head."))
                or name.startswith("mira.spatial_decoder.")
            )
        else:
            selected=name.startswith("mira.codec.")
        parameter.requires_grad_(selected)
    model.mira.codec.train()
    if mode == "POINT_QUERY_CROSS_ATTENTION":
        model.mira.spatial_decoder.train()
    original=torch.rand((1,2,4,16,16))
    generated=torch.rand((1,6,4,16,16))
    normals=torch.rand((1,6,3,16,16))*2.-1.
    _,cams=target_canonical_and_six_cameras_v1(batch_size=1)
    scene_out=model.forward_generated_multiview(
        original,None,generated_rgba=generated,
        generated_cameras=cams,generated_normals=normals,
        generation_checkpoint_sha256="a"*64,
        source_binding_sha256="b"*64,
    )
    topology=make_sample(model).topology_teacher_tokens
    teacher=two_joints(cfg)
    with torch.no_grad():
        mesh=model.build_mesh_candidate(
            scene_out.state,topology[0],
            source_authority="TEACHER_FORCED_TRAINING_ONLY",
        )
    n=mesh.rest_vertices_iris.shape[1]
    weights=torch.zeros((1,n,2))
    for idx in range(n):
        weight=idx/max(1,n-1)
        weights[0,idx]=torch.tensor([1.-weight,weight])
    batch=RSSvNextEmbeddedMIRACodecBatchV1(
        scene=scene_out.state, structural_memory=scene_out.structural_memory,
        topology_teacher_tokens=topology, axis_teacher_sequence=teacher,
        source_dense_weights=weights, source_binding_sha256="b"*64,
        source_qualification_key="SYNTHETIC_UNIT_TEST_SOURCE_NOT_PRODUCT",
        admission_key="qualified-codec",
    )
    registry={"qualified-codec":{
        "admission_status":
            "QUALIFIED_SOURCE_MIRA_DENSE_SKIN_TESSA_AXIS_JOINT_REINDEX",
        "dataset_manifest_sha256":DATASET,
        "source_binding_sha256":batch.source_binding_sha256,
        "source_qualification_key":batch.source_qualification_key,
        "scene_generator_binding_sha256":scene_out.state.generating_checkpoint_sha256,
        "mesh_teacher_tokens_sha256":source_surface_tensor_sha256(topology),
        "mesh_teacher_address_digest":axis_mesh_teacher_address_digest_v1(mesh),
        "axis_teacher_sequence_sha256":axis_teacher_sequence_sha256_v6(teacher),
        "source_dense_weights_sha256":source_surface_tensor_sha256(weights),
        "source_mesh_face_reindex_proven":True,
        "source_rig_joint_reindex_proven":True,
        "full_source_weight_coverage":True,
        "teacher_semantics":"SOURCE_NATIVE_DENSE_SKIN_NOT_INFERRED_WEIGHTS",
        "codec_feature_abi":"IRIS_LOCAL_H_PLUS_REST_XYZ__AXIS_CAUSAL_PRE_JOINT_H",
        "skin_decoder_mode":mode,
        "codec_source_encoder_pooling_abi":POOLING_ABI,
    }}
    return model,batch,registry


def _trainer(model,registry):
    return RSSvNextEmbeddedMIRASourceCodecTrainerV1(
        model,torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad),lr=1.e-3,
        ),
        dataset_manifest_sha256=DATASET,trusted_source_skin_registry=registry,
    )


def test_embedded_product_codec_source_step_and_exact_hard_token_replay():
    model,batch,registry=_fixture()
    trainer=_trainer(model,registry)
    old=model.mira.codec.bias_head.weight.detach().clone()
    outcome=trainer.train_step(batch)
    assert trainer.step==1
    assert outcome.token_ids.shape==(1,2,model.cfg.skin_tokens_per_joint)
    assert outcome.hard_decoder_replay_max_abs_error<=1e-5
    assert not outcome.product_skin_qualified
    assert not outcome.generated_skin_program_qualified
    assert torch.isfinite(outcome.loss)
    assert model.mira.codec.bias_head.weight.grad is not None
    assert model.mira.codec.bias_head.weight.grad.abs().sum()>0
    assert not torch.equal(model.mira.codec.bias_head.weight,old)
    assert model.axis.kind_head.weight.grad is None
    assert model.iris.scene.scene_queries.grad is None


def test_source_weight_provenance_and_topology_reindex_are_not_optional():
    model,batch,registry=_fixture()
    trainer=_trainer(model,registry)
    broken=batch.source_dense_weights.clone()
    broken[0,0]=torch.tensor([.8,.8])
    with pytest.raises(ValueError,match="SOURCE_WEIGHT_SIMPLEX_DOMAIN"):
        trainer.objective(replace(batch,source_dense_weights=broken))
    reordered=batch.topology_teacher_tokens.clone()
    reordered[0,-2]^=1
    with pytest.raises(ValueError,match="SOURCE_ADMISSION_DRIFT"):
        trainer.objective(replace(batch,topology_teacher_tokens=reordered))
    altered={"qualified-codec":{**registry["qualified-codec"],
        "source_rig_joint_reindex_proven":False}}
    with pytest.raises(ValueError,match="SOURCE_ADMISSION_DRIFT"):
        _trainer(model,altered).objective(batch)


def test_codec_checkpoint_pins_source_registry_and_model_feature_architecture(tmp_path):
    model,batch,registry=_fixture()
    trainer=_trainer(model,registry)
    trainer.train_step(batch)
    target=tmp_path/"mira-source-codec.pt"
    trainer.save_checkpoint(target)
    clone=_trainer(model,registry)
    clone.load_checkpoint(target)
    assert clone.step==1
    changed={"qualified-codec":{**registry["qualified-codec"],
        "source_dense_weights_sha256":"c"*64}}
    with pytest.raises(ValueError,match="SOURCE_CODEC_RESUME_DRIFT"):
        _trainer(model,changed).load_checkpoint(target)


def test_point_query_decoder_cannot_claim_dot_product_bootstrap_coverage():
    model,batch,registry=_fixture()
    model.cfg=replace(model.cfg,skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION")
    with pytest.raises(ValueError,match="CODEC_TRAINER_POLICY"):
        _trainer(model,registry)



def test_codec_bootstrap_optimizer_cannot_silently_update_or_skip_other_experts():
    model,batch,registry=_fixture()
    with pytest.raises(ValueError,match="CODEC_OPTIMIZER_SCOPE_DRIFT"):
        RSSvNextEmbeddedMIRASourceCodecTrainerV1(
            model,torch.optim.AdamW(model.parameters(),lr=1e-3),
            dataset_manifest_sha256=DATASET,
            trusted_source_skin_registry=registry,
        )
    only_bias=torch.optim.AdamW(model.mira.codec.bias_head.parameters(),lr=1e-3)
    with pytest.raises(ValueError,match="CODEC_OPTIMIZER_SCOPE_DRIFT"):
        RSSvNextEmbeddedMIRASourceCodecTrainerV1(
            model,only_bias,dataset_manifest_sha256=DATASET,
            trusted_source_skin_registry=registry,
        )


def test_codec_first_rejects_unfrozen_or_stochastic_upstream():
    model,batch,registry=_fixture()
    upstream=model.axis.kind_head.weight
    upstream.requires_grad_(True)
    with pytest.raises(RuntimeError,match="UPSTREAM_FREEZE_DRIFT"):
        _trainer(model,registry)
    upstream.requires_grad_(False)
    model.iris.train()
    with pytest.raises(RuntimeError,match="UPSTREAM_TRAIN_MODE_DRIFT"):
        _trainer(model,registry)
    model.iris.eval()
    engine=_trainer(model,registry)
    model.axis.train()
    with pytest.raises(RuntimeError,match="UPSTREAM_TRAIN_MODE_DRIFT"):
        engine.train_step(batch)


def test_codec_first_catches_upstream_mutation_and_resume_identity(tmp_path):
    model,batch,registry=_fixture()
    engine=_trainer(model,registry)
    engine.train_step(batch)
    checkpoint=tmp_path/"stationary-mira.pt"
    engine.save_checkpoint(checkpoint)
    reference=_trainer(model,registry)
    reference.load_checkpoint(checkpoint)
    with torch.no_grad():
        model.axis.kind_head.weight.add_(0.01)
    with pytest.raises(RuntimeError,match="UPSTREAM_PARAMETER_MUTATED"):
        engine.train_step(batch)
    with pytest.raises(RuntimeError,match="UPSTREAM_PARAMETER_MUTATED"):
        engine.save_checkpoint(checkpoint)
    with pytest.raises(RuntimeError,match="UPSTREAM_PARAMETER_MUTATED"):
        reference.load_checkpoint(checkpoint)


def test_codec_first_rejects_optimizer_membership_drift_and_clears_stale_grad():
    model,batch,registry=_fixture()
    engine=_trainer(model,registry)
    frozen=model.axis.kind_head.weight
    frozen.grad=torch.ones_like(frozen)
    engine.train_step(batch)
    assert frozen.grad is None
    # Parameter group changes after trainer construction must not be accepted.
    engine.optimizer.param_groups[0]["params"].pop()
    with pytest.raises((RuntimeError,ValueError),match="OPTIMIZER"):
        engine.train_step(batch)


def test_spatial_fsq_source_training_updates_actual_point_decoder_and_token_encoder():
    model,batch,registry=_fixture("POINT_QUERY_CROSS_ATTENTION")
    engine=_trainer(model,registry)
    old=model.mira.spatial_decoder.pair_score[-1].weight.detach().clone()
    result=engine.train_step(batch)
    assert engine.step==1
    assert torch.isfinite(result.loss)
    assert result.hard_decoder_replay_max_abs_error<=1.e-5
    assert result.token_ids.shape==(1,2,model.cfg.skin_tokens_per_joint)
    assert result.source_qualified is False
    assert result.product_skin_qualified is False
    assert model.mira.spatial_decoder.pair_score[-1].weight.grad is not None
    assert model.mira.spatial_decoder.pair_score[-1].weight.grad.abs().sum()>0
    assert not torch.equal(model.mira.spatial_decoder.pair_score[-1].weight,old)
    assert model.mira.codec.latent_head.weight.grad is not None
    assert model.mira.codec.latent_head.weight.grad.abs().sum()>0
    assert model.mira.codec.bias_head.weight.grad is None  # unused dot decoder
    assert model.axis.kind_head.weight.grad is None
    assert model.iris.scene.scene_queries.grad is None


def test_spatial_source_checkpoint_replays_exact_decoder_and_cannot_cross_mode(tmp_path):
    model,batch,registry=_fixture("POINT_QUERY_CROSS_ATTENTION")
    trainer=_trainer(model,registry)
    trainer.train_step(batch)
    path=tmp_path/"source-spatial-fsq.pt"
    trainer.save_checkpoint(path)
    expected={
        k:v.detach().clone()
        for k,v in model.mira.spatial_decoder.state_dict().items()
    }
    resumed=_trainer(model,registry)
    resumed.load_checkpoint(path)
    assert resumed.step==1
    assert all(torch.equal(model.mira.spatial_decoder.state_dict()[k],v)
               for k,v in expected.items())
    # The source registry is mode-bound even when every observed weight is
    # the same. Dot-product source-teacher receipts are not interchangeable.
    wrong={"qualified-codec":{
        **registry["qualified-codec"],
        "skin_decoder_mode":"DOT_PRODUCT_BASELINE",
    }}
    with pytest.raises(ValueError,match="SOURCE_ADMISSION_DRIFT"):
        _trainer(model,wrong).objective(batch)
    tampered=replace(batch,source_dense_weights=batch.source_dense_weights.flip(-1))
    with pytest.raises(ValueError,match="SOURCE_ADMISSION_DRIFT"):
        resumed.objective(tampered)
    with torch.no_grad():
        model.mira.codec.bias_head.weight.add_(0.01)
    with pytest.raises(RuntimeError,match="UPSTREAM_PARAMETER_MUTATED"):
        resumed.train_step(batch)


def test_spatial_source_fsq_requires_complete_phase_optimizer_scope():
    model,batch,registry=_fixture("POINT_QUERY_CROSS_ATTENTION")
    only_codec=torch.optim.AdamW(model.mira.codec.parameters(),lr=1.e-3)
    with pytest.raises(ValueError,match="CODEC_OPTIMIZER_SCOPE_DRIFT"):
        RSSvNextEmbeddedMIRASourceCodecTrainerV1(
            model,only_codec,dataset_manifest_sha256=DATASET,
            trusted_source_skin_registry=registry,
        )
    engine=_trainer(model,registry)
    model.mira.spatial_decoder.eval()
    with pytest.raises(RuntimeError,match="UPSTREAM_TRAIN_MODE_DRIFT"):
        engine.train_step(batch)


def test_d_phase_v2_dense_base_replay_does_not_call_final_hierarchy_or_topk(monkeypatch):
    model,batch,registry=_fixture(
        "POINT_QUERY_CROSS_ATTENTION",
        skin_group_mixture_policy="HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1",
        skin_max_influences=1,
    )
    assert model.mira.hierarchical_skin is not None
    def forbidden(*args,**kwargs):
        raise AssertionError("D must not compare dense base fit to E final skin")
    monkeypatch.setattr(model.mira,"decode_discrete_skin_v1",forbidden)
    trainer=_trainer(model,registry)
    result=trainer.train_step(batch)
    assert result.hard_decoder_replay_max_abs_error<=1.e-5
    assert result.hard_replay_scope=="DENSE_FSQ_BASE_DECODER_ONLY_NOT_PRODUCT_HIERARCHICAL_SKIN"
    assert not result.product_skin_qualified
    assert not result.generated_skin_program_qualified
    assert model.mira.spatial_decoder.pair_score[-1].weight.grad.abs().sum()>0
    assert model.mira.codec.latent_head.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.mira.hierarchical_skin.parameters())


def test_stationary_d_export_updates_only_code_labels_and_binds_e_registry():
    from models.rss_vnext.stationary_d_fsq_teacher_export_v1 import (
        derive_stationary_d_fsq_teacher_v1,bind_stationary_d_fsq_registry_v1,
    )
    model,batch,registry=_fixture("POINT_QUERY_CROSS_ATTENTION")
    registry[batch.admission_key]["source_asset_sha256"]="e"*64
    trainer=_trainer(model,registry)
    with pytest.raises(ValueError,match="NOT_COMPLETED"):
        derive_stationary_d_fsq_teacher_v1(
            trainer=trainer,batch=batch,d_handoff_sha256="f"*64,
        )
    trainer.train_step(batch)
    before={k:v.clone() for k,v in model.state_dict().items()}
    seq,row=derive_stationary_d_fsq_teacher_v1(
        trainer=trainer,batch=batch,d_handoff_sha256="f"*64,
    )
    seq2,row2=derive_stationary_d_fsq_teacher_v1(
        trainer=trainer,batch=batch,d_handoff_sha256="f"*64,
    )
    torch.testing.assert_close(seq.skin_code_ids,seq2.skin_code_ids)
    assert row["teacher_sequence_sha256"]==row2["teacher_sequence_sha256"]
    for name in seq.__dataclass_fields__:
        if name!="skin_code_ids":
            torch.testing.assert_close(getattr(seq,name),getattr(batch.axis_teacher_sequence,name))
    for name,value in model.state_dict().items():
        torch.testing.assert_close(value,before[name],atol=0,rtol=0)
    axis={k:row[k] for k in (
        "source_qualification_key","source_asset_sha256","source_binding_sha256",
        "teacher_sequence_sha256","mira_codec_state_sha256",
        "combined_generation_checkpoint_sha256","dataset_manifest_sha256",
    )}
    kwargs=dict(axis_registry={"e-axis":axis},
                stationary_registry={row["source_qualification_key"]:row},
                d_handoff_sha256="f"*64,dataset_manifest_sha256=DATASET,d_step=1)
    bound=bind_stationary_d_fsq_registry_v1(**kwargs)
    assert bound["e-axis"]["stationary_d_fsq_teacher"]==row
    with pytest.raises(ValueError,match="AXIS_BINDING_DRIFT"):
        bind_stationary_d_fsq_registry_v1(**{**kwargs,"d_handoff_sha256":"0"*64})
    with pytest.raises(ValueError,match="AXIS_BINDING_DRIFT"):
        bind_stationary_d_fsq_registry_v1(**{**kwargs,"axis_registry":{
            "e-axis":{**axis,"teacher_sequence_sha256":"0"*64}}})


def test_stationary_d_cohort_coverage_split_and_codec_identity():
    from types import SimpleNamespace
    from models.rss_vnext.stationary_d_fsq_teacher_export_v1 import preflight_stationary_d_cohort_v1
    codec="f"*64
    index={key:SimpleNamespace(source_id=key,source_asset_sha256=key*64,
        split=split,teacher_families=("SOURCE_AXIS_SEQUENCE",))
        for key,split in (("a","TRAIN"),("b","VAL"),("c","UNSEEN_TEST"))}
    index["d"]=SimpleNamespace(source_id="d",source_asset_sha256="d"*64,
        split="TRAIN",teacher_families=("NATIVE_MESH",))
    def row(key,split):
        axis=dict(source_asset_sha256=key*64,source_qualification_key=key,
                  teacher_sequence_sha256="e"*64,mira_codec_state_sha256=codec)
        return dict(axis,stationary_d_fsq_teacher=dict(axis,source_split=split))
    a,b=row("a","TRAIN"),row("b","VAL")
    def run(registry):
        return preflight_stationary_d_cohort_v1(axis_registry=registry,
            source_index=index,codec_state_sha256=codec)
    run({"axis-a":a,"axis-b":b})
    with pytest.raises(ValueError,match="COHORT_COVERAGE:b"):
        run({"axis-a":a})
    with pytest.raises(ValueError,match="COHORT_BINDING_DRIFT:b"):
        run({"axis-a":a,"axis-b":row("b","TRAIN")})
    with pytest.raises(ValueError,match="COHORT_UNDECLARED_SOURCE:axis-c"):
        run({"axis-a":a,"axis-b":b,"axis-c":row("c","UNSEEN_TEST")})
    with pytest.raises(ValueError,match="COHORT_UNDECLARED_SOURCE:axis-d"):
        run({"axis-a":a,"axis-b":b,"axis-d":row("d","TRAIN")})
    with pytest.raises(ValueError,match="COHORT_BINDING_DRIFT:a"):
        run({"axis-a":dict(a,mira_codec_state_sha256="0"*64),"axis-b":b})


def test_hybrid_native_d_uses_same_premesh_memory_without_student_mesh_or_complete_slr(monkeypatch):
    from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
    from models.rss_vnext.mira_embedded_codec_source_training_v1 import NATIVE_DOMAIN,NATIVE_TEACHER
    from models.rss_vnext.stationary_d_fsq_teacher_export_v1 import derive_stationary_d_fsq_teacher_v1
    cfg=replace(RSSvNextConfig.tiny_for_test(),hybrid_scoped_fields_v3=True,
        constructed_total_views=0,component_signed_field_enabled=False,
        skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION")
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim)).eval()
    for name,p in model.named_parameters():
        p.requires_grad_(name.startswith(("mira.codec.vertex_encode.","mira.codec.joint_encode.",
            "mira.codec.latent_head.","mira.spatial_decoder.")))
    model.mira.codec.train();model.mira.spatial_decoder.train()
    _,cam=target_canonical_and_six_cameras_v1(1)
    with torch.no_grad():
        state=model.encode_generated_multiview(torch.rand(1,2,4,16,16),None,
            generated_rgba=torch.rand(1,6,4,16,16),generated_cameras=cam,
            generated_normals=torch.zeros(1,6,3,16,16),
            generation_checkpoint_sha256="a"*64,source_binding_sha256="b"*64)
        structural=model._structural_memory(state,None)
        memory,_=model.premesh_articulation_v1(state)
    witness=NativeFaceLayerSamplesV1(
        vertices=torch.tensor([[0.,0.,0.],[.3,0.,0.],[0.,.3,0.],[.3,.3,0.]]),
        faces=torch.tensor([[0,1,2],[1,3,2]]),
        face_layer_ids=torch.tensor([-1,1]),face_component_ids=torch.zeros(2,dtype=torch.long),
        sample_face_ids=torch.tensor([0,1]),sample_barycentric=torch.tensor([[.2,.3,.5],[.2,.3,.5]]),
        source_asset_sha256="d"*64,layer_namespace_sha256="e"*64)
    seq=two_joints(cfg)
    weights=torch.tensor([[[1.,0.],[.8,.2],[.2,.8],[0.,1.]]])
    batch=RSSvNextEmbeddedMIRACodecBatchV1(
        scene=state,structural_memory=structural,topology_teacher_tokens=None,
        axis_teacher_sequence=seq,source_dense_weights=weights,source_binding_sha256="b"*64,
        source_qualification_key="synthetic-native",admission_key="native",native_face_witness=witness)
    digest=source_surface_tensor_sha256
    row=dict(admission_status=NATIVE_TEACHER,dataset_manifest_sha256=DATASET,
        source_qualification_key=batch.source_qualification_key,source_binding_sha256=batch.source_binding_sha256,
        scene_generator_binding_sha256=state.generating_checkpoint_sha256,
        source_asset_sha256=witness.source_asset_sha256,native_face_witness_sha256=witness.receipt_sha256(),
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
        source_dense_weights_sha256=digest(weights),source_rig_joint_reindex_proven=True,
        full_source_weight_coverage=True,source_rights_independently_verified=True,
        source_codec_domain=NATIVE_DOMAIN,scene_triplanes_sha256=digest(state.scene_triplanes),
        structural_memory_sha256=digest(structural),premesh_axis_memory_sha256=digest(memory),
        codec_source_encoder_pooling_abi=POOLING_ABI)
    def forbidden(*args,**kwargs):raise AssertionError("student topology path used")
    monkeypatch.setattr(model,"build_mesh_candidate",forbidden)
    bad=_trainer(model,{"native":dict(row,premesh_axis_memory_sha256="0"*64)})
    with pytest.raises(ValueError,match="PREMESH_MEMORY_DRIFT"):
        bad.objective(batch)
    trainer=_trainer(model,{"native":row})
    out=trainer.train_step(batch)
    assert trainer.native_indexed_domain and trainer.step==1
    # Native D snapshot exports the existing stationary FSQ labels, not
    # arbitrary zero placeholders or an inferred source skeleton.
    final,receipt=derive_stationary_d_fsq_teacher_v1(trainer=trainer,batch=batch,d_handoff_sha256="f"*64)
    assert receipt["domain"]==NATIVE_DOMAIN
    assert receipt["teacher_sequence_sha256"]==axis_teacher_sequence_sha256_v6(final)
    assert receipt["product_skin_qualified"] is False
