from __future__ import annotations

"""Product six-view training with independently qualified source-native open UDF.

Synthetic native teacher + tiny H is a correctness regression ONLY. It is
not evidence of qualified real corpus, production CUDA UDF extraction or
an animation-ready open garment.
"""

from dataclasses import replace

import pytest
import torch

from models.rss_vnext.component_conditioned_udf_v1 import (
    SourceNativeComponentUDFFitV1,KIND_OPEN,KIND_CLOSED,TRAIN_SCHEMA,
)
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.training_engine import (
    RSSvNextStructuralTrainer,RSSvNextTrainingWeights,
    source_surface_tensor_sha256,
)
from models.rss_vnext.training_seeded_tessa_v1 import SeededTESSALossWeightsV1
from tests.models.test_rss_vnext_product_seeded_training_route_v1 import (
    _scenario,
)


def _scenario_udf(monkeypatch, **config_overrides):
    net,batch,make_seeded,native,generated=_scenario(monkeypatch, **config_overrides)
    x=torch.tensor([
        [0.,0.,0.],[0.,.4,.3],[.3,-.2,0.],[.2,.2,.4],
    ],dtype=batch.rgba.dtype)
    udf=torch.tensor([
        [.0,.3,.45,.2],
        [.5,.2,.1,.4],
    ],dtype=batch.rgba.dtype)
    valid=torch.ones_like(udf,dtype=torch.bool)
    kind=torch.tensor([KIND_OPEN,KIND_CLOSED],dtype=torch.long)
    teacher=SourceNativeComponentUDFFitV1(
        source_asset_sha256=batch.seeded_tessa_source_teacher.source_asset_sha256,
        source_qualification_key="independent-open-component-teacher",
        original_query_xyz=x,
        source_component_udf=udf,
        source_component_mask=valid,
        source_component_open_kind=kind,
        native_component_inventory_sha256="5"*64,
        independently_complete_inventory=True,
    )
    manifest="f"*64
    receipt={
        "schema":TRAIN_SCHEMA,
        "admission_status":"QUALIFIED_NATIVE_COMPONENT_UDF_AND_OPENNESS",
        "source_asset_sha256":teacher.source_asset_sha256,
        "native_component_inventory_sha256":teacher.native_component_inventory_sha256,
        "original_query_xyz_sha256":tensor_sha256_v1(x),
        "source_component_udf_sha256":tensor_sha256_v1(udf),
        "source_component_mask_sha256":tensor_sha256_v1(valid),
        "source_component_open_kind_sha256":tensor_sha256_v1(kind),
        "independently_complete_inventory":True,
        "source_rights_independently_verified":True,
        "generated_views_as_geometry_teacher":False,
        "student_slot_ids_as_source_truth":False,
        "dataset_manifest_sha256":manifest,
        "source_qualification_key":batch.source_qualification_key,
        "observed_rgba_sha256":source_surface_tensor_sha256(batch.rgba),
        "observed_camera_sha256":source_surface_tensor_sha256(batch.camera_features),
        "source_binding_sha256":batch.product_source_binding_sha256,
        "combined_generation_checkpoint_sha256":
            batch.product_generation_checkpoint_sha256,
        "source_model_observation_count":2,
        "source_native_component_asset_sha256":teacher.source_asset_sha256,
    }
    component_registry={teacher.source_qualification_key:receipt}
    component_only=replace(
        batch,component_udf_source_teacher=teacher,
        seeded_tessa_source_teacher=None,
        seeded_tessa_source_face_budget=0,
        flexicubes_extractor=None,
        flexicubes_layer=None,
        flexicubes_reference_surface_xyz=None,
        flexicubes_signed_source_admission_key="",
    )
    optimizer=torch.optim.AdamW(net.parameters(),lr=1.e-3)
    def make(*,profile="PRODUCT_COMPONENT_UDF_V1",reg=component_registry,
             weight=.8,extra={}):
        args={
            "dataset_manifest_sha256":manifest,
            "scene_conditioning_policy":"PRODUCT_GENERATED_SIX_VIEW",
            "training_profile":profile,
            "trusted_generated_conditioning_registry":generated,
            "component_udf_weight":weight,
            "trusted_component_udf_registry":reg,
        }
        args.update(extra)
        return RSSvNextStructuralTrainer(net,optimizer,**args)
    return net,component_only,make,component_registry,batch,make_seeded,native,generated


def test_real_product_sixview_component_udf_phase_backprops_same_H(monkeypatch,tmp_path):
    net,batch,make,*_=_scenario_udf(monkeypatch)
    trainer=make()
    before=net.component_udf.distance[0].weight.detach().clone()
    output=trainer.train_step(batch)
    assert output.component_udf_loss is not None
    assert output.component_udf_loss.isfinite()
    assert output.eligible_component_udf_source_components==2
    assert output.seeded_tessa_loss is None
    assert output.gradient_norm.isfinite()
    assert not torch.equal(
        before,net.component_udf.distance[0].weight.detach(),
    )
    assert trainer.global_step==1
    where=tmp_path/"component.pt"
    trainer.save_checkpoint(where,sampler_cursor=9)
    assert trainer.load_checkpoint(where)==9
    assert trainer.global_step==1


def test_component_stage_rejects_student_truth_and_irrelevant_source(monkeypatch):
    _,batch,make,*_=_scenario_udf(monkeypatch)
    trainer=make()
    with pytest.raises(ValueError,match="UNCONSUMED_TEACHER"):
        trainer.objective(replace(
            batch,topology_teacher_tokens=torch.ones(1,3,dtype=torch.long),
        ))
    with pytest.raises(ValueError,match="UNCONSUMED_TEACHER"):
        trainer.objective(replace(
            batch,source_udf_target=torch.zeros((1,4)),
        ))
    with pytest.raises(ValueError,match="TRUSTED_SOURCE_RECEIPT_REQUIRED"):
        broken=replace(
            batch.component_udf_source_teacher,
            source_component_udf=torch.zeros_like(
                batch.component_udf_source_teacher.source_component_udf,
            ),
        )
        trainer.objective(replace(batch,component_udf_source_teacher=broken))


def test_component_product_checkpoint_pins_registry_source_and_weight(monkeypatch,tmp_path):
    _,batch,make,registry,*_=_scenario_udf(monkeypatch)
    trainer=make()
    checkpoint=tmp_path/"component.pt"
    trainer.save_checkpoint(checkpoint,sampler_cursor=0)
    changed={k:dict(v) for k,v in registry.items()}
    row=next(iter(changed.values()))
    row["source_rights_independently_verified"]=False
    other=make(reg=changed)
    with pytest.raises(ValueError,match="OBJECTIVE_POLICY_DRIFT"):
        other.load_checkpoint(checkpoint)
    weight_changed=make(weight=.2)
    with pytest.raises(ValueError,match="OBJECTIVE_POLICY_DRIFT"):
        weight_changed.load_checkpoint(checkpoint)
    with pytest.raises(ValueError,match="PRODUCT_COMPONENT_UDF_PHASE_POLICY"):
        make(weight=0.)
    with pytest.raises(ValueError,match="PRODUCT_COMPONENT_UDF_PHASE_POLICY"):
        make(weight=float("nan"))


def test_joint_seeded_tessa_and_component_udf_both_get_gradient(monkeypatch):
    net,component,make,reg,signed,make_seeded,native,generated=(
        _scenario_udf(monkeypatch)
    )
    seeded_ref=make_seeded()
    optimizer=torch.optim.AdamW(net.parameters(),lr=1.e-3)
    trainer=RSSvNextStructuralTrainer(
        net,optimizer,dataset_manifest_sha256="f"*64,
        scene_conditioning_policy="PRODUCT_GENERATED_SIX_VIEW",
        training_profile="PRODUCT_SEEDED_IRIS_TESSA_V1",
        seeded_tessa_weights=SeededTESSALossWeightsV1(),
        trusted_seeded_tessa_registry=native,
        trusted_signed_source_registry={
            k:dict(v) for k,v in
            seeded_ref.trusted_signed_source_registry.items()
        },
        trusted_generated_conditioning_registry=generated,
        component_udf_weight=.8,
        trusted_component_udf_registry=reg,
    )
    batch=replace(signed,component_udf_source_teacher=
                  component.component_udf_source_teacher)
    before_t=net.tessa_seeded_head[-1].weight.detach().clone()
    before_c=net.component_udf.distance[0].weight.detach().clone()
    result=trainer.train_step(batch)
    assert result.seeded_tessa_loss is not None
    assert result.component_udf_loss is not None
    assert torch.isfinite(result.total_loss)
    assert result.eligible_component_udf_source_components==2
    assert not torch.equal(before_t,net.tessa_seeded_head[-1].weight.detach())
    assert not torch.equal(before_c,net.component_udf.distance[0].weight.detach())


def test_sparse_context_uses_real_structural_optimizer_and_checkpoint(monkeypatch,tmp_path):
    from models.rss_vnext.sparse_scope_field_training_v1 import SparseScopeFieldTeacherV1,SCHEMA
    from models.rss_vnext.training_engine import architecture_digest
    net,batch,make,*_=_scenario_udf(monkeypatch,
        component_signed_field_enabled=True,component_context_sequence_enabled=True)
    dense=batch.component_udf_source_teacher
    n=65
    sr=torch.arange(n).repeat_interleave(2)
    qr=torch.tensor([0,1]).repeat(n)
    u=torch.linspace(.01,.9,len(sr))
    k=torch.full((n,),-1,dtype=torch.long);k[0]=KIND_CLOSED;k[1]=KIND_OPEN
    sm=sr==0
    s=torch.zeros_like(u);s[0]=-u[0];s[1]=u[1]
    teacher=SparseScopeFieldTeacherV1(dense.original_query_xyz,torch.arange(n),k,qr,sr,u,s,sm,True,"sparse")
    row=dict(schema=SCHEMA,admission_status="QUALIFIED_SPARSE_GEOMETRIC_SCOPE_FIELDS",
        dataset_manifest_sha256="f"*64,source_asset_sha256=dense.source_asset_sha256,
        source_qualification_key=batch.source_qualification_key,
        source_binding_sha256=batch.product_source_binding_sha256,
        generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        observed_rgba_sha256=source_surface_tensor_sha256(batch.rgba),
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",independently_complete_inventory=True,
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        geometric_scope_addresses_independently_verified=True,exact_udf_independently_verified=True,
        known_domain_labels_independently_verified=True,signed_distance_independently_verified=True,
        native_shell_bijection_required=False,source_geometry_as_encoder_input=False,
        tensor_sha256={k:source_surface_tensor_sha256(v) for k,v in teacher.tensor_fields().items()})
    sparse=replace(batch,component_udf_source_teacher=None,sparse_scope_source_teacher=teacher)
    policy=dict(component_context_step_budget=80,component_context_match_pair_budget=100000)
    trainer=make(reg={"sparse":row},extra=policy)
    before=net.component_udf.context_sequence.recurrent.weight_hh.detach().clone()
    semantic=net.semantic_structure.learned_region_queries.detach().clone()
    with pytest.raises(ValueError,match="CONTEXT_BATCH_POLICY"):
        trainer.objective(batch)
    result=trainer.train_step(sparse)
    assert trainer.global_step==1 and result.eligible_component_udf_source_components==n
    assert "existence" in result.component_udf_loss_parts
    assert "COMPONENT_CONTEXT_SEQUENCE" in result.measured_gradient_owners
    assert "REGION_STRUCTURE" not in result.measured_gradient_owners
    assert not torch.equal(before,net.component_udf.context_sequence.recurrent.weight_hh)
    assert torch.equal(semantic,net.semantic_structure.learned_region_queries)
    where=tmp_path/"sparse.pt"
    trainer.save_checkpoint(where,sampler_cursor=9)
    assert trainer.load_checkpoint(where)==9
    assert architecture_digest(net.cfg)!=architecture_digest(replace(net.cfg,component_context_sequence_enabled=False))


def test_sparse_context_e1_partial_inventory_updates_without_mstar(monkeypatch):
    from models.rss_vnext.sparse_scope_field_training_v1 import SparseScopeFieldTeacherV1,SCHEMA
    from models.rss_vnext.product_multitask_curriculum_v1 import ProductSeededCurriculumV1
    from models.rss_vnext.product_seeded_phase_ownership_v1 import ProductSeededPhaseOwnerPolicyV1
    net,batch,_,native,generated=_scenario(monkeypatch,component_signed_field_enabled=True,
                                          component_context_sequence_enabled=True)
    q=batch.seeded_tessa_source_teacher.source_xyz
    n=65
    sr=torch.arange(n)
    qr=torch.arange(n)%len(q)
    u=torch.linspace(.01,.3,n)
    teacher=SparseScopeFieldTeacherV1(q,torch.arange(n),torch.full((n,),-1,dtype=torch.long),
        qr,sr,u,torch.zeros_like(u),torch.zeros(n,dtype=torch.bool),False,"sparse")
    digest=source_surface_tensor_sha256
    row=dict(schema=SCHEMA,admission_status="QUALIFIED_SPARSE_GEOMETRIC_SCOPE_FIELDS",
        dataset_manifest_sha256="f"*64,source_asset_sha256=batch.seeded_tessa_source_teacher.source_asset_sha256,
        source_qualification_key=batch.source_qualification_key,
        source_binding_sha256=batch.product_source_binding_sha256,
        generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        observed_rgba_sha256=digest(batch.rgba),coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        independently_complete_inventory=False,source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,geometric_scope_addresses_independently_verified=True,
        exact_udf_independently_verified=True,known_domain_labels_independently_verified=False,
        signed_distance_independently_verified=False,native_shell_bijection_required=False,
        source_geometry_as_encoder_input=False,native_component_inventory_sha256="5"*64,
        tensor_sha256={k:digest(v) for k,v in teacher.tensor_fields().items()})
    key=batch.seeded_tessa_source_teacher.source_qualification_key
    native[key].update(source_geometry_contract="INDEPENDENT_INDEXED_COMPONENT_FIELDS_V1",
        source_native_component_inventory_sha256="5"*64,
        source_native_scope_ids_sha256=digest(teacher.scope_ids))
    batch=replace(batch,flexicubes_layer=None,flexicubes_signed_source_admission_key="",
                  sparse_scope_source_teacher=teacher)
    owner=ProductSeededPhaseOwnerPolicyV1.standard("MSTAR_GEOMETRY_BOOTSTRAP")
    owner.activate_before_optimizer_v1(net)
    trainer=RSSvNextStructuralTrainer(net,torch.optim.AdamW(
        (p for p in net.parameters() if p.requires_grad),lr=1.e-3),
        dataset_manifest_sha256="f"*64,training_profile="PRODUCT_SEEDED_IRIS_TESSA_V1",
        scene_conditioning_policy="PRODUCT_GENERATED_SIX_VIEW",
        seeded_tessa_weights=replace(SeededTESSALossWeightsV1(),boundary=0.),
        trusted_seeded_tessa_registry=native,trusted_generated_conditioning_registry=generated,
        product_curriculum=ProductSeededCurriculumV1(owner.stage),product_seeded_owner_policy=owner,
        component_udf_weight=.8,trusted_component_udf_registry={"sparse":row},
        component_context_step_budget=80,component_context_match_pair_budget=100000)
    before=net.component_udf.context_sequence.recurrent.weight_hh.detach().clone()
    def forbidden(*args,**kwargs):
        raise AssertionError("incomplete scope inventory cannot enter Mstar")
    monkeypatch.setattr(net,"build_seeded_mechanics_candidate_v1",forbidden)
    result=trainer.train_step(batch)
    assert trainer.global_step==1 and result.seeded_tessa_loss is None
    assert result.component_recovery_reason=="RSS_VNEXT_SPARSE_SCOPE_INCOMPLETE_MSTAR_HOLD"
    assert result.eligible_component_udf_source_components==65
    assert "existence" in result.component_udf_loss_parts
    assert not torch.equal(before,net.component_udf.context_sequence.recurrent.weight_hh)
