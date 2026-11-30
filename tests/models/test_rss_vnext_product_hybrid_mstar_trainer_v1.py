from __future__ import annotations

"""Source-native open-hem + signed SDF on the ONE seeded production H/M*.

Synthetic independently constructed source face/hem receipts are regression
fixtures, NOT real corpus truth, a trained OPEN slot or GPU quality proof.
"""
from dataclasses import replace

import pytest
import torch

from models.rss_vnext.component_conditioned_udf_v1 import KIND_OPEN
from models.rss_vnext.product_hybrid_open_seed_v1 import ProductHybridOpenM0PolicyV1
from models.rss_vnext.training_engine import (
    RSSvNextStructuralTrainer,source_surface_tensor_sha256,
)
from models.rss_vnext.training_seeded_tessa_v1 import (
    SeededTESSALossWeightsV1,_digest,
)
from models.rss_vnext.semantic_geometry_prior import RSSvNextSemanticLayerSpec
from models.rss_vnext.layered_iris_seed_v1 import layer_namespace_digest_v1
from models.rss_vnext.seeded_layer_source_court_v1 import (
    SOURCE_LAYER_AUTHORITY,SOURCE_LAYER_DERIVATION,
)
from models.rss_vnext.native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1,SCHEMA as FACE_SCHEMA,
)
from models.rss_vnext.native_layer_open_boundary_v1 import (
    NativeLayerOpenBoundaryV1,SCHEMA as HEM_SCHEMA,
    DERIVATION as HEM_DERIVATION,exact_open_boundary_edges_v1,
)
from models.rss_vnext.open_udf_surface_v1 import extract_open_udf_surface_v1
from tests.models.test_rss_vnext_product_component_udf_training_v1 import (
    _scenario_udf,
)


def _case(monkeypatch, **config_overrides):
    net,component,_,component_registry,signed,make_base,native,generated=(
        _scenario_udf(monkeypatch, **config_overrides)
    )
    torch.set_num_threads(1)
    first=make_base()
    source=signed.seeded_tessa_source_teacher
    assert source is not None
    open_native=extract_open_udf_surface_v1(
        scene_triplanes=torch.ones((1,3,4,4,4)),
        query_unsigned_distance=lambda xyz:xyz[:,2].abs(),
        resolution=(12,12,12),query_chunk=256,
    )
    body=RSSvNextSemanticLayerSpec("body",("primary_form",))
    cape=RSSvNextSemanticLayerSpec("cape",("outer_covering",))
    namespace=layer_namespace_digest_v1(
        (body.name,cape.name),
        (body.keep_roles,cape.keep_roles),
    )
    nv=len(source.source_xyz)
    xyz=torch.cat((source.source_xyz,open_native.xyz[0]),dim=0)
    faces=torch.cat((
        torch.tensor([[0,2,1],[0,3,2],[0,1,3],[1,2,3]],
                     dtype=torch.long),
        open_native.faces+nv,
    ),dim=0)
    vertex_components=torch.cat((
        torch.zeros(nv,dtype=torch.long),
        open_native.component_ids+1,
    ))
    face_components=vertex_components[faces[:,0]]
    layers=torch.cat((
        torch.zeros(nv,dtype=torch.long),
        torch.ones(len(open_native.xyz[0]),dtype=torch.long),
    ))
    normal=torch.cat((
        source.source_normals,
        torch.tensor([0.,0.,1.]).expand(len(open_native.xyz[0]),-1),
    ))
    sample_faces=[];sample_bary=[]
    for vertex in range(len(xyz)):
        hit=(faces==vertex).nonzero(as_tuple=False)
        assert len(hit)
        fi,corner=map(int,hit[0])
        sample_faces.append(fi)
        row=[0.,0.,0.]
        row[corner]=1.
        sample_bary.append(row)
    face_native=NativeFaceLayerSamplesV1(
        vertices=xyz.clone(),
        faces=faces,
        face_layer_ids=layers[faces[:,0]],
        face_component_ids=face_components,
        sample_face_ids=torch.tensor(sample_faces,dtype=torch.long),
        sample_barycentric=torch.tensor(sample_bary,dtype=xyz.dtype),
        source_asset_sha256=source.source_asset_sha256,
        layer_namespace_sha256=namespace,
    )
    border=exact_open_boundary_edges_v1(faces)
    border_ids=torch.unique(border.reshape(-1),sorted=True)
    boundary=NativeLayerOpenBoundaryV1(
        boundary_edges=border,boundary_vertex_ids=border_ids,
        open_layer_ids=torch.tensor([1],dtype=torch.long),
        source_asset_sha256=source.source_asset_sha256,
        layer_namespace_sha256=namespace,
    )
    teacher=replace(
        source,source_xyz=xyz,source_normals=normal,
        source_point_mask=torch.ones(len(xyz),dtype=torch.bool),
        source_importance=torch.full((len(xyz),),.5),
        source_importance_mask=torch.ones(len(xyz),dtype=torch.bool),
        source_component_ids=vertex_components,
        source_layer_ids=layers,
        native_face_layer_samples=face_native,
        native_open_boundary=boundary,
        source_boundary_xyz=xyz[border_ids],
        source_boundary_mask=torch.ones(len(border_ids),dtype=torch.bool),
    )
    source_key=signed.flexicubes_signed_source_admission_key
    open_key="source-native-open-cape"
    base_registry=native[source.source_qualification_key]
    receipt={
        **base_registry,
        "semantic_layer_name":body.name,
        "signed_layer_admission_keys":[source_key],
        "native_open_layer_admission_key":open_key,
        "source_layer_namespace_sha256":namespace,
        "source_layer_partition_authority":SOURCE_LAYER_AUTHORITY,
        "source_layer_partition_derivation":SOURCE_LAYER_DERIVATION,
        "source_layer_native_asset_sha256":source.source_asset_sha256,
        "native_source_layer_partition_sha256":
            source_surface_tensor_sha256(layers),
        "source_layer_independently_audited":True,
        "source_label_student_checkpoint_dependency":False,
        "source_native_face_witness_schema":FACE_SCHEMA,
        "source_native_face_witness_sha256":face_native.receipt_sha256(),
        "source_native_face_witness_derivation":
            "SOURCE_NATIVE_INDEXED_TRIANGLE_BARYCENTRIC_NOT_STUDENT",
        "source_native_open_boundary_schema":HEM_SCHEMA,
        "source_native_open_boundary_sha256":boundary.receipt_sha256(),
        "source_native_open_boundary_derivation":HEM_DERIVATION,
        **{k+"_sha256":_digest(v) for k,v in teacher.tensor_fields().items()},
    }
    signed_row={
        **dict(first.trusted_signed_source_registry[source_key]),
        "layer_name":body.name,
        "surface_target_sha256":
            source_surface_tensor_sha256(xyz[:nv][None]),
        "source_layer_partition_authority":SOURCE_LAYER_AUTHORITY,
        "source_layer_partition_derivation":SOURCE_LAYER_DERIVATION,
        "native_source_layer_partition_sha256":
            source_surface_tensor_sha256(layers),
        "source_layer_namespace_sha256":namespace,
        "source_layer_native_asset_sha256":source.source_asset_sha256,
        "native_source_layer_index":0,
        "source_layer_independently_audited":True,
        "source_label_student_checkpoint_dependency":False,
    }
    open_row={
        "admission_status":"QUALIFIED_SOURCE_NATIVE_OPEN_INDEXED_SHEET",
        "source_component_domain":"QUALIFIED_OPEN_MANIFOLD_SHEET",
        "source_rights_independently_verified":True,
        "generated_views_as_source_truth":False,
        "student_slot_ids_as_source_truth":False,
        "dataset_manifest_sha256":"f"*64,
        "source_qualification_key":signed.source_qualification_key,
        "source_asset_sha256":teacher.source_asset_sha256,
        "role_schema_id":net.cfg.semantic_role_schema_id,
        "layer_name":cape.name,
        "surface_target_sha256":
            source_surface_tensor_sha256(xyz[nv:][None]),
        "source_native_open_boundary_sha256":boundary.receipt_sha256(),
        "native_face_layer_samples_sha256":face_native.receipt_sha256(),
        "source_layer_partition_authority":SOURCE_LAYER_AUTHORITY,
        "source_layer_partition_derivation":SOURCE_LAYER_DERIVATION,
        "native_source_layer_partition_sha256":
            source_surface_tensor_sha256(layers),
        "source_layer_namespace_sha256":namespace,
        "source_layer_native_asset_sha256":source.source_asset_sha256,
        "native_source_layer_index":1,
        "source_layer_independently_audited":True,
        "source_label_student_checkpoint_dependency":False,
    }
    batch=replace(
        signed,flexicubes_layer=body,flexicubes_layers=(body,cape),
        flexicubes_signed_layer_admission_keys=(source_key,),
        product_hybrid_open_source_admission_key=open_key,
        flexicubes_reference_surface_xyz=xyz[None],
        seeded_tessa_source_teacher=teacher,
        seeded_tessa_source_face_budget=len(faces),
        component_udf_source_teacher=component.component_udf_source_teacher,
    )
    def kind(_):
        return torch.tensor([[[-9.,12.,-9.],[12.,-9.,-9.]]])
    def udf(_,points,*,slot_index):
        assert slot_index==0
        return points[...,2].abs()
    monkeypatch.setattr(net,"query_component_topology_kind_logits",kind)
    monkeypatch.setattr(net,"query_component_unsigned_distance",udf)
    policy=ProductHybridOpenM0PolicyV1(
        open_layer_name=cape.name,
        open_presentation_roles=cape.keep_roles,
        resolution=(12,12,12),query_chunk=256,
    )
    def make(*,open_registry=None,policy_override=None,weights=None,bootstrap=False,
             prefix_registry=None,native_skin_registry=None):
        extra={}
        if bootstrap:
            from models.rss_vnext.product_multitask_curriculum_v1 import ProductSeededCurriculumV1
            from models.rss_vnext.product_seeded_phase_ownership_v1 import ProductSeededPhaseOwnerPolicyV1
            owner=ProductSeededPhaseOwnerPolicyV1.standard("MSTAR_GEOMETRY_BOOTSTRAP",
                native_axis_prefix=prefix_registry is not None,
                native_mira=native_skin_registry is not None)
            owner.activate_before_optimizer_v1(net)
            extra=dict(product_curriculum=ProductSeededCurriculumV1(owner.stage),
                       product_seeded_owner_policy=owner)
            if prefix_registry is not None:
                extra.update(native_axis_prefix_weight=.5,
                             trusted_axis_teacher_registry=prefix_registry)
            if native_skin_registry is not None:
                extra.update(native_mira_independent_weight=.5,
                             trusted_native_skin_registry=native_skin_registry)
        return RSSvNextStructuralTrainer(
            net,torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=1e-3),
            **extra,
            dataset_manifest_sha256="f"*64,
            training_profile="PRODUCT_SEEDED_IRIS_TESSA_V1",
            scene_conditioning_policy="PRODUCT_GENERATED_SIX_VIEW",
            seeded_tessa_weights=weights or replace(
                SeededTESSALossWeightsV1(),boundary=.5,
            ),
            trusted_seeded_tessa_registry={
                teacher.source_qualification_key:receipt,
            },
            trusted_generated_conditioning_registry=generated,
            trusted_signed_source_registry={source_key:signed_row},
            trusted_hybrid_open_source_registry=(
                {open_key:open_row} if open_registry is None else open_registry
            ),
            product_hybrid_open_policy=(
                policy if policy_override is None else policy_override
            ),
            component_udf_weight=.8,
            trusted_component_udf_registry=component_registry,
        )
    return net,batch,make,open_row,open_key


def test_source_qualified_hybrid_mstar_trains_same_H_and_component_udf(monkeypatch):
    net,batch,make,_,_=_case(monkeypatch)
    trainer=make()
    before=net.tessa_seeded_head[-1].weight.detach().clone()
    component_before=net.component_udf.distance[0].weight.detach().clone()
    out=trainer.train_step(batch)
    assert out.hybrid_open_model_slot_index==0
    assert not out.hybrid_open_candidate_product_qualified
    assert out.seeded_tessa_loss is not None
    assert out.component_udf_loss is not None
    assert out.seeded_tessa_qualified_layer_count==2
    assert out.seeded_tessa_loss_parts["boundary"] is not None
    assert torch.isfinite(out.total_loss)
    assert not torch.equal(before,net.tessa_seeded_head[-1].weight)
    assert not torch.equal(component_before,net.component_udf.distance[0].weight)


def test_hybrid_native_boundary_missing_or_forged_abstains(monkeypatch):
    _,batch,make,row,key=_case(monkeypatch)
    trainer=make()
    missing=replace(
        batch,seeded_tessa_source_teacher=replace(
            batch.seeded_tessa_source_teacher,native_open_boundary=None,
        ),
    )
    with pytest.raises(ValueError,match="HYBRID_OPEN_NATIVE_TEACHER_REQUIRED"):
        trainer.objective(missing)
    closed_inventory=replace(
        batch.component_udf_source_teacher,
        source_component_open_kind=torch.zeros_like(
            batch.component_udf_source_teacher.source_component_open_kind,
        ),
    )
    with pytest.raises(ValueError,match="HYBRID_OPEN_NATIVE_TEACHER_REQUIRED"):
        trainer.objective(replace(
            batch,component_udf_source_teacher=closed_inventory,
        ))
    bad={**row,"surface_target_sha256":"0"*64}
    with pytest.raises(ValueError,match="HYBRID_OPEN_SOURCE_NOT_ADMITTED"):
        make(open_registry={key:bad}).objective(batch)
    with pytest.raises(ValueError,match="HYBRID_OPEN_PHASE_POLICY"):
        make(weights=replace(SeededTESSALossWeightsV1(),boundary=0.))


def test_hybrid_open_receipt_changes_checkpoint_policy(monkeypatch,tmp_path):
    _,batch,make,row,key=_case(monkeypatch)
    first=make()
    path=tmp_path/"hybrid.pt"
    first.save_checkpoint(path,sampler_cursor=2)
    assert make().load_checkpoint(path)==2
    forged={**row,"student_slot_ids_as_source_truth":True}
    with pytest.raises(ValueError,match="OBJECTIVE_POLICY_DRIFT"):
        make(open_registry={key:forged}).load_checkpoint(path)



def test_missing_open_component_e1_still_trains_field_not_fake_mstar(monkeypatch):
    net,batch,make,_,_=_case(monkeypatch)
    monkeypatch.setattr(net,"query_component_topology_kind_logits",
        lambda state:torch.tensor([[[12.,-9.,-9.],[12.,-9.,-9.]]]))
    trainer=make(bootstrap=True)
    before=net.component_udf.distance[0].weight.detach().clone()
    tessa=net.tessa_seeded_head[-1].weight.detach().clone()
    result=trainer.train_step(batch)
    assert result.component_recovery_reason=="RSS_VNEXT_HYBRID_OPEN_SLOT_ABSTAIN_UNCERTAIN"
    assert result.component_udf_loss is not None
    assert result.seeded_tessa_loss is None
    assert result.seeded_tessa_qualified_layer_count==0
    assert not result.hybrid_open_candidate_product_qualified
    assert trainer.global_step==1
    assert not torch.equal(before,net.component_udf.distance[0].weight)
    assert torch.equal(tessa,net.tessa_seeded_head[-1].weight)
    assert net.semantic_structure.learned_region_queries.requires_grad
    assert net.semantic_structure.learned_region_queries.grad is not None
    with pytest.raises(ValueError,match="HYBRID_OPEN_SLOT_ABSTAIN_UNCERTAIN"):
        make().objective(batch)


def test_hybrid_enabled_trainer_accepts_independently_closed_inventory(monkeypatch):
    from models.rss_vnext.component_conditioned_udf_v1 import KIND_CLOSED
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    net,component,_,reg,signed,make_base,native,generated=_scenario_udf(monkeypatch)
    old=component.component_udf_source_teacher
    inventory=replace(old,
        source_component_udf=old.source_component_udf[1:],
        source_component_mask=old.source_component_mask[1:],
        source_component_open_kind=torch.tensor([KIND_CLOSED],dtype=torch.long),
    )
    row={**reg[old.source_qualification_key],
        "source_component_udf_sha256":tensor_sha256_v1(inventory.source_component_udf),
        "source_component_mask_sha256":tensor_sha256_v1(inventory.source_component_mask),
        "source_component_open_kind_sha256":tensor_sha256_v1(inventory.source_component_open_kind),
    }
    batch=replace(signed,component_udf_source_teacher=inventory)
    first=make_base()
    trainer=RSSvNextStructuralTrainer(
        net,torch.optim.AdamW(net.parameters(),lr=1.e-3),
        dataset_manifest_sha256="f"*64,
        training_profile="PRODUCT_SEEDED_IRIS_TESSA_V1",
        scene_conditioning_policy="PRODUCT_GENERATED_SIX_VIEW",
        seeded_tessa_weights=replace(SeededTESSALossWeightsV1(),boundary=.5),
        trusted_seeded_tessa_registry=native,
        trusted_generated_conditioning_registry=generated,
        trusted_signed_source_registry=first.trusted_signed_source_registry,
        # The global mixed cohort has an OPEN registry. It is not used to
        # grant this CLOSED asset any additional authority.
        trusted_hybrid_open_source_registry={"other-open-asset":{"fixture":True}},
        product_hybrid_open_policy=ProductHybridOpenM0PolicyV1(),
        component_udf_weight=.8,
        trusted_component_udf_registry={old.source_qualification_key:row},
    )
    result=trainer.train_step(batch)
    assert trainer.global_step==1
    assert result.seeded_tessa_loss.isfinite()
    assert result.seeded_tessa_loss_parts["boundary"].item()==0.
    assert result.component_udf_loss.isfinite()
    assert result.hybrid_open_model_slot_index is None
    with pytest.raises(ValueError,match="HYBRID_OPEN_NATIVE_TEACHER_REQUIRED"):
        trainer.objective(replace(batch,component_udf_source_teacher=old))
    with pytest.raises(ValueError,match="HYBRID_OPEN_NATIVE_TEACHER_REQUIRED"):
        trainer.objective(replace(batch,component_udf_source_teacher=replace(
            inventory,independently_complete_inventory=False,
        )))
    with pytest.raises(ValueError,match="HYBRID_OPEN_NATIVE_TEACHER_REQUIRED"):
        trainer.objective(replace(batch,component_udf_source_teacher=None))
    tampered=replace(inventory,source_component_udf=inventory.source_component_udf+.01)
    with pytest.raises(ValueError,match="TRUSTED_SOURCE_RECEIPT_REQUIRED"):
        trainer.objective(replace(batch,component_udf_source_teacher=tampered))

@pytest.mark.parametrize('with_mira',[False,True,'partial'])
def test_native_prefix_real_trainer_update_during_admitted_extraction_recovery(monkeypatch,with_mira):
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        RigProgramEventV6 as E,RigTokenKindV6 as K,
    )
    from models.rss_vnext.native_axis_prefix_objective_v1 import SCHEMA,ADMISSION,MEMORY_ABI
    from models.rss_vnext.training_engine import (
        architecture_digest,axis_teacher_sequence_sha256_v6,
        source_surface_tensor_sha256 as digest,
    )
    from models.rss_vnext.product_multitask_gradient_control_v1 import admitted_product_task_losses_v1
    from models.rss_vnext.product_e_execution_evidence_v1 import measured_e_objectives_v1
    config=dict(skin_group_mixture_policy="HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1",
                skin_max_influences=2) if with_mira else {}
    net,batch,make,_,_=_case(monkeypatch,**config)
    monkeypatch.setattr(net,"query_component_topology_kind_logits",
        lambda state:torch.tensor([[[12.,-9.,-9.],[12.,-9.,-9.]]]))
    seq=AXISSequenceV6.from_events([
        E(K.BOS),E(K.JOINT,pointer_a=-1,coord_indices=(1,2,3)),
        E(K.JOINT,pointer_a=0,coord_indices=(4,5,6)),E(K.FRAMES_START),
        E(K.FRAME,pointer_a=0,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.FRAME,pointer_a=1,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.CONTROLS_START),E(K.CHAINS_START),E(K.CONSTRAINTS_START),
        E(K.ANCHORS_START),E(K.SKIN_START),
        *[E(K.SKIN_CODE,skin_code_id=0) for _ in range(2*net.cfg.skin_tokens_per_joint)],
        E(K.EOS)],device=batch.rgba.device)
    row=dict(schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256="f"*64,
        source_asset_sha256=batch.seeded_tessa_source_teacher.source_asset_sha256,
        source_qualification_key=batch.source_qualification_key,
        source_binding_sha256=batch.product_source_binding_sha256,
        combined_generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
        observed_rgba_sha256=digest(batch.rgba),
        architecture_id=AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        architecture_sha256=architecture_digest(net.cfg),
        teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
        memory_abi=MEMORY_ABI,coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
        source_rights_independently_verified=True,canonical_frame_independently_verified=True,
        source_joint_frame_prefix_independently_verified=True,source_teacher_is_loss_only=True,
        skin_codes_are_unqualified_placeholders=True,student_mesh_required=False)
    batch=replace(batch,native_axis_prefix_sequence=seq,native_axis_prefix_admission_key="prefix")
    native_registry=None
    if with_mira:
        from tests.models.test_rss_vnext_native_r3_skin_field_v1 import _source
        from models.rss_vnext.training_engine import frozen_mira_codec_state_sha256_v6
        from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
        from models.rss_vnext.stationary_d_fsq_teacher_export_v1 import SCHEMA as D_SCHEMA
        from models.rss_vnext.mira_embedded_codec_source_training_v1 import NATIVE_DOMAIN
        # Synthetic independently issued fixtures only; no real source claim.
        field,reg=_source()
        w=replace(field.source_face_witness,source_asset_sha256=row["source_asset_sha256"])
        codes=seq.skin_code_ids.clone()
        codes[seq.kind_ids==int(K.SKIN_CODE)]=1
        final=replace(seq,skin_code_ids=codes)
        final_hash=axis_teacher_sequence_sha256_v6(final)
        key=batch.source_qualification_key
        field=replace(field,source_face_witness=w,source_qualification_key=key,
                      axis_teacher_sequence_sha256=final_hash)
        r3=dict(reg["qualified"],dataset_manifest_sha256="f"*64,
            source_asset_sha256=w.source_asset_sha256,source_face_witness_sha256=w.receipt_sha256(),
            teacher_receipt_sha256=field.receipt_sha256(),axis_teacher_sequence_sha256=final_hash,
            native_skin_sha256=tensor_sha256_v1(field.native_skin))
        fixed=dict(schema=D_SCHEMA,domain=NATIVE_DOMAIN,dataset_manifest_sha256="f"*64,
            source_asset_sha256=w.source_asset_sha256,source_qualification_key=key,
            source_binding_sha256=batch.product_source_binding_sha256,
            combined_generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
            input_rig_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
            teacher_sequence_sha256=final_hash,mira_codec_state_sha256=frozen_mira_codec_state_sha256_v6(net),
            d_mesh_address_sha256=w.receipt_sha256(),source_dense_weights_sha256=digest(field.native_skin[None]),
            d_step=1,d_handoff_sha256="1"*64,d_frozen_upstream_state_sha256="2"*64,
            product_skin_qualified=False)
        if with_mira=="partial":
            from models.rss_vnext.native_mira_independent_objective_v1 import PARTIAL_SCHEMA,PARTIAL_CODE_POLICY
            weights=field.native_skin.clone()
            weights[4]=0.
            support=torch.tensor([True,True,True,True,False,True])
            prefix_hash=axis_teacher_sequence_sha256_v6(seq)
            field=replace(field,native_skin=weights,native_vertex_skin_mask=support,
                sample_mask=torch.tensor([True,False]),axis_teacher_sequence_sha256=prefix_hash)
            r3.update(teacher_receipt_sha256=field.receipt_sha256(),
                native_skin_sha256=tensor_sha256_v1(weights),
                axis_teacher_sequence_sha256=prefix_hash,
                native_vertex_skin_mask_sha256=tensor_sha256_v1(support),
                native_skin_coverage_policy="QUALIFIED_VERTEX_AND_TRIANGLE_MASK_V1")
            policy=dict(schema=PARTIAL_SCHEMA,code_policy=PARTIAL_CODE_POLICY,
                dataset_manifest_sha256="f"*64,source_asset_sha256=w.source_asset_sha256,
                source_qualification_key=key,source_binding_sha256=batch.product_source_binding_sha256,
                combined_generation_checkpoint_sha256=batch.product_generation_checkpoint_sha256,
                input_rig_sequence_sha256=prefix_hash,
                mira_codec_state_sha256=frozen_mira_codec_state_sha256_v6(net),
                native_r3_teacher_receipt_sha256=field.receipt_sha256(),
                d_handoff_sha256="1"*64,d_step=1,stationary_source_codes_qualified=False,
                product_skin_qualified=False)
            native_registry={key+":native_r3":r3,key+":native_independent_partial":policy}
            final=None
        else:
            native_registry={key+":native_r3":r3,key+":native_independent_d":fixed}
        batch=replace(batch,native_mira_final_sequence=final,native_mira_field_teacher=field)
        def forbidden(*args,**kwargs):
            raise AssertionError("M* construction must not run in admitted recovery")
        monkeypatch.setattr(net,"build_seeded_mechanics_candidate_v1",forbidden)
    trainer=make(bootstrap=True,prefix_registry={"prefix":row},native_skin_registry=native_registry)
    mira_before=(net.mira.hierarchical_skin.bone_scorer.weight.detach().clone() if with_mira else None)
    before={n:p.detach().clone() for n,p in net.axis.named_parameters()}
    codec={n:p.detach().clone() for n,p in net.mira.codec.named_parameters()}
    with pytest.raises(ValueError,match="NATIVE_PREFIX_BATCH_POLICY"):
        trainer.train_step(replace(batch,native_axis_prefix_sequence=None,native_axis_prefix_admission_key=""))
    with pytest.raises(ValueError,match="NATIVE_AXIS_PREFIX_RECEIPT_DRIFT"):
        trainer.train_step(replace(batch,native_axis_prefix_admission_key="absent"))
    assert trainer.global_step==0
    result=trainer.train_step(batch)
    assert result.component_recovery_reason and result.seeded_tessa_loss is None
    assert result.native_axis_prefix_loss is not None
    assert result.axis_training_conditioning=="NATIVE_PREFIX_EXISTING_MESH_OPTIONAL_MEMORY"
    assert "skin_code_logits" not in result.native_axis_prefix_parts
    assert trainer.global_step==1
    assert any(not torch.equal(before[n],p) for n,p in net.axis.named_parameters())
    assert all(torch.equal(codec[n],p) for n,p in net.mira.codec.named_parameters())
    assert "AXIS_NATIVE_PREFIX" in result.measured_gradient_owners
    tasks=admitted_product_task_losses_v1(result,component_udf_weight=.8,
        graphics_rgb_weight=0.,graphics_joint_ray_weight=0.,anchor_face_weight=0.,
        native_axis_prefix_weight=.5,native_mira_independent_weight=.5 if with_mira else 0.)
    assert set(tasks)=={"GEOMETRY","MECHANICS"}
    torch.testing.assert_close(sum(tasks.values()),result.total_loss)
    measured=measured_e_objectives_v1(result)
    assert "native_axis_prefix_loss" in measured and "seeded_tessa_loss" not in measured
    if with_mira:
        assert result.native_mira_independent_loss is not None
        assert result.native_mira_independent_parts["qualified_point_count"]==(1 if with_mira=="partial" else 2)
        assert "native_mira_independent_loss" in measured
        assert ("native_mira_partial_loss" if with_mira=="partial" else "native_mira_stationary_loss") in measured
        assert "NATIVE_MIRA_HIERARCHY" in result.measured_gradient_owners
        assert not torch.equal(mira_before,net.mira.hierarchical_skin.bone_scorer.weight)
    else:
        assert result.native_mira_independent_loss is None
