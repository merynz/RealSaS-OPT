"""Real tiny RSS model regression only; no corpus or GPU claim."""
from dataclasses import replace
import pytest
import torch
from models.rss_vnext import RSSvNextConfig,RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
from models.rss_vnext.hybrid_surface_field_v3 import HybridSurfaceTeacherV3
from models.rss_vnext.sparse_scope_field_training_v1 import SparseScopeFieldTeacherV1,SCHEMA,UNKNOWN,CLOSED,OPEN
from models.rss_vnext.hybrid_field_bootstrap_trainer_v3 import HybridFieldBootstrapBatchV3,HybridFieldBootstrapTrainerV3
from models.rss_vnext.training_engine import source_surface_tensor_sha256 as digest
from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
from models.rss_vnext.realsas_two_source_construction_v1 import paired_generation_binding_sha256_v1

def test_actual_hybrid_network_global_only_optimizer_and_receipt_refusal(tmp_path):
    torch.manual_seed(17);torch.set_num_threads(1)
    cfg=replace(RSSvNextConfig.tiny_for_test(),hybrid_scoped_fields_v3=True,
                constructed_total_views=0,component_signed_field_enabled=False,
                skin_decoder_mode="POINT_QUERY_CROSS_ATTENTION",
                skin_group_mixture_policy="HUMANOID_TAILORRIG_RECIPROCAL_GEODESIC_V1",
                skin_max_influences=2)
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

    # The same actual network/trainer must consume independent fields even
    # above both historical limits. These are synthetic regression targets,
    # not source receipts or a First97 acceptance.
    n=66
    ids=torch.arange(n+1)*17
    kinds=torch.full((n+1,),UNKNOWN,dtype=torch.long)
    kinds[:3]=torch.tensor([CLOSED,OPEN,CLOSED])
    sr=torch.arange(n).repeat_interleave(2)
    qr=torch.tensor([0,1]).repeat(n)
    u=torch.linspace(.02,.3,len(sr))
    s=torch.zeros_like(u);sm=torch.zeros_like(u,dtype=torch.bool)
    s[:2]=torch.tensor([-1.,1.])*u[:2];sm[:2]=True
    scoped=SparseScopeFieldTeacherV1(q[0],ids,kinds,qr,sr,u,s,sm,False,"scoped")
    def scope_receipt(t):
        return dict(schema=SCHEMA,admission_status="QUALIFIED_SPARSE_GEOMETRIC_SCOPE_FIELDS",
            dataset_manifest_sha256=manifest,source_asset_sha256=asset,source_qualification_key="qualified",
            source_binding_sha256=source,generation_checkpoint_sha256=gen,
            coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",
            independently_complete_inventory=t.inventory_complete,
            source_rights_independently_verified=True,canonical_frame_independently_verified=True,
            geometric_scope_addresses_independently_verified=True,exact_udf_independently_verified=True,
            known_domain_labels_independently_verified=bool((t.scope_kind>=0).any()),
            signed_distance_independently_verified=bool(t.sdf_mask.any()),
            native_shell_bijection_required=False,source_geometry_as_encoder_input=False,
            tensor_sha256={k:digest(v) for k,v in t.tensor_fields().items()})
    scoped_batch=replace(batch,scoped_teacher=scoped)
    with pytest.raises(ValueError,match="SPARSE_SCOPE_RECEIPT_DRIFT"):
        tr.step(scoped_batch)
    assert tr.global_step==1
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},
        field_registry={"field":field,"scoped":scope_receipt(scoped)},chunk_size=2)
    previous=model.component_udf.distance[0].weight.detach().clone()
    result=tr.step(scoped_batch)
    assert result["scoped_field_report"]==dict(observed_scopes=66,inventory_scopes=67,
        unknown_kind_scopes=63,signed_scopes=1,stop_supervised=False,production_admitted=False)
    assert {"scoped_udf","scoped_sdf","scope_continue","scope_kind"} <= set(result["losses"])
    assert "scope_stop" not in result["losses"]
    assert not torch.equal(previous,model.component_udf.distance[0].weight.detach())
    assert model.component_context_proposal.udf is None
    assert model.component_context_proposal.sdf is None
    assert model.component_udf.signed_distance[0].weight.grad is not None
    assert model.premesh_axis_to_field.in_proj_bias.grad is not None
    assert model.control_cross.in_proj_bias.grad is not None
    assert not result["premesh_axis_supervised"]
    with pytest.raises(ValueError,match="SPARSE_SCOPE_RECEIPT_DRIFT"):
        tr.step(replace(scoped_batch,scoped_teacher=replace(scoped,inventory_complete=True)))
    assert tr.global_step==1
    with pytest.raises(ValueError,match="SPARSE_SCOPE_SIGN_AUTHORITY"):
        replace(scoped,scope_kind=torch.full_like(kinds,UNKNOWN)).validate()
    with pytest.raises(ValueError,match="SPARSE_SCOPE_SIGN_COVERAGE"):
        replace(scoped,sdf_mask=sm & (s>0)).validate()

    # Complete qualified geometric inventory may teach termination. Unknown
    # domain labels remain independent of inventory completeness.
    complete=SparseScopeFieldTeacherV1(q[0],ids[:2],torch.full((2,),UNKNOWN,dtype=torch.long),
        qr[:4],sr[:4],u[:4],torch.zeros(4),torch.zeros(4,dtype=torch.bool),True,"complete")
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},
        field_registry={"field":field,"complete":scope_receipt(complete)},chunk_size=2)
    result=tr.step(replace(batch,scoped_teacher=complete))
    assert result["scoped_field_report"]["stop_supervised"]
    assert "scope_stop" in result["losses"] and "scope_kind" not in result["losses"]
    assert "scoped_sdf" not in result["losses"]
    assert model.component_udf.signed_distance[0].weight.grad is None
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},
        field_registry={"field":field,"scoped":scope_receipt(scoped)},chunk_size=2,
        scope_match_pair_budget=1)
    with pytest.raises(ValueError,match="MATCH_WORK_BUDGET_HOLD"):
        tr.step(scoped_batch)
    assert tr.global_step==0

    # Real existing AXIS decoder, same network and optimizer, no source mesh.
    # Synthetic independently bound fixture, not a real admitted rig.
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        RigProgramEventV6 as E,RigTokenKindV6 as K)
    from models.rss_vnext.premesh_axis_training_v1 import PreMeshAxisTeacherV1,SCHEMA as AXIS_SCHEMA
    from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6,frozen_mira_codec_state_sha256_v6
    model.mira.codec.requires_grad_(False)
    seq=AXISSequenceV6.from_events([
        E(K.BOS),E(K.JOINT,pointer_a=-1,coord_indices=(1,2,3)),
        E(K.JOINT,pointer_a=0,coord_indices=(4,5,6)),
        E(K.FRAMES_START),E(K.FRAME,pointer_a=0,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.FRAME,pointer_a=1,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.CONTROLS_START),E(K.CHAINS_START),E(K.CONSTRAINTS_START),
        E(K.ANCHORS_START),E(K.SKIN_START),
        *[E(K.SKIN_CODE,skin_code_id=0) for _ in range(2*cfg.skin_tokens_per_joint)],
        E(K.EOS)],device=rgba.device)
    rig=PreMeshAxisTeacherV1(seq,"rig")
    rig_row=dict(schema=AXIS_SCHEMA,admission_status="QUALIFIED_NATIVE_PREMESH_RIG_PROGRAM",
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,source_qualification_key="qualified",
        source_binding_sha256=source,generation_checkpoint_sha256=gen,observed_rgba_sha256=digest(rgba),
        architecture_id=AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),
        mira_codec_state_sha256=frozen_mira_codec_state_sha256_v6(model),
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,native_rig_program_independently_verified=True,
        source_teacher_is_loss_only=True,student_mesh_required=False)
    # Synthetic trusted D snapshot receipt for the optimizer fixture. The
    # separate native D test executes real codec fit/export.
    rig_row["stationary_d_fsq_teacher"]=dict(schema="RSSvNext.StationaryDFSQTeacher.v1",
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,
        source_qualification_key="qualified",source_binding_sha256=source,
        combined_generation_checkpoint_sha256=gen,
        teacher_sequence_sha256=rig_row["teacher_sequence_sha256"],
        mira_codec_state_sha256=rig_row["mira_codec_state_sha256"],
        domain="D_QUALIFIED_NATIVE_INDEXED_H_ONLY_BASE_CODEC",
        product_skin_qualified=False,d_step=1,d_handoff_sha256="f"*64)
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-3)
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},
        field_registry={"field":field,"complete":scope_receipt(complete),"rig":rig_row},chunk_size=2)
    # Geometry + skeleton may train BEFORE FSQ exists. Exact same grammar,
    # but the entire placeholder suffix must have zero objective authority.
    prefix=replace(rig,admission_key="prefix",skeleton_prefix_only=True)
    prefix_row=dict(rig_row,admission_status="QUALIFIED_NATIVE_PREMESH_SKELETON_PREFIX",
        skin_codes_are_unqualified_placeholders=True,source_joint_frame_prefix_independently_verified=True)
    for k in ("stationary_d_fsq_teacher","mira_codec_state_sha256","native_rig_program_independently_verified"):
        prefix_row.pop(k)
    prefix_tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},
        field_registry={"field":field,"complete":scope_receipt(complete),"prefix":prefix_row},chunk_size=2)
    prefix_batch=replace(batch,scoped_teacher=complete,premesh_axis_teacher=prefix)
    before=model.axis.skin_code_head.weight.detach().clone()
    prefix_result=prefix_tr.step(prefix_batch)
    assert prefix_result["premesh_axis_skeleton_prefix_only"]
    assert "premesh_axis_skeleton_prefix" in prefix_result["losses"]
    assert "premesh_axis_program" not in prefix_result["losses"]
    assert model.axis.coord_head.weight.grad is not None
    assert model.axis.skin_code_head.weight.grad is None
    assert torch.equal(model.axis.skin_code_head.weight,before)
    with pytest.raises(ValueError,match="HYBRID_BOOTSTRAP_STEP_DOMAIN"):
        prefix_tr.step(replace(prefix_batch,generated_skeleton_feedback=True))
    with pytest.raises(ValueError,match="PREMESH_AXIS_RECEIPT_DRIFT"):
        prefix_tr.step(replace(prefix_batch,premesh_axis_teacher=replace(prefix,skeleton_prefix_only=False)))
    assert prefix_tr.global_step==1
    joint_batch=replace(batch,scoped_teacher=complete,premesh_axis_teacher=rig)
    result=tr.step(joint_batch)
    assert result["premesh_axis_supervised"] and result["student_mesh_required"] is False
    assert "premesh_axis_program" in result["losses"]
    assert model.axis.kind_head.weight.grad is not None
    assert model.premesh_axis_to_field.in_proj_bias.grad is not None
    assert not result["generated_skeleton_feedback"]
    with pytest.raises(ValueError,match="PREMESH_AXIS_RECEIPT_DRIFT"):
        tr.step(replace(joint_batch,premesh_axis_teacher=replace(rig,admission_key="wrong")))
    assert tr.global_step==1

    # Native MIRA queries must share the same actual premesh AXIS memory
    # without building an M*. Reuse the existing reviewed fixture protocol.
    from tests.models.test_rss_vnext_native_r3_skin_field_v1 import _source
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    native,native_registry=_source()
    witness=replace(native.source_face_witness,source_asset_sha256=asset)
    seq_digest=axis_teacher_sequence_sha256_v6(seq)
    native=replace(native,source_face_witness=witness,
        axis_teacher_sequence_sha256=seq_digest)
    native_row=dict(native_registry["qualified"],dataset_manifest_sha256=manifest,
        source_asset_sha256=asset,source_face_witness_sha256=witness.receipt_sha256(),
        teacher_receipt_sha256=native.receipt_sha256(),
        native_skin_sha256=tensor_sha256_v1(native.native_skin),
        axis_teacher_sequence_sha256=seq_digest)
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},
        field_registry={"field":field,"complete":scope_receipt(complete),"rig":rig_row,
                        "qualified:native_r3":native_row},chunk_size=2)
    result=tr.step(replace(joint_batch,native_skin_teacher=native))
    assert "premesh_native_skin" in result["losses"]
    assert "MIRA_NATIVE" in result["gradient_owners"]
    assert result["native_skin_report"]["qualified_point_count"]==2
    assert result["native_skin_report"]["student_mesh_required"] is False
    assert any(p.grad is not None for p in model.mira.spatial_decoder.parameters())
    with pytest.raises(ValueError,match="PREMESH_MIRA_AXIS_SEQUENCE_DRIFT"):
        tr.step(replace(joint_batch,native_skin_teacher=replace(native,axis_teacher_sequence_sha256="0"*64)))
    assert tr.global_step==1

    # Exercise actual Factory numeric materialization and the production-shaped
    # consumer ABI in the SAME native-skin + rig + field optimizer. The
    # independently admitted receipt below is a synthetic regression fixture.
    import numpy as np
    from tools.truth_foundry.scoped_field_teacher_materialization_v1 import measure_scoped_targets_v1
    from tools.truth_foundry.native_surface_scope_v4 import sha
    from models.rss_vnext.sparse_scope_field_training_v1 import load_materialized_scope_teacher_v1
    arrays,report=measure_scoped_targets_v1(
        witness.vertices.numpy(),witness.faces.numpy(),np.array([10,42]),
        np.array([10,42]),np.array([OPEN,UNKNOWN]),inventory_complete=True,
        local_faces=2,global_probes=8)
    assert report["teacher_admission"] is False and report["scope_count"]==2
    assert report["rows"][1]["signed_pairs"]==0
    archive=tmp_path/"SCOPED_FIELD_TARGETS.npz"
    np.savez_compressed(archive,**arrays)
    proposal=SparseScopeFieldTeacherV1(
        **{k:torch.from_numpy(v) for k,v in arrays.items() if k!="inventory_complete"},
        inventory_complete=True,admission_key="materialized")
    materialized_row=dict(scope_receipt(proposal),targets_archive_sha256=sha(archive))
    registry={"field":field,"materialized":materialized_row,"rig":rig_row,
              "qualified:native_r3":native_row}
    args=dict(admission_key="materialized",manifest_sha256=manifest,
        source_asset_sha256=asset,source_qualification_key="qualified",
        source_binding_sha256=source,generation_checkpoint_sha256=gen,tensor_digest=digest)
    with pytest.raises(ValueError,match="ARCHIVE_NOT_ADMITTED"):
        load_materialized_scope_teacher_v1(archive,registry={},**args)
    bound=load_materialized_scope_teacher_v1(archive,registry=registry,**args)
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},field_registry=registry,chunk_size=2)
    result=tr.step(replace(joint_batch,scoped_teacher=bound,native_skin_teacher=native))
    assert result["scoped_field_report"]["unknown_kind_scopes"]==1
    assert result["scoped_field_report"]["stop_supervised"]
    assert result["native_skin_report"]["qualified_point_count"]==2
    assert {"scoped_udf","premesh_axis_program","premesh_native_skin"}<=set(result["losses"])
    # Native SLR uses the same geometry address without forcing a complete
    # semantic partition onto the native skin objective.
    from models.rss_vnext.premesh_slr_training_v1 import NativeSLRSurfaceTeacherV1,SCHEMA as SLR_SCHEMA
    slr_w=replace(witness,face_layer_ids=torch.tensor([-1,1]))
    slr_t=NativeSLRSurfaceTeacherV1(slr_w,torch.tensor([False,True]),"slr")
    schema=cfg.semantic_role_schema()
    slr_row=dict(schema=SLR_SCHEMA,admission_status="QUALIFIED_NATIVE_PARTIAL_SLR_SURFACE",
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,
        source_qualification_key="qualified",source_binding_sha256=source,
        generation_checkpoint_sha256=gen,observed_rgba_sha256=digest(rgba),
        role_schema_id=schema.schema_id,role_names=list(schema.roles),
        layer_namespace_sha256=slr_w.layer_namespace_sha256,
        native_face_witness_sha256=slr_w.receipt_sha256(),sample_mask_sha256=digest(slr_t.sample_mask),
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,native_role_labels_independently_reviewed=True,
        source_geometry_as_encoder_input=False,generated_views_as_semantic_teacher=False)
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},field_registry=dict(registry,slr=slr_row),chunk_size=2)
    result=tr.step(replace(joint_batch,scoped_teacher=bound,native_skin_teacher=native,native_slr_teacher=slr_t))
    assert {"native_slr","premesh_native_skin","premesh_axis_program","scoped_udf"}<=set(result["losses"])
    assert result["native_slr_report"]==dict(admitted_samples=1,unknown_samples=1,masked_samples=1,student_mesh_required=False)
    assert "SLR_NATIVE" in result["gradient_owners"]
    with pytest.raises(ValueError,match="NATIVE_SLR_SAMPLE_DOMAIN"):
        tr.step(replace(joint_batch,scoped_teacher=bound,native_skin_teacher=native,
            native_slr_teacher=replace(slr_t,sample_mask=torch.ones(2,dtype=torch.bool))))
    assert tr.global_step==1
    with archive.open("ab") as fh:fh.write(b"drift")
    with pytest.raises(ValueError,match="ARCHIVE_HASH_DRIFT"):
        load_materialized_scope_teacher_v1(archive,registry=registry,**args)
