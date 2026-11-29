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
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-3)
    tr=HybridFieldBootstrapTrainerV3(model,opt,manifest_sha256=manifest,
        generated_registry={"conditioning":cond},
        field_registry={"field":field,"complete":scope_receipt(complete),"rig":rig_row},chunk_size=2)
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
