from __future__ import annotations

from dataclasses import replace
import torch
import pytest

from models.rss_vnext import (
    RSSvNextConfig,RSSvNextPatchEncoderForTests,RSSvNextUnifiedCharacterModel,
)
from models.rss_vnext.realsas_slrm_training_driver_v1 import (
    RealSaSSLRMBatchV1,RealSaSSLRMTrainingLossWeightsV1,
    RealSaSSLRMTrainerV1,_digest,
    REALSAS_SIX_VIEW_TRAINING_PROFILE,RESEARCH_ONE_VIEW_TRAINING_PROFILE,
)
from models.rss_vnext.realsas_scene_conditioning_v1 import (
    CANONICAL_REFERENCE,SIX_VIEW_PRIOR,
)
from models.rss_vnext.realsas_joint_slrm_render_v1 import (
    STAGE_1,STAGE_2,STAGE_3,RealSaSJointTargetV1,
)


@pytest.fixture(autouse=True)
def cpu_determinism():
    torch.manual_seed(55)
    torch.set_num_threads(1)


def _batch(stage=STAGE_1,view_count=1):
    cfg=RSSvNextConfig.tiny_for_test()
    model=RSSvNextUnifiedCharacterModel(
        cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim),
    ).train()
    b,r,s,k=1,4,3,cfg.semantic_role_schema().count
    views=torch.rand((b,view_count,4,16,16))
    # The six-view product constructs H(x) from jointly generated RGB
    # and normals. Single-view ablation has no generated normal condition.
    normals=(
        torch.rand((b,6,3,16,16))*2.-1.
        if view_count==6 else None
    )
    cams=torch.zeros((b,view_count,13))
    import math
    for i in range(view_count):
        a=math.radians((-90,-45,0,45,90,180)[i]) if view_count==6 else 0.
        cams[:,i,3]=math.cos(a)
        cams[:,i,5]=-math.sin(a)
        cams[:,i,7]=1.
        cams[:,i,9]=math.sin(a)
        cams[:,i,11]=math.cos(a)
        cams[:,i,12]=1.
    xyz=torch.rand((b,r,s,3))-.5
    delta=torch.full((b,r,s),.3)
    depth=torch.tensor([.1,.4,.7])[None,None,:].expand(b,r,-1).contiguous()
    direc=torch.zeros((b,r,3));direc[...,2]=1.
    keep=torch.ones((b,r,k),dtype=torch.bool)
    if stage!=STAGE_1:keep[...,0]=False
    gt=RealSaSJointTargetV1(
        rgb_white=torch.rand((b,r,3)),alpha=torch.rand((b,r,1)),
        role_indices=torch.tensor([[1,2,0,1]]),
        qualified_rgb_mask=torch.ones((b,r),dtype=torch.bool),
        qualified_mask_mask=torch.ones((b,r),dtype=torch.bool),
        qualified_role_mask=torch.ones((b,r),dtype=torch.bool),
        source_3d_truth_binding_sha256="a"*64,
        layer_name="all" if stage==STAGE_1 else "without_secondary",
        stage=stage,
    )
    auth=CANONICAL_REFERENCE if view_count==1 else SIX_VIEW_PRIOR
    batch=RealSaSSLRMBatchV1(
        conditioning_rgba=views,conditioning_cameras=cams,
        conditioning_authority=auth,source_binding_sha256="b"*64,
        original_observed_view_count=1,
        generating_checkpoint_sha256="c"*64,
        ray_xyz=xyz,ray_deltas=delta,ray_depths=depth,
        ray_directions=direc,keep_roles=keep,
        source_3d_render_target=gt,admitted_3d_render_key="admitted",
        conditioning_normals=normals,
    )
    receipt=dict(
        admission_status="QUALIFIED_SOURCE_3D_RENDER_MULTILAYER",
        slrm_training_input_profile=(
            RESEARCH_ONE_VIEW_TRAINING_PROFILE if view_count==1
            else REALSAS_SIX_VIEW_TRAINING_PROFILE
        ),
        dataset_manifest_sha256="f"*64,
        original_source_binding_sha256=batch.source_binding_sha256,
        original_observed_view_count=1,
        conditioning_authority=auth,
        conditioning_checkpoint_sha256="c"*64,
        conditioning_rgba_sha256=_digest(views),
        conditioning_normals_sha256=(
            _digest(normals) if normals is not None else None
        ),
        conditioning_cameras_sha256=_digest(cams),
        ray_xyz_sha256=_digest(xyz),ray_deltas_sha256=_digest(delta),
        ray_depths_sha256=_digest(depth),ray_directions_sha256=_digest(direc),
        keep_roles_sha256=_digest(keep),
        target_rgb_sha256=_digest(gt.rgb_white),
        target_alpha_sha256=_digest(gt.alpha),
        target_role_sha256=_digest(gt.role_indices),
        target_rgb_mask_sha256=_digest(gt.qualified_rgb_mask),
        target_alpha_mask_sha256=_digest(gt.qualified_mask_mask),
        target_role_mask_sha256=_digest(gt.qualified_role_mask),
        training_stage=stage,semantic_layer_name=gt.layer_name,
        source_3d_truth_binding_sha256=gt.source_3d_truth_binding_sha256,
        generated_2d_as_3d_teacher=False,
        source_rights_independently_admitted=True,
        role_visibility_from_source_3d=True,
    )
    return model,batch,receipt


def _trainer(model,receipt):
    return RealSaSSLRMTrainerV1(
        model,torch.optim.AdamW(model.parameters(),lr=.001),
        dataset_manifest_sha256="f"*64,
        weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.),
        input_profile=receipt["slrm_training_input_profile"],
        trusted_source_3d_render_registry={"admitted":receipt},
    )


@pytest.mark.parametrize("stage,views",[(STAGE_1,1),(STAGE_2,6)])
def test_realsas_slrm_actual_1or6_multiview_conditioned_train_step(stage,views):
    net,batch,receipt=_batch(stage,views)
    trainer=_trainer(net,receipt)
    initial=net.iris.view_bank.image_projection.weight.clone().detach()
    losses=trainer.train_step(batch)
    assert trainer.global_step==1
    assert torch.isfinite(losses["total"]) and losses["total"].item()>0
    assert not torch.equal(initial,net.iris.view_bank.image_projection.weight.detach())
    assert net.graphics[-1].weight.grad.abs().sum()>0
    assert net.presentation_role_head[-1].weight.grad.abs().sum()>0


def test_generated_prior_not_become_3d_teacher_even_with_registry_relabel():
    net,batch,receipt=_batch(STAGE_2,6)
    malformed=receipt.copy()
    malformed["generated_2d_as_3d_teacher"]=True
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        _trainer(net,malformed).objective(batch)
    valid=_trainer(net,receipt)
    batch.conditioning_rgba[0,0,0,0,0]+=0.1
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        valid.objective(batch)


def test_mesh_stage3_cannot_use_nerf_proxy_or_unadmitted_source_sign():
    net,batch,receipt=_batch(STAGE_3,6)
    trainer=_trainer(net,receipt)
    with pytest.raises(ValueError,match="STAGE3_MESH_RENDER_REQUIRED"):
        trainer.objective(batch)


def test_stage3_missing_mesh_targets_fail_before_model_forward():
    net,batch,receipt=_batch(STAGE_3,6)
    trainer=_trainer(net,receipt)
    with pytest.raises(ValueError,match="STAGE3_MESH_RENDER_REQUIRED"):
        trainer.objective(batch)


def test_stage3_source_camera_normal_depth_are_individually_bound_to_receipt():
    from models.rss_vnext.semantic_geometry_prior import RSSvNextSemanticLayerSpec
    net,batch,receipt=_batch(STAGE_3,6)
    k=net.cfg.semantic_role_schema().count
    roles=net.cfg.semantic_role_schema().roles
    batch=replace(batch,
        stage3_flexicubes_extractor=object(),
        stage3_semantic_layer=RSSvNextSemanticLayerSpec(
            "without_secondary",roles[1:],
        ),
        stage3_camera_features=batch.conditioning_cameras.clone(),
        stage3_hw=(8,8),
        stage3_target_normal=torch.zeros((1,6*64,3)),
        stage3_target_depth=torch.ones((1,6*64,1)),
        stage3_normal_mask=torch.ones((1,6*64),dtype=torch.bool),
        stage3_depth_mask=torch.ones((1,6*64),dtype=torch.bool),
    )
    # A 4-ray teacher cannot masquerade as a six-camera 8x8 mesh teacher.
    with pytest.raises(ValueError,match="SOURCE_RENDER_DOMAIN"):
        _trainer(net,receipt).objective(batch)
    # Match the RGB teacher's six camera pixels, then make the receipts
    # complete and prove that even one changed target is caught before fit.
    size=6*64
    target=replace(batch.source_3d_render_target,
        rgb_white=torch.rand((1,size,3)),
        alpha=torch.ones((1,size,1)),
        role_indices=torch.zeros((1,size),dtype=torch.long),
        qualified_rgb_mask=torch.ones((1,size),dtype=torch.bool),
        qualified_mask_mask=torch.ones((1,size),dtype=torch.bool),
        qualified_role_mask=torch.ones((1,size),dtype=torch.bool),
    )
    batch=replace(batch,source_3d_render_target=target)
    receipt=receipt.copy()
    receipt.update({
        "target_rgb_sha256":_digest(target.rgb_white),
        "target_alpha_sha256":_digest(target.alpha),
        "target_role_sha256":_digest(target.role_indices),
        "target_rgb_mask_sha256":_digest(target.qualified_rgb_mask),
        "target_alpha_mask_sha256":_digest(target.qualified_mask_mask),
        "target_role_mask_sha256":_digest(target.qualified_role_mask),
        "independently_qualified_closed_signed_source":True,
        "stage3_source_camera_sha256":_digest(batch.stage3_camera_features),
        "stage3_normal_target_sha256":_digest(batch.stage3_target_normal),
        "stage3_depth_target_sha256":_digest(batch.stage3_target_depth),
        "stage3_normal_mask_sha256":_digest(batch.stage3_normal_mask),
        "stage3_depth_mask_sha256":_digest(batch.stage3_depth_mask),
        "stage3_render_height":8,"stage3_render_width":8,
        "stage3_world_normal_convention":"SOURCE_GEOMETRIC_NORMAL_WORLD_XYZ",
        "stage3_metric_depth_convention":"SOURCE_CAMERA_FORWARD_FIRST_HIT_WORLD_UNITS",
        "stage3_visibility_convention":"SOURCE_3D_ZBUFFER_VISIBLE_ONLY",
        "stage3_semantic_role_schema_id":net.cfg.semantic_role_schema_id,
        "stage3_layer_keep_roles":list(roles[1:]),
    })
    good=_trainer(net,receipt)
    # Intentionally do not execute CUDA; _verify_receipt is the precise
    # launcher boundary, separately tested from actual mesh raster.
    good._verify_receipt(batch)
    corrupt=replace(batch,stage3_target_depth=batch.stage3_target_depth+.01)
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        good._verify_receipt(corrupt)
    corrupt=replace(batch,stage3_target_normal=batch.stage3_target_normal+.01)
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        good._verify_receipt(corrupt)
    corrupt=replace(batch,stage3_camera_features=batch.stage3_camera_features+.001)
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        good._verify_receipt(corrupt)
    missing=dict(receipt)
    missing.pop("stage3_metric_depth_convention")
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        _trainer(net,missing)._verify_receipt(batch)


def test_source_truth_registry_resume_refuses_changes(tmp_path):
    net,batch,receipt=_batch()
    trainer=_trainer(net,receipt)
    trainer.train_step(batch)
    filename=tmp_path/"resume.pt"
    trainer.save_checkpoint(filename,sampler_cursor=8)
    same=_trainer(net,receipt)
    assert same.load_checkpoint(filename)==8
    assert same.global_step==1
    changed=dict(receipt,target_rgb_sha256="d"*64)
    with pytest.raises(ValueError,match="CHECKPOINT_RENDER_TRUTH_DRIFT"):
        _trainer(net,changed).load_checkpoint(filename)


def test_lpips_paper_term_is_required_unless_explicitly_disabled():
    net,batch,receipt=_batch()
    with pytest.raises(ValueError,match="LPIPS_REQUIRED_NOT_MSE_SURROGATE"):
        RealSaSSLRMTrainerV1(
            net,torch.optim.AdamW(net.parameters()),
            dataset_manifest_sha256="f"*64,
            trusted_source_3d_render_registry={"admitted":receipt},
        )



def test_published_six_view_baseline_never_accepts_a_single_direct_view():
    net,batch,receipt=_batch(STAGE_1,1)
    six=RealSaSSLRMTrainerV1(
        net,torch.optim.AdamW(net.parameters()),
        dataset_manifest_sha256="f"*64,
        weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.),
        trusted_source_3d_render_registry={"admitted":receipt},
    )
    with pytest.raises(ValueError,match="SIX_VIEW_BASELINE_VS_ONE_VIEW_ABLATION"):
        six.objective(batch)


def test_original_single_photo_yields_six_generated_slrm_inputs_even_stage1():
    net,batch,receipt=_batch(STAGE_1,6)
    assert batch.original_observed_view_count==1
    six=_trainer(net,receipt)
    assert six.input_profile==REALSAS_SIX_VIEW_TRAINING_PROFILE
    assert torch.isfinite(six.train_step(batch)["total"])


def test_pretrained_6_view_and_research_one_view_ablation_resume_incompatible(tmp_path):
    net,batch,receipt=_batch(STAGE_1,6)
    six=_trainer(net,receipt)
    filename=tmp_path/"six-view-checkpoint.pt"
    six.save_checkpoint(filename,sampler_cursor=5)
    alternate=RealSaSSLRMTrainerV1(
        net,torch.optim.AdamW(net.parameters()),
        dataset_manifest_sha256="f"*64,
        weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.),
        trusted_source_3d_render_registry={"admitted":receipt},
        input_profile=RESEARCH_ONE_VIEW_TRAINING_PROFILE,
    )
    with pytest.raises(ValueError,match="CHECKPOINT_OBJECTIVE_POLICY_DRIFT"):
        alternate.load_checkpoint(filename)


def test_six_view_joint_normal_conditioning_is_required_and_receipt_bound():
    net,batch,receipt=_batch(STAGE_1,6)
    trainer=_trainer(net,receipt)
    assert trainer._verify_receipt(batch) is None
    missing=replace(batch,conditioning_normals=None)
    with pytest.raises(ValueError,match="SIX_VIEW_NORMAL_CONDITION_REQUIRED"):
        trainer.objective(missing)
    tampered=replace(
        batch,conditioning_normals=batch.conditioning_normals.clone(),
    )
    # Keep the altered normal inside [-1,1], so the independent content
    # receipt check is the first rejection. An additive perturbation could
    # cross the valid normal range after a model initialization change.
    tampered.conditioning_normals[0,0,0,0,0]*=-1.
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        trainer.objective(tampered)
    # Even if a normal stream is syntactically valid, its teacher identity
    # cannot be silently omitted by a launcher.
    removed=dict(receipt)
    del removed["conditioning_normals_sha256"]
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        _trainer(net,removed).objective(batch)


def test_one_view_ablation_cannot_smuggle_predicted_six_view_normals():
    net,batch,receipt=_batch(STAGE_1,1)
    normal=torch.zeros((1,1,3,16,16))
    with pytest.raises(ValueError,match="ONE_VIEW_NORMAL_CONDITION_FORBIDDEN"):
        _trainer(net,receipt).objective(replace(batch,conditioning_normals=normal))


def test_stage1_and_stage2_separately_bind_same_six_view_normal_inputs():
    for stage in (STAGE_1,STAGE_2):
        net,batch,receipt=_batch(stage,6)
        trainer=_trainer(net,receipt)
        assert trainer._verify_receipt(batch) is None
        # Per-stage semantics can change, but the conditioning behind the
        # shared scene must be exact even for peeled-layer supervision.
        altered=replace(
            batch,conditioning_normals=batch.conditioning_normals.roll(1,-1),
        )
        with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
            trainer.objective(altered)

def test_stage3_raster_backend_and_device_are_checkpoint_pinned(tmp_path):
    from models.rss_vnext.realsas_flexicubes_mesh_render_v1 import (
        RASTER_ID as CPU_RASTER_ID,
    )
    net, batch, receipt = _batch(STAGE_1, 1)
    trainer = _trainer(net, receipt)
    assert trainer.stage3_raster_device_type == "cpu"
    assert trainer.stage3_raster_backend_id == CPU_RASTER_ID
    path=tmp_path/"stage3-backend-bound.pt"
    trainer.save_checkpoint(path,sampler_cursor=1)
    good=_trainer(net,receipt)
    assert good.load_checkpoint(path)==1
    data=torch.load(path,map_location="cpu",weights_only=True)
    data["stage3_raster_backend_identity"]="PYTORCH3D_COMPILED_FIRST_HIT_STAGE3_V1"
    forged=tmp_path/"forged-backend.pt"
    torch.save(data,forged)
    with pytest.raises(ValueError,match="CHECKPOINT_STAGE3_RASTER_DRIFT"):
        good.load_checkpoint(forged)





def test_slrm_mesh_only_stage3_allowed_but_ray_stage_requires_real_ray_objective():
    mesh_only=RealSaSSLRMTrainingLossWeightsV1(
        rgb=0.,alpha=0.,semantic=0.,lpips=0.,
        mesh_normal=1.,mesh_depth=1.,flexicubes_deformation=0.,
    )
    mesh_only.validate()
    net,batch,receipt=_batch(STAGE_3,6)
    mesh_trainer=RealSaSSLRMTrainerV1(
        net,torch.optim.AdamW(net.parameters()),
        dataset_manifest_sha256="f"*64,
        trusted_source_3d_render_registry={"admitted":receipt},
        weights=mesh_only,
    )
    # Product Stage3 still needs qualified real mesh and normal/depth targets,
    # but MUST NOT demand unrelated NeRF RGB/semantic losses.
    with pytest.raises(ValueError,match="STAGE3_MESH_RENDER_REQUIRED"):
        mesh_trainer.objective(batch)

    net,batch,receipt=_batch(STAGE_1,6)
    ray_trainer=RealSaSSLRMTrainerV1(
        net,torch.optim.AdamW(net.parameters()),
        dataset_manifest_sha256="f"*64,
        trusted_source_3d_render_registry={"admitted":receipt},
        weights=mesh_only,
    )
    with pytest.raises(ValueError,match="RAY_STAGE_SUPERVISION_REQUIRED"):
        ray_trainer.objective(batch)

    degenerate=RealSaSSLRMTrainingLossWeightsV1(
        rgb=0.,alpha=0.,semantic=0.,lpips=0.,
        mesh_normal=0.,mesh_depth=0.,flexicubes_deformation=1.,
    )
    net,batch,receipt=_batch(STAGE_3,6)
    no_mesh=RealSaSSLRMTrainerV1(
        net,torch.optim.AdamW(net.parameters()),
        dataset_manifest_sha256="f"*64,
        trusted_source_3d_render_registry={"admitted":receipt},
        weights=degenerate,
    )
    with pytest.raises(ValueError,match="MESH_STAGE_SUPERVISION_REQUIRED"):
        no_mesh.objective(batch)

def test_c_native_axis_prefix_updates_before_d_on_one_shared_scene(tmp_path,monkeypatch):
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,AXIS_V6_PRODUCT_ARCHITECTURE_ID,
        RigProgramEventV6 as E,RigTokenKindV6 as K,
    )
    from models.rss_vnext.native_axis_prefix_objective_v1 import SCHEMA,ADMISSION,MEMORY_ABI
    from models.rss_vnext.training_engine import (
        architecture_digest,axis_teacher_sequence_sha256_v6,
        source_surface_tensor_sha256 as digest,
    )
    from models.rss_vnext.realsas_virtual_camera_policy_v1 import target_canonical_and_six_cameras_v1
    from models.rss_vnext.native_rig_materialized_binding_v1 import (
        NativeRigInputsV1,bind_native_axis_prefix_slrm_batch_v1,
    )
    net,batch,receipt=_batch(STAGE_1,6)
    source=torch.rand((1,2,4,16,16))
    _,cams=target_canonical_and_six_cameras_v1(1,device="cpu",dtype=source.dtype)
    batch=replace(batch,original_observed_view_count=2,original_source_rgba=source,
                  conditioning_cameras=cams)
    receipt.update(original_observed_view_count=2,original_source_rgba_sha256=_digest(source),
                   conditioning_cameras_sha256=_digest(cams),source_asset_sha256="d"*64)
    seq=AXISSequenceV6.from_events([
        E(K.BOS),E(K.JOINT,pointer_a=-1,coord_indices=(1,2,3)),
        E(K.JOINT,pointer_a=0,coord_indices=(4,5,6)),E(K.FRAMES_START),
        E(K.FRAME,pointer_a=0,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.FRAME,pointer_a=1,frame_6d=(1.,0.,0.,0.,1.,0.)),
        E(K.CONTROLS_START),E(K.CHAINS_START),E(K.CONSTRAINTS_START),
        E(K.ANCHORS_START),E(K.SKIN_START),
        *[E(K.SKIN_CODE,skin_code_id=0) for _ in range(2*net.cfg.skin_tokens_per_joint)],
        E(K.EOS)],device=source.device)
    inputs=NativeRigInputsV1(seq,(10,20),"d"*64,"source","e"*64,"1"*64)
    registry={"admitted":receipt}
    batch=bind_native_axis_prefix_slrm_batch_v1(batch,inputs,admission_key="prefix",
                                               render_registry=registry)
    row=dict(schema=SCHEMA,admission_status=ADMISSION,
        dataset_manifest_sha256="f"*64,source_asset_sha256="d"*64,
        source_qualification_key="source",source_binding_sha256=batch.source_binding_sha256,
        combined_generation_checkpoint_sha256=batch.generating_checkpoint_sha256,
        observed_rgba_sha256=digest(source),
        architecture_id=AXIS_V6_PRODUCT_ARCHITECTURE_ID,architecture_sha256=architecture_digest(net.cfg),
        teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(seq),memory_abi=MEMORY_ABI,
        coordinate_system="IRIS_NORMALIZED_SOURCE_XYZ",source_rights_independently_verified=True,
        canonical_frame_independently_verified=True,source_joint_frame_prefix_independently_verified=True,
        source_teacher_is_loss_only=True,skin_codes_are_unqualified_placeholders=True,
        student_mesh_required=False)
    net.mira.requires_grad_(False).eval()
    net.vision.requires_grad_(False).eval()
    def make(weight=.5):
        return RealSaSSLRMTrainerV1(net,
            torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001),
            dataset_manifest_sha256="f"*64,
            weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.),
            trusted_source_3d_render_registry=registry,
            native_axis_prefix_weight=weight,
            trusted_native_axis_prefix_registry={"prefix":row},
            required_gradient_prefixes=("iris.","axis.","control_cross.","control_norm."))
    trainer=make()
    assert trainer.policy_sha256!=make(.25).policy_sha256
    with pytest.raises(ValueError,match="NATIVE_PREFIX_BATCH_POLICY"):
        trainer.train_step(replace(batch,native_axis_prefix_admission_key=""))
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        trainer.train_step(replace(batch,native_axis_prefix_source_qualification_key="other"))
    assert trainer.global_step==0
    calls=[]
    original=net.encode_generated_multiview
    def count(*args,**kwargs):
        calls.append(1)
        return original(*args,**kwargs)
    monkeypatch.setattr(net,"encode_generated_multiview",count)
    before={n:p.detach().clone() for n,p in net.axis.named_parameters()}
    codec={n:p.detach().clone() for n,p in net.mira.named_parameters()}
    result=trainer.train_step(batch)
    assert len(calls)==1 and trainer.global_step==1
    assert result["native_axis_prefix_loss"].isfinite()
    assert "native_axis_prefix.skin_code_logits" not in result
    assert "rgb_mse" in result and "semantic_ce" in result
    assert any(not torch.equal(before[n],p) for n,p in net.axis.named_parameters())
    assert all(torch.equal(codec[n],p) for n,p in net.mira.named_parameters())
    path=tmp_path/"C.pt"
    trainer.save_checkpoint(path,sampler_cursor=1)
    with pytest.raises(ValueError,match="OBJECTIVE_POLICY_DRIFT"):
        make(.25).load_checkpoint(path)


def test_native_base_color_joins_existing_c_optimizer_and_shared_h():
    from models.rss_vnext.surface_base_color_supervision_v1 import (
        BaseColorBindingV1,NativeBaseColorTargetV1,SCHEMA,
    )
    net,batch,receipt=_batch(STAGE_1,6)
    cfg=replace(net.cfg,surface_base_color_enabled=True)
    net=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim)).train()
    original=torch.rand(1,2,4,16,16)
    batch=replace(batch,original_observed_view_count=2,original_source_rgba=original)
    receipt.update(original_observed_view_count=2,original_source_rgba_sha256=_digest(original),
                   scope="synthetic",source_asset_sha256="a"*64,native_receipt_sha256="d"*64)
    target=NativeBaseColorTargetV1(
        query_xyz=torch.tensor([[[.1,.2,.3],[.2,.3,.4]]]),
        native_face=torch.tensor([[0,1]]),
        barycentric=torch.tensor([[[1.,0.,0.],[.2,.3,.5]]]),
        material_id=torch.tensor([[0,1]]),
        rgb_linear=torch.tensor([[[.1,.2,.9],[.8,.3,.2]]]),
        valid=torch.tensor([[True,True]]))
    binding=BaseColorBindingV1("C_SLRM","synthetic","a"*64,"f"*64,"d"*64,
        "e"*64,"1"*64,"2"*64,"3"*64,batch.source_binding_sha256,batch.generating_checkpoint_sha256)
    row=dict(schema=SCHEMA,admission_status="QUALIFIED_NATIVE_BASE_COLOR",
        color_space="LINEAR_RGB",coordinate_authority="QUALIFIED_CANONICAL_REST",
        address_policy="COORDINATE_FIELD_COMPATIBILITY_QUALIFIED",teacher_role="LOSS_ONLY",
        query_dtype="torch.float32",**binding.fields(),**target.tensor_hashes())
    batch=replace(batch,native_base_color_target=target,native_base_color_binding=binding,
                  native_base_color_admission_key="color")
    net.graphics_base_color.requires_grad_(True)
    trainer=RealSaSSLRMTrainerV1(net,torch.optim.AdamW([p for p in net.parameters() if p.requires_grad],lr=.001),
        dataset_manifest_sha256="f"*64,weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.),
        trusted_source_3d_render_registry={"admitted":receipt},native_base_color_weight=.25,
        trusted_native_base_color_registry={"color":row})
    before=net.graphics_base_color[-1].weight.detach().clone()
    losses=trainer.train_step(batch)
    assert trainer.global_step==1 and losses["native_base_color_query_count"]==2
    assert losses["native_base_color_loss"].item()>0
    assert not torch.equal(before,net.graphics_base_color[-1].weight)
    assert net.iris.view_bank.image_projection.weight.grad.abs().sum()>0
    assert net.graphics[-1].weight.grad.abs().sum()>0
    with pytest.raises(ValueError,match="LIVE_BATCH_IDENTITY"):
        trainer.train_step(replace(batch,native_base_color_binding=replace(binding,scope="another")))
    assert trainer.global_step==1
    sparse=replace(batch,native_base_color_target=None,native_base_color_binding=None,native_base_color_admission_key="")
    before=net.graphics_base_color[-1].weight.detach().clone()
    result=trainer.train_step(sparse)
    assert "native_base_color_loss" not in result
    assert torch.equal(before,net.graphics_base_color[-1].weight)
