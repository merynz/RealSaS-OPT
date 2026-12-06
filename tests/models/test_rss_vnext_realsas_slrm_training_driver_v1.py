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
        role_indices=torch.tensor([[1,2,0 if stage==STAGE_1 else 1,1]]),
        qualified_rgb_mask=torch.ones((b,r),dtype=torch.bool),
        qualified_mask_mask=torch.ones((b,r),dtype=torch.bool),
        qualified_role_mask=torch.ones((b,r),dtype=torch.bool),
        source_3d_truth_binding_sha256="a"*64,
        layer_name="all" if stage==STAGE_1 else "without_secondary",
        stage=stage,
    )
    auth=CANONICAL_REFERENCE if view_count==1 else SIX_VIEW_PRIOR
    original=torch.rand((b,1,4,16,16)) if view_count==6 else None
    batch=RealSaSSLRMBatchV1(
        conditioning_rgba=views,conditioning_cameras=cams,
        conditioning_authority=auth,source_binding_sha256="b"*64,
        original_observed_view_count=1,
        generating_checkpoint_sha256="c"*64,
        ray_xyz=xyz,ray_deltas=delta,ray_depths=depth,
        ray_directions=direc,keep_roles=keep,
        source_3d_render_target=gt,admitted_3d_render_key="admitted",
        conditioning_normals=normals,
        original_source_rgba=original,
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
    if original is not None:
        receipt["original_source_rgba_sha256"]=_digest(original)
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
        role_indices=torch.ones((1,size),dtype=torch.long),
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
        "stage3_signed_hole_policy":"EQ14_DIRECTED_AXIS_EDGES_SIGN_TO_BINARY_SUM_V1",
        "stage3_signed_hole_role_set_independently_qualified":True,
        "stage3_signed_hole_source_evidence_sha256":"d"*64,
        "stage3_signed_hole_grid_cells":[net.cfg.iris.extraction_training_resolution]*3,
    })
    good=_trainer(net,receipt)
    # Intentionally do not execute CUDA; _verify_receipt is the precise
    # launcher boundary, separately tested from actual mesh raster.
    good._verify_receipt(batch)
    bad=dict(receipt,stage3_signed_hole_role_set_independently_qualified=False)
    with pytest.raises(ValueError,match="SIGNED_HOLE_RECEIPT_HOLD"):
        _trainer(net,bad)._verify_receipt(batch)
    bad=dict(receipt,stage3_signed_hole_grid_cells=[5,5,5])
    with pytest.raises(ValueError,match="SIGNED_HOLE_RECEIPT_HOLD"):
        _trainer(net,bad)._verify_receipt(batch)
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
    with pytest.raises(ValueError,match="CAMERA_FREE_SOURCE_PIXELS_REQUIRED"):
        six.objective(replace(batch,original_source_rgba=None))
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        six.objective(replace(batch,original_source_rgba=1-batch.original_source_rgba))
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


def test_reference_loss_defaults_and_explicit_factory_layout_gate():
    from dataclasses import replace
    w=RealSaSSLRMTrainingLossWeightsV1()
    assert (w.lpips,w.mesh_normal,w.mesh_depth,w.flexicubes_deformation,w.flexicubes_weight_l2)==(2.,.2,.5,.5,.1)
    net,batch,receipt=_batch(STAGE_1,6)
    trainer=RealSaSSLRMTrainerV1(net,torch.optim.AdamW(net.parameters()),
        dataset_manifest_sha256="f"*64, trusted_source_3d_render_registry={"admitted":receipt},
        lpips_loss_fn=lambda a,b:(a-b).square().mean())
    with pytest.raises(ValueError,match="EXPLICIT_LPIPS_IMAGE_LAYOUT_REQUIRED"):
        trainer.objective(batch)
    layout=(1,batch.source_3d_render_target.rgb_white.shape[1])
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):
        trainer.objective(replace(batch,lpips_image_hw=layout))


def test_peeled_role_teacher_rejected_even_if_receipt_is_rehashed():
    net,batch,receipt=_batch(STAGE_2,6)
    target=replace(batch.source_3d_render_target,role_indices=torch.zeros_like(batch.source_3d_render_target.role_indices))
    receipt=dict(receipt,target_role_sha256=_digest(target.role_indices))
    with pytest.raises(ValueError,match="TEACHER_REMOVED_ROLE_LABEL"):
        _trainer(net,receipt)._verify_receipt(replace(batch,source_3d_render_target=target))


def _native_c_batch():
    from models.rss_vnext.realsas_scene_conditioning_v1 import (
        NativeStageBConditioningBankV1,native_stage_b_to_shared_conditioning_v1,
        NATIVE_B_TO_H_POLICY,H_VIEW_NAMES)
    from models.rss_vnext.realsas_native_stage_b_reference_v1 import VIEWS
    from models.rss_vnext.realsas_joint_slrm_render_v1 import (
        NATIVE_NERF_RAY_POLICY_V1,native_nerf_raster_rays_v1,native_nerf_uniform_cells_v1)
    net,batch,receipt=_batch(STAGE_1,6)
    idx=[H_VIEW_NAMES.index(name) for name in VIEWS]
    bank=NativeStageBConditioningBankV1(batch.conditioning_rgba[:,idx,:3].contiguous(),
        ((batch.conditioning_normals[:,idx]+1.)*.5).contiguous(),
        batch.conditioning_cameras[:,idx].contiguous(),"e"*64)
    rgba,cam,norm=native_stage_b_to_shared_conditioning_v1(bank)
    camera=torch.tensor([0.,0.,-2.,1.,0.,0.,0.,1.,0.,0.,0.,1.,.8]).reshape(1,1,13)
    origin,direction,near,far,hit=native_nerf_raster_rays_v1(camera,(8,8))
    assert bool(hit.all())
    xyz,delta,depth=native_nerf_uniform_cells_v1(origin,direction,near,far)
    target=replace(batch.source_3d_render_target,rgb_white=torch.rand(1,64,3),
        alpha=torch.ones(1,64,1),role_indices=torch.ones(1,64,dtype=torch.long),
        qualified_rgb_mask=torch.ones(1,64,dtype=torch.bool),
        qualified_mask_mask=torch.ones(1,64,dtype=torch.bool),
        qualified_role_mask=torch.ones(1,64,dtype=torch.bool))
    keep=torch.ones(1,64,net.cfg.semantic_role_schema().count,dtype=torch.bool)
    batch=replace(batch,conditioning_rgba=rgba,conditioning_cameras=cam,
        conditioning_normals=norm,native_stage_b_bank=bank,
        native_nerf_render_cameras=camera,lpips_image_hw=(8,8),
        ray_xyz=xyz,ray_deltas=delta,ray_depths=depth,ray_directions=direction,
        keep_roles=keep,source_3d_render_target=target)
    receipt.update(conditioning_rgba_sha256=_digest(rgba),conditioning_cameras_sha256=_digest(cam),
        conditioning_normals_sha256=_digest(norm),ray_xyz_sha256=_digest(xyz),
        ray_deltas_sha256=_digest(delta),ray_depths_sha256=_digest(depth),
        ray_directions_sha256=_digest(direction),keep_roles_sha256=_digest(keep),
        target_rgb_sha256=_digest(target.rgb_white),target_alpha_sha256=_digest(target.alpha),
        target_role_sha256=_digest(target.role_indices),target_rgb_mask_sha256=_digest(target.qualified_rgb_mask),
        target_alpha_mask_sha256=_digest(target.qualified_mask_mask),target_role_mask_sha256=_digest(target.qualified_role_mask),
        lpips_image_hw=[8,8],lpips_image_layout="VIEW_MAJOR_ROW_MAJOR_V1",
        native_stage_b_to_h_policy=NATIVE_B_TO_H_POLICY,native_stage_b_level=0,
        native_stage_b_rgb_sha256=_digest(bank.rgb),native_stage_b_normal_rgb_sha256=_digest(bank.normal_rgb),
        native_stage_b_virtual_cameras_sha256=_digest(bank.virtual_cameras),
        native_stage_b_camera_frame_evidence_sha256=bank.camera_frame_evidence_sha256,
        native_stage_b_camera_frame_independently_qualified=True,native_stage_b_alpha_is_transport_only=True,
        native_stage_b_normal_rgb_is_geometric_teacher=False,
        native_nerf_render_camera_sha256=_digest(camera),native_nerf_render_hw=[8,8],
        native_nerf_ray_policy=NATIVE_NERF_RAY_POLICY_V1,
        native_nerf_camera_frame_independently_qualified=True,
        native_nerf_camera_frame_evidence_sha256="a"*64)
    return net,batch,receipt


def test_native_c_requires_replayed_independent_raster_camera_and_runs_adaptive_step():
    net,batch,receipt=_native_c_batch()
    xyz=batch.ray_xyz
    with pytest.raises(ValueError,match="SOURCE_RASTER_CAMERA_REQUIRED"):
        _trainer(net,receipt)._verify_receipt(replace(batch,native_nerf_render_cameras=None))
    shifted=xyz+.01
    with pytest.raises(ValueError,match="RAY_REPLAY_DRIFT"):
        _trainer(net,dict(receipt,ray_xyz_sha256=_digest(shifted)))._verify_receipt(replace(batch,ray_xyz=shifted))
    with pytest.raises(ValueError,match="CAMERA_FRAME_RECEIPT_REQUIRED"):
        _trainer(net,dict(receipt,native_nerf_camera_frame_evidence_sha256=""))._verify_receipt(batch)
    trainer=_trainer(net,receipt)
    out=trainer.train_step(batch)
    assert trainer.global_step==1 and torch.isfinite(out["total"])


def test_v8_full_actor_h_actual_gradient_ownership_and_no_role_peeling():
    from tools.truth_foundry.native_factory_shared_h_v8 import configure_shared_h_v8,OWNERS,REQUIRED
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import SLR_ROLES_V8,SURFACE_ROLE_SCHEMA_V8
    from models.rss_vnext.realsas_slrm_training_driver_v1 import V8_SHARED_H_PROFILE
    old,batch,receipt=_native_c_batch()
    cfg=replace(old.cfg,material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        tessa_surface_requirement="OPTIONAL_RESEARCH",material_record_cell_spacing=.5,
        material_record_max_vertices=4,material_record_code_width=24,
        semantic_role_names=SLR_ROLES_V8,semantic_role_schema_id=SURFACE_ROLE_SCHEMA_V8)
    net=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    names=configure_shared_h_v8(net)
    assert names and all(n.startswith(OWNERS) for n in names)
    receipt.update(slrm_training_input_profile=V8_SHARED_H_PROFILE,
        split="TRAIN",native_render_level=0,native_render_plan_sha256="1"*64,
        native_render_selection_sha256="2"*64,native_render_selection_independently_reviewed=True,
        semantic_role_schema_id=SURFACE_ROLE_SCHEMA_V8,
        semantic_role_names=list(SLR_ROLES_V8),render_membership_is_not_slr=True,
        source_3d_render_is_full_native_actor=True)
    batch=replace(batch,native_render_plan_sha256="1"*64,native_render_selection_sha256="2"*64)
    tr=RealSaSSLRMTrainerV1(net,torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001),
        dataset_manifest_sha256="f"*64,trusted_source_3d_render_registry={"admitted":receipt},
        input_profile=V8_SHARED_H_PROFILE,required_gradient_prefixes=REQUIRED,
        weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.))
    with pytest.raises(ValueError,match="MEMBERSHIP_REQUIRED"):
        tr.objective(replace(batch,source_3d_render_target=replace(batch.source_3d_render_target,stage=STAGE_2)))
    before={n:p.detach().clone() for n,p in net.named_parameters() if not p.requires_grad}
    out=tr.train_step(batch)
    assert tr.global_step==1 and torch.isfinite(out["total"])
    assert all(torch.equal(before[n],p) and p.grad is None for n,p in net.named_parameters() if n in before)
    for prefix in REQUIRED:
        assert any(p.grad is not None and p.grad.abs().sum()>0 for n,p in net.named_parameters() if n.startswith(prefix))

    target=replace(batch.source_3d_render_target,stage=STAGE_2,layer_name="dressed")
    peeled=replace(batch,source_3d_render_target=target,native_render_level=1,
        native_render_selection_sha256="3"*64)
    row=dict(receipt,training_stage=STAGE_2,semantic_layer_name="dressed",
        native_render_level=1,native_render_selection_sha256="3"*64,
        source_3d_render_is_full_native_actor=False)
    tr=RealSaSSLRMTrainerV1(net,torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001),
        dataset_manifest_sha256="f"*64,trusted_source_3d_render_registry={"admitted":row},
        input_profile=V8_SHARED_H_PROFILE,required_gradient_prefixes=REQUIRED,
        weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.))
    prior=net.render_membership_head[-1].weight.detach().clone()
    out=tr.train_step(peeled)
    assert torch.isfinite(out["total"]) and net.render_membership_head[-1].weight.grad.abs().sum()>0
    assert not torch.equal(prior,net.render_membership_head[-1].weight)


def test_v8_heldout_h_ray_prediction_does_not_enter_optimizer():
    from tools.truth_foundry.native_factory_shared_h_v8 import configure_shared_h_v8,REQUIRED
    from tools.truth_foundry.native_factory_reference_evaluator_v8 import h_ray_metrics_v8
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import SLR_ROLES_V8,SURFACE_ROLE_SCHEMA_V8
    from models.rss_vnext.realsas_slrm_training_driver_v1 import V8_SHARED_H_PROFILE
    old,batch,receipt=_native_c_batch()
    cfg=replace(old.cfg,material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        tessa_surface_requirement="OPTIONAL_RESEARCH",material_record_cell_spacing=.5,
        material_record_max_vertices=4,material_record_code_width=24,
        semantic_role_names=SLR_ROLES_V8,semantic_role_schema_id=SURFACE_ROLE_SCHEMA_V8)
    net=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    configure_shared_h_v8(net)
    receipt.update(slrm_training_input_profile=V8_SHARED_H_PROFILE,
        split="VAL",native_render_level=0,native_render_plan_sha256="1"*64,
        native_render_selection_sha256="2"*64,native_render_selection_independently_reviewed=True,
        semantic_role_schema_id=SURFACE_ROLE_SCHEMA_V8,semantic_role_names=list(SLR_ROLES_V8),
        render_membership_is_not_slr=True,source_3d_render_is_full_native_actor=True)
    batch=replace(batch,native_render_plan_sha256="1"*64,native_render_selection_sha256="2"*64)
    tr=RealSaSSLRMTrainerV1(net,torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.001),
        dataset_manifest_sha256="f"*64,trusted_source_3d_render_registry={"admitted":receipt},
        input_profile=V8_SHARED_H_PROFILE,required_gradient_prefixes=REQUIRED,
        weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.))
    with pytest.raises(ValueError,match="RENDER_RECEIPT_DRIFT"):tr.train_step(batch)
    assert tr.global_step==0 and not tr.optimizer.state
    net.eval()
    state={k:v.detach().clone() for k,v in net.state_dict().items()}
    pred=tr.predict_heldout_v8(batch)
    metrics=h_ray_metrics_v8(pred,batch.source_3d_render_target)
    assert metrics["valid_alpha_pixels"]==64 and metrics["rgb_white_rmse"]>=0
    assert not pred.alpha.requires_grad and tr.global_step==0 and not tr.optimizer.state
    assert all(torch.equal(state[k],v) for k,v in net.state_dict().items())
