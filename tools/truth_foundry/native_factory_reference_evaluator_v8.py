"""Actual A/B/H heldout prediction courts. No optimizer, no target conditioning.

Metrics are per exact source/render/seed. Aggregate qualification and
curriculum qualification remains separate from these measurement operators.
No scalar training loss substitutes for generated output.
"""
import math
from dataclasses import fields
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.realsas_single_reference_stage_a_v1 import (
    NativeSingleReferenceCanonicalizerV1,SingleReferenceSourceBatchV1,scheduler_identity_v1)
from models.rss_vnext.realsas_single_reference_stage_a_trainer_v1 import (
    load_native_stage_a_task_v1,_tensor_snapshot)
from models.rss_vnext.realsas_native_stage_b_reference_v1 import NativeStageBReferenceV1
from models.rss_vnext.realsas_native_stage_b_trainer_v1 import NativeStageBBatchV1,load_native_stage_b_task_v1
from models.rss_vnext.realsas_slrm_training_driver_v1 import RealSaSSLRMTrainerV1,V8_SHARED_H_PROFILE
from models.rss_vnext.training_phase_handoff_v1 import _model_state_digest
from .native_factory_actor_v1 import bind_factory_reference_batches_v1
from .native_factory_training_session_v8 import _pin,_file_sha
from .native_factory_stageab_session_v8 import ReferenceTrainingPlanV8,EXPORT
from .native_factory_shared_h_v8 import SharedHPlanV8,HANDOFF

SCHEMA="BUSTED.ReferenceHeldoutMeasurement.v8.1"


def _finite_image(x):
    if not x.is_floating_point() or not bool(torch.isfinite(x).all() and ((x>=0)&(x<=1)).all()):
        raise ValueError("FACTORY_REF_EVAL_PIXEL_DOMAIN")


def _masked_rmse(p,t,m):
    if p.shape!=t.shape or m.shape!=p.shape[:-1] or m.dtype!=torch.bool:
        raise ValueError("FACTORY_REF_EVAL_MASK_DOMAIN")
    if not bool(m.any()):return None
    return float((p[m].double()-t[m].double()).square().mean().sqrt())


def rgba_metrics_v8(pred,target,valid):
    # Input [B,4,H,W], valid [B,1,H,W]. Straight display RGB.
    if pred.shape!=target.shape or pred.ndim!=4 or pred.shape[1]!=4 or valid.shape!=pred[:,:1].shape:
        raise ValueError("FACTORY_REF_EVAL_RGBA_DOMAIN")
    for x in (pred,target):_finite_image(x)
    m=valid[:,0].bool();a=pred[:,3];b=target[:,3]
    white=lambda x:(x[:,:3]*x[:,3:4]+1-x[:,3:4]).permute(0,2,3,1)
    fg=m&(b>=.5);pr=m&(a>=.5)
    union=(fg|pr).sum()
    return dict(rgb_white_rmse=_masked_rmse(white(pred),white(target),m),
        foreground_rgb_white_rmse=_masked_rmse(white(pred),white(target),fg),
        alpha_rmse=_masked_rmse(a[...,None],b[...,None],m),
        silhouette_iou=float((fg&pr).sum()/union) if bool(union) else None,
        valid_pixels=int(m.sum()),source_foreground_pixels=int(fg.sum()))


def b_view_metrics_v8(rgb,normal,target_rgb,target_normal,alpha,valid):
    # Product square output is cropped back to the exact 1024x576 source
    # bank. No interpolation invented by evaluation. RGB/normal display
    # errors are separate from foreground encoded-normal direction error.
    if rgb.shape!=normal.shape or target_rgb.shape!=target_normal.shape or rgb.shape!=target_rgb.shape:
        raise ValueError("FACTORY_REF_EVAL_B_SHAPE")
    if rgb.ndim!=5 or rgb.shape[:3]!=(1,6,3) or alpha.shape!=(1,6,1,*rgb.shape[-2:]) or valid.shape!=alpha.shape:
        raise ValueError("FACTORY_REF_EVAL_B_SHAPE")
    for x in (rgb,normal,target_rgb,target_normal,alpha):_finite_image(x)
    results=[]
    for i in range(6):
        m=valid[0,i,0].bool();fg=m&(alpha[0,i,0]>=.5)
        p=(normal[0,i].permute(1,2,0).double()*2-1)[fg]
        q=(target_normal[0,i].permute(1,2,0).double()*2-1)[fg]
        angle=None
        if len(q):
            pn=p.norm(dim=-1);qn=q.norm(dim=-1)
            if bool((qn<1e-6).any()):raise ValueError("FACTORY_REF_EVAL_SOURCE_NORMAL_INVALID")
            cos=(p*q).sum(-1)/(pn*qn).clamp_min(1e-12)
            deg=torch.rad2deg(cos.clamp(-1,1).acos())
            angle=float(torch.where(pn<1e-6,torch.full_like(deg,180.),deg).mean())
        r=rgb[0,i].permute(1,2,0);t=target_rgb[0,i].permute(1,2,0)
        results.append(dict(view_index=i,rgb_rmse=_masked_rmse(r,t,m),
            foreground_rgb_rmse=_masked_rmse(r,t,fg),
            foreground_encoded_normal_angle_deg=angle,foreground_pixels=int(fg.sum()),valid_pixels=int(m.sum())))
    return results


def h_ray_metrics_v8(pred,target):
    # No semantic loss-weight or training objective score. Missing known
    # classes/pixels remain unmeasured; no optimistic zero-error fallback.
    from models.rss_vnext.realsas_joint_slrm_render_v1 import qualify_joint_teacher_role_support_v1
    qualify_joint_teacher_role_support_v1(target,pred.keep_roles)
    a=pred.alpha[...,0];b=target.alpha[...,0];m=target.qualified_mask_mask
    fg=m&(b>=.5);pr=m&(a>=.5);union=(fg|pr).sum()
    roles=target.qualified_role_mask
    label=target.role_indices;guess=pred.semantic_posterior.argmax(-1)
    counts={}
    for c in label[roles].unique().tolist():
        k=roles&(label==c)
        counts[str(c)]=dict(known=int(k.sum()),correct=int((k&(guess==c)&(a>=.5)).sum()))
    return dict(rgb_white_rmse=_masked_rmse(pred.rgb_white_composite,target.rgb_white,target.qualified_rgb_mask),
        foreground_rgb_white_rmse=_masked_rmse(pred.rgb_white_composite,target.rgb_white,target.qualified_rgb_mask&fg),
        alpha_rmse=_masked_rmse(pred.alpha,target.alpha,m),
        silhouette_iou=float((fg&pr).sum()/union) if bool(union) else None,
        role_balanced_recall=sum(v["correct"]/v["known"] for v in counts.values())/len(counts) if counts else None,
        role_counts=counts,source_foreground_pixels=int(fg.sum()),valid_alpha_pixels=int(m.sum()))


def _heldout_source(*,key,asset,family,pose,manifest,fit_families,fit_assets,source_registry,review_registry):
    row=source_registry.get(key,{})
    if (family in fit_families or asset in fit_assets or row.get("split")!="VAL"
        or any(row.get(k)!=v for k,v in dict(dataset_manifest_sha256=manifest,
            source_asset_sha256=asset,canonical_pose_program_sha256=pose).items())
        or not all(_pin(v) for v in (asset,pose)) or type(family) is not str or not family.strip()):
        raise ValueError("FACTORY_REF_EVAL_HELDOUT_SOURCE_DRIFT")
    expected=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",dataset_manifest_sha256=manifest,
        source_qualification_key=key,source_asset_sha256=asset,source_family_id=family,
        split="heldout",independent_source_family_review=True)
    if review_registry.get(key+":phase_source_split")!=expected:
        raise ValueError("FACTORY_REF_EVAL_HELDOUT_REVIEW_HOLD")
    return digest_json(dict(row))


def _plan_export(plan,receipt,path,stage):
    h=plan.identity() if type(plan) is ReferenceTrainingPlanV8 else plan.fields()
    sha=_file_sha(path)
    from models.rss_vnext.reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY,require_checkpoint_reference_policy_v8
    require_checkpoint_reference_policy_v8(receipt,getattr(plan,"reference_pose_policy",LEGACY_REFERENCE_POLICY))
    if stage!="H":
        from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY,require_checkpoint_framing_v8
        require_checkpoint_framing_v8(receipt,getattr(plan,"canonical_input_policy",LEGACY_INPUT_POLICY))
    if (receipt.get("schema")!=(HANDOFF if stage=="H" else EXPORT)
        or receipt.get("plan_sha256")!=digest_json(h)
        or receipt.get("reference_gate_prefit_sha256")!=h.get("reference_gate_prefit_sha256")
        or receipt.get("dataset_manifest_sha256")!=plan.manifest_sha256
        or receipt.get("source_checkpoint_sha256" if stage=="H" else "task_checkpoint_sha256")!=sha
        or (stage!="H" and (plan.stage!=stage or receipt.get("stage")!=stage))):
        raise ValueError("FACTORY_REF_EVAL_EXPORT_DRIFT")
    return sha


def _seed(seed,device):
    if type(seed) is not int or not 0<=seed<2**63:
        raise ValueError("FACTORY_REF_EVAL_SEED")
    return torch.Generator(device=device).manual_seed(seed)


def _result(stage,sha,key,row_sha,metrics,predictions,**extra):
    r=dict(schema=SCHEMA,stage=stage,checkpoint_sha256=sha,source_key=key,
        source_receipt_sha256=row_sha,measurements=metrics,
        prediction_sha256=[tensor_sha256_v1(x) for x in predictions],**extra,
        optimizer_executed=False,training_admission=False,product_release_qualified=False)
    return dict(r,measurement_sha256=digest_json(r))


@torch.no_grad()
def _evaluate_stage_a_heldout_v8(*,model,scheduler,path,export,fit_plan,batch,asset,family,pose,
        source_registry,review_registry,seed,render_plan=None):
    if type(model) is not NativeSingleReferenceCanonicalizerV1 or type(batch) is not SingleReferenceSourceBatchV1:
        raise ValueError("FACTORY_REF_EVAL_A_DOMAIN")
    sha=_plan_export(fit_plan,export,path,"STAGE_A");manifest=fit_plan.manifest_sha256
    key=batch.source_render_qualification_key
    row=_heldout_source(key=key,asset=asset,family=family,pose=pose,manifest=manifest,
        fit_families={s.family for s in fit_plan.sources},fit_assets={s.asset_sha256 for s in fit_plan.sources},
        source_registry=source_registry,review_registry=review_registry)
    bind_factory_reference_batches_v1(manifest=manifest,registry=source_registry,source_asset_sha256=asset,
        reference_program_sha256=pose,stage_a=batch,render_plan=render_plan,evaluation_only=True)
    from models.rss_vnext.reference_pose_policy_v8 import (
        NATIVE_REFERENCE_POLICY,reference_row_policy_v8,reference_pose_policy_fields_v8)
    policy=reference_row_policy_v8(source_registry[key],source_registry)
    if policy!=fit_plan.reference_pose_policy:
        raise ValueError("FACTORY_REF_EVAL_REFERENCE_POLICY_DRIFT")
    policy_arg={"expected_reference_pose_policy":policy} if policy==NATIVE_REFERENCE_POLICY else {}
    payload=torch.load(path,map_location="cpu",weights_only=True)
    load_native_stage_a_task_v1(model=model,path=path,expected_sha256=sha,
        expected_curriculum_sha256=payload["curriculum_sha256"],expected_corpus_sha256=manifest,
        expected_canonical_input_policy=fit_plan.canonical_input_policy,**policy_arg)
    if any(m.training for m in model.modules()):raise ValueError("FACTORY_REF_EVAL_A_MODE")
    before=_model_state_digest(_tensor_snapshot(model))
    pred=model.sample_rgba(batch.source_rgba,scheduler=scheduler,
        generator=_seed(seed,batch.source_rgba.device),height=batch.target_canonical_rgba.shape[-2],
        width=batch.target_canonical_rgba.shape[-1],steps=40,guidance=5.)
    if _model_state_digest(_tensor_snapshot(model))!=before:raise ValueError("FACTORY_REF_EVAL_A_MUTATION")
    receipt=_result("STAGE_A",sha,key,row,rgba_metrics_v8(pred,batch.target_canonical_rgba,batch.target_valid),(pred,),
        seed=seed,scheduler_sha256=scheduler_identity_v1(scheduler),steps=40,guidance=5.,
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,source_family_id=family,
        canonical_pose_program_sha256=pose,fit_plan_sha256=digest_json(fit_plan.identity()),
        source_pose_relation=source_registry[key]["source_to_canonical_pose_relation"],
        **reference_pose_policy_fields_v8(policy))
    return receipt,pred


def evaluate_stage_a_heldout_v8(**kwargs):
    receipt,_=_evaluate_stage_a_heldout_v8(**kwargs)
    return receipt


@torch.no_grad()
def _evaluate_stage_b_heldout_v8(*,model,path,export,fit_plan,batches,render_plan,asset,family,pose,
        source_registry,review_registry,seed,generated_a=None):
    if type(model) is not NativeStageBReferenceV1 or not batches or any(type(b) is not NativeStageBBatchV1 for b in batches):
        raise ValueError("FACTORY_REF_EVAL_B_DOMAIN")
    sha=_plan_export(fit_plan,export,path,"STAGE_B");manifest=fit_plan.manifest_sha256
    if render_plan is None:raise ValueError("FACTORY_REF_EVAL_B_PLAN_REQUIRED")
    joined=bind_factory_reference_batches_v1(manifest=manifest,registry=source_registry,source_asset_sha256=asset,
        reference_program_sha256=pose,stage_b=batches,render_plan=render_plan,evaluation_only=True)
    rows={}
    for b in batches:
        rows[b.key]=_heldout_source(key=b.key,asset=asset,family=family,pose=pose,manifest=manifest,
            fit_families={s.family for s in fit_plan.sources},fit_assets={s.asset_sha256 for s in fit_plan.sources},
            source_registry=source_registry,review_registry=review_registry)
        from models.rss_vnext.reference_framing_policy_v8 import reference_hw_v8
        if b.rgb.shape[-2:]!=reference_hw_v8(1024,fit_plan.canonical_input_policy):
            raise ValueError("FACTORY_REF_EVAL_B_PRODUCT_RESOLUTION_REQUIRED")
    if 0 not in joined["stage_b_by_level"]:raise ValueError("FACTORY_REF_EVAL_B_FULL_ANCHOR")
    from models.rss_vnext.reference_pose_policy_v8 import (
        NATIVE_REFERENCE_POLICY,LEGACY_REFERENCE_POLICY,reference_row_policy_v8,reference_pose_policy_fields_v8)
    policy=reference_row_policy_v8(source_registry[batches[0].key],source_registry)
    if policy!=fit_plan.reference_pose_policy:
        raise ValueError("FACTORY_REF_EVAL_REFERENCE_POLICY_DRIFT")
    policy_arg={"expected_reference_pose_policy":policy} if policy==NATIVE_REFERENCE_POLICY else {}
    load_native_stage_b_task_v1(model,path,expected_sha256=sha,manifest_sha256=manifest,
        expected_canonical_input_policy=fit_plan.canonical_input_policy,**policy_arg)
    pipe=model.pipeline
    if any(m.training for m in (pipe.unet,pipe.vae,pipe.image_encoder,pipe.text_encoder)):
        raise ValueError("FACTORY_REF_EVAL_B_MODE")
    before=_model_state_digest(dict(pipe.unet.state_dict()))
    extra=dict(dataset_manifest_sha256=manifest,source_asset_sha256=asset,source_family_id=family,
        canonical_pose_program_sha256=pose,fit_plan_sha256=digest_json(fit_plan.identity()),
        **reference_pose_policy_fields_v8(policy))
    profile="ISOLATED_B_QUALIFIED_CANONICAL_FRONT_NOT_A_GENERATION"
    generator=_seed(seed,pipe._execution_device)
    if generated_a is None:
        front=joined["stage_b_by_level"][0].canonical_front_rgb
    else:
        from models.rss_vnext.material_single_reference_inference_v1 import canonical_stage_b_front_v1
        a_receipt,a_rgba=generated_a
        if (a_receipt["prediction_sha256"]!=[tensor_sha256_v1(a_rgba)]
                or a_receipt.get("reference_pose_policy",LEGACY_REFERENCE_POLICY)!=policy):
            raise ValueError("FACTORY_REF_EVAL_CASCADE_A_DRIFT")
        profile="CASCADE_B_GENERATED_A_FRONT"
        extra.update(stage_a_measurement_sha256=a_receipt["measurement_sha256"],
            stage_a_checkpoint_sha256=a_receipt["checkpoint_sha256"],
            stage_a_seed=a_receipt["seed"],generated_canonical_rgba_sha256=tensor_sha256_v1(a_rgba))
        try:
            front=canonical_stage_b_front_v1(a_rgba)
        except ValueError as exc:
            if str(exc)!="MATERIAL_SINGLE_REFERENCE_CANONICAL_ALPHA_HOLD":
                raise
            # Retain every qualified level in the denominator. No GT fallback.
            return tuple(_result("STAGE_B",sha,b.key,rows[b.key],None,(),seed=seed,level=level,
                conditioning_profile=profile,render_plan_sha256=digest_json(render_plan),
                status="HOLD",hold_reason=str(exc),sampler_executed=False,**extra)
                for level,b in sorted(joined["stage_b_by_level"].items()))
        extra.update(conditioning_rgb_sha256=tensor_sha256_v1(front),status="MEASURED",sampler_executed=True)
    pred=model.sample_reference(front,generator=generator)
    if _model_state_digest(dict(pipe.unet.state_dict()))!=before:raise ValueError("FACTORY_REF_EVAL_B_MUTATION")
    result=[]
    for level,b in sorted(joined["stage_b_by_level"].items()):
        # Product sampler pads to 1024-square. Exact centered crop.
        rgb,norm=pred[level]
        from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY
        if fit_plan.canonical_input_policy==LEGACY_INPUT_POLICY:
            rgb=rgb[...,224:800];norm=norm[...,224:800]
        metrics=b_view_metrics_v8(rgb,norm,b.rgb,b.normal_encoded_rgb,b.alpha,b.valid)
        result.append(_result("STAGE_B",sha,b.key,rows[b.key],metrics,(rgb,norm),seed=seed,level=level,
            conditioning_profile=profile,
            render_plan_sha256=digest_json(render_plan),steps=40,guidance=3.,**extra))
    return tuple(result)


def evaluate_stage_b_heldout_v8(**kwargs):
    """Isolated B baseline; cannot accept caller-generated conditioning."""
    if "generated_a" in kwargs:
        raise ValueError("FACTORY_REF_EVAL_B_ISOLATED_ONLY")
    return _evaluate_stage_b_heldout_v8(**kwargs)


@torch.no_grad()
def evaluate_stage_ab_cascade_heldout_v8(*,a_model,a_scheduler,a_path,a_export,a_fit_plan,a_batch,
        b_model,b_path,b_export,b_fit_plan,b_batches,render_plan,asset,family,pose,
        source_registry,review_registry,a_seed,b_seed):
    """Exact loaded A -> product compositing -> exact loaded B, same source.

    Both fit plans must exclude this actor AND family. Native source RGB
    and normals are used solely as evaluation targets, not B conditioning.
    No generated image is accepted from the caller.
    """
    if (type(a_fit_plan) is not ReferenceTrainingPlanV8
        or type(b_fit_plan) is not ReferenceTrainingPlanV8
        or a_fit_plan.stage!="STAGE_A" or b_fit_plan.stage!="STAGE_B"
        or a_fit_plan.manifest_sha256!=b_fit_plan.manifest_sha256
        or a_fit_plan.reference_pose_policy!=b_fit_plan.reference_pose_policy
        or a_fit_plan.canonical_input_policy!=b_fit_plan.canonical_input_policy):
        raise ValueError("FACTORY_REF_EVAL_CASCADE_PLAN_DRIFT")
    from models.rss_vnext.reference_pose_policy_v8 import NATIVE_REFERENCE_POLICY
    if a_fit_plan.reference_pose_policy==NATIVE_REFERENCE_POLICY:
        bind_factory_reference_batches_v1(manifest=a_fit_plan.manifest_sha256,registry=source_registry,
            source_asset_sha256=asset,reference_program_sha256=pose,stage_a=a_batch,
            stage_b=b_batches,render_plan=render_plan,evaluation_only=True)
    for plan in (a_fit_plan,b_fit_plan):
        if any(s.family==family or s.asset_sha256==asset for s in plan.sources):
            raise ValueError("FACTORY_REF_EVAL_CASCADE_SPLIT_LEAKAGE")
    a=_evaluate_stage_a_heldout_v8(model=a_model,scheduler=a_scheduler,path=a_path,
        export=a_export,fit_plan=a_fit_plan,batch=a_batch,asset=asset,family=family,pose=pose,
        source_registry=source_registry,review_registry=review_registry,seed=a_seed,render_plan=render_plan)
    b=_evaluate_stage_b_heldout_v8(model=b_model,path=b_path,export=b_export,fit_plan=b_fit_plan,
        batches=b_batches,render_plan=render_plan,asset=asset,family=family,pose=pose,
        source_registry=source_registry,review_registry=review_registry,seed=b_seed,generated_a=a)
    receipt=dict(schema="BUSTED.ReferenceCascadeMeasurement.v8.1",
        dataset_manifest_sha256=a_fit_plan.manifest_sha256,source_asset_sha256=asset,
        source_family_id=family,canonical_pose_program_sha256=pose,
        stage_a=a[0],stage_b=list(b),
        optimizer_executed=False,training_admission=False,product_release_qualified=False)
    return dict(receipt,measurement_sha256=digest_json(receipt))


@torch.no_grad()
def evaluate_h_heldout_v8(*,trainer,path,export,fit_plan,batch,asset,family,pose,review_registry):
    if type(trainer) is not RealSaSSLRMTrainerV1 or type(fit_plan) is not SharedHPlanV8 or trainer.input_profile!=V8_SHARED_H_PROFILE:
        raise ValueError("FACTORY_REF_EVAL_H_DOMAIN")
    sha=_plan_export(fit_plan,export,path,"H");manifest=fit_plan.manifest_sha256
    key=batch.admitted_3d_render_key
    row=_heldout_source(key=key,asset=asset,family=family,pose=pose,manifest=manifest,
        fit_families={s[2] for s in fit_plan.sources},fit_assets={s[1] for s in fit_plan.sources},
        source_registry=trainer.trusted_source_3d_render_registry,review_registry=review_registry)
    source=trainer.trusted_source_3d_render_registry[key]
    from models.rss_vnext.reference_pose_policy_v8 import require_checkpoint_reference_policy_v8,reference_pose_policy_fields_v8
    require_checkpoint_reference_policy_v8(source,fit_plan.reference_pose_policy)
    if (trainer.manifest_sha256!=manifest or trainer.architecture_sha256!=fit_plan.architecture_sha256
        or trainer.policy_sha256!=fit_plan.objective_policy_sha256
        or source.get("stage_a_checkpoint_sha256")!=fit_plan.stage_a_task_sha256
        or source.get("stage_b_checkpoint_sha256")!=fit_plan.stage_b_task_sha256
        or source.get("native_ab_execution_independently_qualified") is not True):
        raise ValueError("FACTORY_REF_EVAL_H_PARENT_DRIFT")
    if fit_plan.reference_gate_prefit_sha256 is not None:
        from models.rss_vnext.material_live_iris_v8 import require_h_raw_condition_v8
        require_h_raw_condition_v8(batch,source,manifest=manifest,asset=asset,family=family,pose=pose,
            registry=review_registry,evaluation_only=True)
    d=torch.load(path,map_location="cpu",weights_only=True)
    before=_model_state_digest(dict(trainer.model.state_dict()))
    h=d["receipt"]
    if (h["model_state_sha256"]!=before or _model_state_digest(d["model"])!=before
        or export.get("model_state_sha256")!=before
        or h["architecture_digest"]!=fit_plan.architecture_sha256
        or h["dataset_manifest_sha256"]!=manifest or h["source_kind"]!="SLRM" or h["target_kind"]!="NATIVE_MATERIAL"):
        raise ValueError("FACTORY_REF_EVAL_H_WEIGHT_DRIFT")
    step=trainer.global_step
    pred=trainer.predict_heldout_v8(batch)
    if _model_state_digest(dict(trainer.model.state_dict()))!=before or trainer.global_step!=step:
        raise ValueError("FACTORY_REF_EVAL_H_MUTATION")
    return _result("H",sha,key,row,h_ray_metrics_v8(pred,batch.source_3d_render_target),
        (pred.rgb_white_composite,pred.alpha,pred.semantic_posterior),level=batch.native_render_level,
        render_plan_sha256=batch.native_render_plan_sha256,
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,source_family_id=family,
        canonical_pose_program_sha256=pose,fit_plan_sha256=digest_json(fit_plan.fields()),
        stage_a_checkpoint_sha256=fit_plan.stage_a_task_sha256,stage_b_checkpoint_sha256=fit_plan.stage_b_task_sha256,
        **reference_pose_policy_fields_v8(fit_plan.reference_pose_policy))
