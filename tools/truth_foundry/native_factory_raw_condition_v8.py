"""Factory F05/F06 -> raw image-condition candidate, no model H or source minting.

Run the existing native A and B task samplers under exact selected checkpoint
bytes. Original pixels are A's only input; B consumes predicted A, never its
source canonical target. Keep full square output and named camera order, as in
product inference. An independent execution review remains mandatory.
"""
from dataclasses import replace
from collections.abc import Mapping
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.material_record_condition_v1 import tensor_pin_v1
from models.rss_vnext.material_live_iris_v8 import LiveIRISConditionV8,EXECUTION_SCHEMA
from models.rss_vnext.realsas_camera_basis_policy_v1 import (
    LEGACY_CAMERA_BASIS_V1,NATIVE_CAMERA_BASIS_V1,NATIVE_VIEW_ORDER_V1,
    camera_basis_for_reference_pose_v1,require_conditioning_camera_basis_v1)
from models.rss_vnext.realsas_scene_conditioning_v1 import (
    NativeStageBConditioningBankV1,transport_native_stage_b_levels_v1,
    native_stage_b_level_receipts_v1,native_single_generation_binding_v1)
from models.rss_vnext.material_single_reference_inference_v1 import canonical_stage_b_front_v1
from models.rss_vnext.realsas_single_reference_stage_a_v1 import (
    NativeSingleReferenceCanonicalizerV1,SingleReferenceSourceBatchV1,scheduler_identity_v1)
from models.rss_vnext.realsas_single_reference_stage_a_trainer_v1 import load_native_stage_a_task_v1,_tensor_snapshot
from models.rss_vnext.realsas_native_stage_b_reference_v1 import NativeStageBReferenceV1
from models.rss_vnext.realsas_native_stage_b_trainer_v1 import load_native_stage_b_task_v1
from models.rss_vnext.training_phase_handoff_v1 import _model_state_digest
from .native_factory_actor_v1 import bind_factory_reference_batches_v1
from .native_factory_reference_evaluator_v8 import _plan_export,_seed
from .native_factory_reference_gate_v8 import require_reference_gate_v8
from .native_factory_stageab_session_v8 import ReferenceTrainingPlanV8
from .native_factory_training_session_v8 import _pin,_file_sha


def raw_condition_camera_fields_v8(*,manifest,asset,pose,cameras,frame_evidence_sha256,
        camera_basis_policy=LEGACY_CAMERA_BASIS_V1):
    if (not all(_pin(x) for x in (manifest,asset,pose,frame_evidence_sha256))
            or not isinstance(cameras,torch.Tensor) or cameras.shape!=(1,6,13)
            or cameras.dtype!=torch.float32 or cameras.requires_grad
            or not bool(torch.isfinite(cameras).all())):
        raise ValueError("FACTORY_RAW_CONDITION_CAMERA_DOMAIN")
    if camera_basis_policy==NATIVE_CAMERA_BASIS_V1:
        require_conditioning_camera_basis_v1(cameras,policy=camera_basis_policy,view_order=NATIVE_VIEW_ORDER_V1)
    elif camera_basis_policy!=LEGACY_CAMERA_BASIS_V1:
        raise ValueError("FACTORY_RAW_CONDITION_CAMERA_POLICY")
    return dict(schema="BUSTED.GeneratedVirtualCameraFrameReview.v8.1",
        **({"camera_basis_policy":camera_basis_policy} if camera_basis_policy!=LEGACY_CAMERA_BASIS_V1 else {}),
        dataset_manifest_sha256=manifest,source_asset_sha256=asset,canonical_pose_program_sha256=pose,
        native_b_camera_sha256=tensor_pin_v1(cameras),frame_evidence_sha256=frame_evidence_sha256,
        independent_virtual_camera_frame_review=True,generated_camera_is_not_source_calibration=True)


@torch.no_grad()
def prepare_raw_condition_candidate_v8(*,a_model,a_scheduler,a_path,a_export,a_fit_plan,a_batch,
        b_model,b_path,b_export,b_fit_plan,source_key,asset,family,pose,source_binding_sha256,
        virtual_cameras,camera_frame_evidence_sha256,source_registry,review_registry,a_seed,b_seed,
        evaluation_only=False,render_plan=None):
    if (type(a_model) is not NativeSingleReferenceCanonicalizerV1 or type(b_model) is not NativeStageBReferenceV1
            or type(a_batch) is not SingleReferenceSourceBatchV1
            or type(a_fit_plan) is not ReferenceTrainingPlanV8 or type(b_fit_plan) is not ReferenceTrainingPlanV8
            or a_fit_plan.stage!="STAGE_A" or b_fit_plan.stage!="STAGE_B"
            or a_fit_plan.manifest_sha256!=b_fit_plan.manifest_sha256
            or type(evaluation_only) is not bool or type(source_key) is not str or not source_key.strip()
            or type(family) is not str or not family.strip()
            or not all(_pin(x) for x in (asset,pose,source_binding_sha256))):
        raise ValueError("FACTORY_RAW_CONDITION_DOMAIN")
    from models.rss_vnext.reference_pose_policy_v8 import (
        NATIVE_REFERENCE_POLICY,require_reference_export_pair_v8,reference_row_policy_v8,
        reference_pose_policy_fields_v8)
    policy=require_reference_export_pair_v8(a_export,b_export)
    if a_fit_plan.canonical_input_policy!=b_fit_plan.canonical_input_policy:
        raise ValueError("FACTORY_RAW_CONDITION_FRAMING_POLICY_DRIFT")
    if a_fit_plan.reference_pose_policy!=policy or b_fit_plan.reference_pose_policy!=policy:
        raise ValueError("FACTORY_RAW_CONDITION_REFERENCE_POLICY_DRIFT")
    policy_fields=reference_pose_policy_fields_v8(policy)
    policy_arg={"expected_reference_pose_policy":policy} if policy==NATIVE_REFERENCE_POLICY else {}
    manifest=a_fit_plan.manifest_sha256
    a_sha=_plan_export(a_fit_plan,a_export,a_path,"STAGE_A")
    b_sha=_plan_export(b_fit_plan,b_export,b_path,"STAGE_B")
    if not all(_pin(v.get("reference_gate_prefit_sha256")) for v in (a_export,b_export)):
        raise ValueError("FACTORY_RAW_CONDITION_PREFIT_REQUIRED")
    gate=require_reference_gate_v8("AB",manifest,{"STAGE_A":a_export,"STAGE_B":b_export},review_registry)
    a_key=a_batch.source_render_qualification_key
    bind_factory_reference_batches_v1(manifest=manifest,registry=source_registry,source_asset_sha256=asset,
        reference_program_sha256=pose,stage_a=a_batch,render_plan=render_plan,evaluation_only=evaluation_only)
    if policy==NATIVE_REFERENCE_POLICY and reference_row_policy_v8(source_registry[a_key],source_registry)!=policy:
        raise ValueError("FACTORY_RAW_CONDITION_REFERENCE_POLICY_DRIFT")
    row_sha=digest_json(dict(source_registry[a_key]))
    split="heldout" if evaluation_only else "fit"
    for key in {a_key,source_key}:
        expected=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",dataset_manifest_sha256=manifest,
            source_qualification_key=key,source_asset_sha256=asset,source_family_id=family,
            split=split,independent_source_family_review=True)
        if review_registry.get(key+":phase_source_split")!=expected:
            raise ValueError("FACTORY_RAW_CONDITION_SOURCE_SPLIT_HOLD")
    if evaluation_only and any(s.asset_sha256==asset or s.family==family for plan in (a_fit_plan,b_fit_plan) for s in plan.sources):
        raise ValueError("FACTORY_RAW_CONDITION_SPLIT_LEAKAGE")
    original=a_batch.source_rgba
    if original.requires_grad or original.dtype!=torch.float32:
        raise ValueError("FACTORY_RAW_CONDITION_ORIGINAL_DOMAIN")
    # Original binding is shared with H and TRELLIS. It is an externally
    # reviewed identity, not a hash invented from predicted pixels.
    binding=dict(schema="BUSTED.OriginalConditionBindingReview.v8.1",dataset_manifest_sha256=manifest,
        **policy_fields,
        source_qualification_key=source_key,source_asset_sha256=asset,source_family_id=family,
        source_a_key=a_key,source_a_receipt_sha256=row_sha,original_rgba_sha256=tensor_pin_v1(original),
        source_binding_sha256=source_binding_sha256,canonical_pose_program_sha256=pose,
        independent_original_source_binding_review=True)
    if review_registry.get(source_key+":original_condition_binding")!=binding:
        raise ValueError("FACTORY_RAW_CONDITION_ORIGINAL_BINDING_HOLD")
    camera_policy=camera_basis_for_reference_pose_v1(policy)
    camera=raw_condition_camera_fields_v8(manifest=manifest,asset=asset,pose=pose,
        cameras=virtual_cameras,frame_evidence_sha256=camera_frame_evidence_sha256,camera_basis_policy=camera_policy)
    camera_sha=digest_json(camera)
    if review_registry.get("factory_virtual_camera:"+camera_sha)!=camera:
        raise ValueError("FACTORY_RAW_CONDITION_CAMERA_REVIEW_HOLD")
    payload=torch.load(a_path,map_location="cpu",weights_only=True)
    load_native_stage_a_task_v1(model=a_model,path=a_path,expected_sha256=a_sha,
        expected_curriculum_sha256=payload["curriculum_sha256"],expected_corpus_sha256=manifest,
        expected_canonical_input_policy=a_fit_plan.canonical_input_policy,**policy_arg)
    load_native_stage_b_task_v1(b_model,b_path,expected_sha256=b_sha,manifest_sha256=manifest,
        expected_canonical_input_policy=b_fit_plan.canonical_input_policy,**policy_arg)
    pipe=b_model.pipeline
    if (any(m.training for m in a_model.modules())
            or any(m.training for m in (pipe.unet,pipe.vae,pipe.image_encoder,pipe.text_encoder,pipe.image_normalizer))):
        raise ValueError("FACTORY_RAW_CONDITION_MODEL_MODE")
    if scheduler_identity_v1(a_scheduler)!=a_fit_plan.scheduler_sha256:
        raise ValueError("FACTORY_RAW_CONDITION_SCHEDULER_DRIFT")
    before_a=_model_state_digest(_tensor_snapshot(a_model))
    before_b=_model_state_digest(dict(pipe.unet.state_dict()))
    # Only spatial resolution is taken from the canonical target recipe.
    # Its RGB, alpha and pose metadata are not passed to either sampler.
    pred=a_model.sample_rgba(original,scheduler=a_scheduler,generator=_seed(a_seed,original.device),
        height=a_batch.target_canonical_rgba.shape[-2],width=a_batch.target_canonical_rgba.shape[-1],
        steps=40,guidance=5.)
    front=canonical_stage_b_front_v1(pred)
    levels=b_model.sample_reference(front,generator=_seed(b_seed,pipe._execution_device))
    if type(levels) is not tuple or len(levels)!=3:
        raise ValueError("FACTORY_RAW_CONDITION_B_LEVELS")
    banks=[]
    for i,pair in enumerate(levels):
        if type(pair) is not tuple or len(pair)!=2 or any(not isinstance(x,torch.Tensor) for x in pair):
            raise ValueError("FACTORY_RAW_CONDITION_B_LEVEL_DOMAIN")
        rgb,normal=(x.detach().to(original.device,dtype=torch.float32) for x in pair)
        banks.append(NativeStageBConditioningBankV1(rgb,normal,virtual_cameras.to(original.device),
            camera_frame_evidence_sha256,level=i,camera_basis_policy=camera_policy))
    transported=transport_native_stage_b_levels_v1(tuple(banks))
    if (_model_state_digest(_tensor_snapshot(a_model))!=before_a
            or _model_state_digest(dict(pipe.unet.state_dict()))!=before_b
            or _file_sha(a_path)!=a_sha or _file_sha(b_path)!=b_sha):
        raise ValueError("FACTORY_RAW_CONDITION_PARENT_MUTATION")
    generation=native_single_generation_binding_v1(stage_a_checkpoint_sha256=a_sha,stage_b_checkpoint_sha256=b_sha,
        source_binding_sha256=source_binding_sha256,pose_program_sha256=pose,reference_pose_policy=policy)
    condition=LiveIRISConditionV8(original[:,None],*transported[0].tensors(),generation,source_binding_sha256,
        camera_basis_policy=camera_policy)
    identity=dict(schema=EXECUTION_SCHEMA,**policy_fields,
        condition_fields=condition.fields(manifest=manifest,source_key=source_key,asset=asset),
        stage_a_checkpoint_sha256=a_sha,stage_b_checkpoint_sha256=b_sha,canonical_pose_program_sha256=pose,
        source_a_receipt_sha256=row_sha,original_binding_review_sha256=digest_json(binding),
        camera_review_sha256=camera_sha,reference_gate_report_sha256=gate["report_sha256"],
        predicted_canonical_rgba_sha256=tensor_pin_v1(pred),stage_b_conditioning_rgb_sha256=tensor_pin_v1(front),
        stage_b_levels=native_stage_b_level_receipts_v1(transported),
        a_seed=a_seed,b_seed=b_seed,a_steps=40,a_guidance=5.,b_steps=40,b_guidance=3.,
        source_family_id=family,split=split,original_observation_count=1,condition_level=0,
        native_target_conditioning_used=False,optimizer_executed=False,training_admission=False)
    pin=digest_json(identity)
    condition=replace(condition,execution_sha256=pin)
    return dict(condition=condition,predicted_canonical_rgba=pred,stage_b_banks=tuple(banks),
        identity=identity,candidate_sha256=pin,
        receipt_candidate_fields=condition.fields(manifest=manifest,source_key=source_key,asset=asset),
        teacher_admission=False)


@torch.no_grad()
def prepare_raw_condition_proposal_candidate_v8(*,candidate,trellis_runtime,trellis_request,output_device=None):
    from models.rss_vnext.trellis2_shape_producer_v1 import TrellisShapeRequestV1
    from models.rss_vnext.trellis2_shape_runtime_v1 import TrellisShapeRuntimeV1
    if (type(trellis_runtime) is not TrellisShapeRuntimeV1 or type(trellis_request) is not TrellisShapeRequestV1
            or not isinstance(candidate,Mapping) or candidate.get("teacher_admission") is not False):
        raise ValueError("FACTORY_RAW_PROPOSAL_DOMAIN")
    body=candidate["identity"];raw=candidate["condition"];a=candidate["predicted_canonical_rgba"]
    fields=body["condition_fields"]
    if (type(raw) is not LiveIRISConditionV8 or digest_json(body)!=candidate["candidate_sha256"]
            or raw.execution_sha256!=candidate["candidate_sha256"]
            or raw.fields(manifest=fields["dataset_manifest_sha256"],source_key=fields["source_qualification_key"],
                asset=fields["source_asset_sha256"])!=dict(fields,execution_sha256=raw.execution_sha256)
            or tensor_pin_v1(a)!=body["predicted_canonical_rgba_sha256"]
            or trellis_request.canonical_generator_sha256!=body["stage_a_checkpoint_sha256"]):
        raise ValueError("FACTORY_RAW_PROPOSAL_PARENT_DRIFT")
    result=trellis_runtime.produce(original_rgba=raw.original_rgba[:,0],predicted_canonical_rgba=a,
        request=trellis_request,output_device=raw.original_rgba.device if output_device is None else output_device)
    e=result.execution_fields;proposal=result.proposal
    if (e.get("canonical_rgba_sha256")!=body["predicted_canonical_rgba_sha256"]
            or e.get("canonical_generator_sha256")!=body["stage_a_checkpoint_sha256"]
            or e.get("proposal_binding")!=proposal.binding_fields()
            or e.get("upstream_execution_qualified") is not False
            or proposal.source_rgba_sha256!=tensor_pin_v1(raw.original_rgba[:,0])):
        raise ValueError("FACTORY_RAW_PROPOSAL_EXECUTION_DRIFT")
    # This is a candidate for independent review, never a trusted row writer.
    expected=dict(schema="BUSTED.RawConditionProposalExecution.v8.1",
        dataset_manifest_sha256=fields["dataset_manifest_sha256"],source_qualification_key=fields["source_qualification_key"],
        source_asset_sha256=fields["source_asset_sha256"],raw_condition_execution_sha256=raw.execution_sha256,
        execution_fields=dict(e),execution_sha256=digest_json(dict(e)),
        independent_exact_trellis_execution_review=True,generated_proposal_is_not_source_truth=True)
    return dict(proposal=proposal,execution_candidate_fields=expected,
        candidate_sha256=digest_json(expected),teacher_admission=False)
