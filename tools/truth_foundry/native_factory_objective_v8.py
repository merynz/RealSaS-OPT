"""F16 reconstruction objective binder + real read-only objective execution.

No optimizer, registry writer, dataset writer, stage-mode mutation, or
automatic admission. Stage-specific existing checkpoint-dependent receipts
are checked before dispatch. A separate external F16 profile pins the actual
joined actor/channel/operation identities. Native loss-only fields cannot
leak into generated conditioning through this binder.
"""
from collections.abc import Mapping
import torch
from .native_factory_actor_v1 import bind_factory_native_reconstruction_v1
from .native_factory_conditional_v8 import bind_conditional_native_v8,_match
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_material_training_v1 import (
    NATIVE_STAGE,TOKEN_STAGE,FLOW_STAGE,OBSERVATION_POSE_STAGE,EDIT_STAGE,
    NativeMaterialWeightsV1,material_stationary_fields_v1,material_flow_fields_v1,
    record_proposal_binding_fields_v1,record_proposal_source_fields_v1,
)

SCHEMA="BUSTED.NativeFactoryObjectiveProfile.v8"
STAGES=(NATIVE_STAGE,TOKEN_STAGE,FLOW_STAGE,OBSERVATION_POSE_STAGE,EDIT_STAGE)
OBJECTIVES={
    NATIVE_STAGE:"native_material_objective_v1",
    TOKEN_STAGE:"material_token_objective_v1",
    FLOW_STAGE:"material_flow_objective_v1",
    OBSERVATION_POSE_STAGE:"material_observation_pose_objective_v1",
    EDIT_STAGE:"material_edit_training_objective_v1",
}


def bind_factory_objective_v8(*,model,candidate,manifest,registry,stage,inputs=None,
        channels=None,slr_subset_budgets=None):
    """Return checked kwargs and a profile candidate, NOT independent approval.

    The caller configures the existing training stage before this call.
    Inputs are explicitly enumerated by objective, not arbitrary kwargs.
    Missing optional evidence disables its own loss only.
    """
    if stage not in STAGES or model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8":
        raise ValueError("FACTORY_OBJECTIVE_STAGE_DOMAIN")
    inputs={} if inputs is None else dict(inputs)
    channels={} if channels is None else channels
    base=bind_factory_native_reconstruction_v1(model=model,candidate=candidate,manifest=manifest,registry=registry)
    key=base["teacher"].source_qualification_key
    channel_report=None;parent_teacher_channels=None;stage_fields=None;parents={}
    if stage==NATIVE_STAGE:
        if set(inputs)-{"weights","seed","negative_budget","max_wedges"}:
            raise ValueError("FACTORY_OBJECTIVE_NATIVE_INPUT_FIELDS")
        kw,channel_report=bind_conditional_native_v8(model=model,base=base,channels=channels,
            slr_subset_budgets=slr_subset_budgets)
        weights=inputs.get("weights",NativeMaterialWeightsV1())
        if type(weights) is not NativeMaterialWeightsV1:raise ValueError("FACTORY_OBJECTIVE_NATIVE_WEIGHTS")
        weights.validate()
        numeric={k:inputs.get(k,v) for k,v in (("seed",0),("negative_budget",262144),("max_wedges",2_000_000))}
        if any(type(v) is not int or v<(0 if k=="seed" else 1) for k,v in numeric.items()):
            raise ValueError("FACTORY_OBJECTIVE_NATIVE_BUDGET")
        kw.update(weights=weights,**numeric)
        from models.rss_vnext.native_material_training_v1 import material_teacher_fields_v1
        stage_fields=material_teacher_fields_v1(model,kw["teacher"],kw["sequence"],manifest)
        parents["material_codec"]=digest_json(stage_fields)
        stage_policy=dict(weights=vars(weights),**numeric)
    else:
        if set(channels)-{"native_material_appearance"} or slr_subset_budgets is not None:
            raise ValueError("FACTORY_OBJECTIVE_UNUSED_NATIVE_CHANNELS")
        # Appearance contributes to the frozen native codec/FSQ identity.
        # Preserve the SAME measured teacher through all later stages.
        # Function labels are native loss-only and must not enter frozen
        # token/flow/observation/edit inputs or their objective channel set.
        parent_base,parent_teacher_channels=bind_conditional_native_v8(model=model,
            base={k:v for k,v in base.items() if k not in ("joint_function_targets","joint_morphology_targets","slr_targets")},channels=channels)
        kw={k:v for k,v in parent_base.items() if k!="auxiliary_joint_owner_fields"}
        if stage==TOKEN_STAGE:
            if inputs:raise ValueError("FACTORY_OBJECTIVE_TOKEN_INPUT_FIELDS")
            stage_fields=material_stationary_fields_v1(model,kw["teacher"],kw["sequence"],manifest,
                canonical=kw["canonical"],canonical_axis=kw["canonical_axis"],registry=registry)
            _match(registry.get(key+":material_stationary_fsq"),stage_fields,"FACTORY_OBJECTIVE_STATIONARY_HOLD")
            parents["stationary_fsq"]=digest_json(stage_fields);stage_policy={}
        else:
            raw_profile="live_condition" in inputs
            live=stage==FLOW_STAGE and raw_profile
            common={"live_condition" if raw_profile else "state","proposal","observation_grid_target"}
            required=common if stage==FLOW_STAGE else common|({"targets"} if stage==OBSERVATION_POSE_STAGE else
                {"source_poses","source_mask","probes","policy","cost_weights"})
            if stage==FLOW_STAGE:
                required=required|{"seed"}
            optional=set() if stage==FLOW_STAGE else ({"weights","generated_policy"} if stage==OBSERVATION_POSE_STAGE else
                {"gamma_source","aux_min_probability"})
            if not required<=set(inputs) or set(inputs)-required-optional:
                raise ValueError("FACTORY_OBJECTIVE_IMAGE_INPUT_FIELDS")
            kw.update(inputs)
            flow_seed=kw.pop("seed",None) if stage==FLOW_STAGE else None
            if stage==FLOW_STAGE and (type(flow_seed) is not int or not 0<=flow_seed<2**63):
                raise ValueError("FACTORY_OBJECTIVE_FLOW_SEED_REQUIRED")
            from models.rss_vnext.contracts import RSSvNextSceneState
            state=kw.get("state")
            if raw_profile:
                from models.rss_vnext.material_live_iris_v8 import LiveIRISConditionV8
                raw=kw["live_condition"]
                if not live:kw["state"]=None
                if type(raw) is not LiveIRISConditionV8:
                    raise ValueError("FACTORY_OBJECTIVE_LIVE_IRIS_INPUT")
                flow_extra=dict(live_condition=raw)
                device=raw.original_rgba.device
            else:
                if (not isinstance(state,RSSvNextSceneState) or state.observed_rgba.ndim!=5
                        or state.observed_rgba.shape[:3]!=(1,1,4) or state.camera_features is not None
                        or state.generated_view_count!=6):
                    raise ValueError("FACTORY_OBJECTIVE_SINGLE_ORIGINAL_CONDITION_REQUIRED")
                flow_extra={}
                device=state.scene_triplanes.device
            flow=material_flow_fields_v1(model,kw["teacher"],state,manifest,proposal=kw["proposal"],
                sequence=kw["sequence"],canonical=kw["canonical"],canonical_axis=kw["canonical_axis"],
                observation_grid_target=kw["observation_grid_target"],registry=registry,**flow_extra)
            _match(registry.get(key+":material_flow"),flow,"FACTORY_OBJECTIVE_FLOW_HOLD")
            proposal=(record_proposal_source_fields_v1(raw.original_rgba,kw["proposal"]) if raw_profile
                      else record_proposal_binding_fields_v1(state,kw["proposal"]))
            _match(registry.get(key+":record_proposal"),dict(**proposal,upstream_execution_qualified=True,
                dataset_manifest_sha256=manifest,source_qualification_key=key),"FACTORY_OBJECTIVE_PROPOSAL_HOLD")
            parents.update(flow=digest_json(flow),proposal=digest_json(proposal))
            stage_fields=flow;stage_policy={}
            if stage==FLOW_STAGE:
                stage_policy["seed"]=flow_seed
                if live:stage_policy["condition_execution_policy"]="FRESH_IRIS_PER_FORWARD_V8"
                kw["generator"]=torch.Generator(device=device).manual_seed(flow_seed)
            if stage==OBSERVATION_POSE_STAGE:
                from models.rss_vnext.material_observation_pose_v1 import material_observation_pose_fields_v1,generated_observation_pose_fields_v1
                stage_fields=material_observation_pose_fields_v1(model,kw["teacher"],kw["state"],manifest,
                    sequence=kw["sequence"],canonical=kw["canonical"],canonical_axis=kw["canonical_axis"],
                    observation_grid_target=kw["observation_grid_target"],proposal=kw["proposal"],
                    targets=kw["targets"],registry=registry,live_condition=kw.get("live_condition"))
                _match(registry.get(key+":native_observation_pose"),stage_fields,"FACTORY_OBJECTIVE_OBSERVATION_HOLD")
                if kw.get("generated_policy") is not None:
                    generated=generated_observation_pose_fields_v1(stage_fields,kw["generated_policy"])
                    _match(registry.get(key+":generated_observation_pose"),generated,"FACTORY_OBJECTIVE_GENERATED_OBSERVATION_HOLD")
                    stage_policy["generated_observation_fields_sha256"]=digest_json(generated)
                stage_policy["weights"]=None if kw.get("weights") is None else dict(kw["weights"])
                parents["observation_pose"]=digest_json(stage_fields)
            elif stage==EDIT_STAGE:
                from models.rss_vnext.material_edit_training_v1 import material_edit_training_fields_v1
                stage_fields=material_edit_training_fields_v1(model,**kw)
                _match(registry.get(key+":material_edit_training"),stage_fields,"FACTORY_OBJECTIVE_EDIT_HOLD")
                parents["edit"]=digest_json(stage_fields)
            if raw_profile and not live:
                from models.rss_vnext.material_live_iris_v8 import FROZEN_DOWNSTREAM_POLICY_V8
                if stage_fields.get("condition_execution_policy")!=FROZEN_DOWNSTREAM_POLICY_V8:
                    raise ValueError("FACTORY_OBJECTIVE_DOWNSTREAM_CONDITION_POLICY")
                stage_policy["condition_execution_policy"]=FROZEN_DOWNSTREAM_POLICY_V8
                parents["frozen_downstream_condition"]=stage_fields["material_flow_receipt_sha256"]
    profile=dict(schema=SCHEMA,stage=stage,objective=OBJECTIVES[stage],
        dataset_manifest_sha256=manifest,source_qualification_key=key,
        factory_actor_candidate_sha256=candidate["candidate_sha256"],
        native_teacher_sha256=kw["teacher"].receipt_sha256(),
        stage_source_fields_sha256=digest_json(stage_fields),checkpoint_dependent_parents=parents,
        native_channels=channel_report,parent_teacher_channels=parent_teacher_channels,stage_policy=stage_policy,
        source_targets_loss_only_for_generated_stages=True)
    return kw,profile


def _require_reviewed_profile_v8(profile,registry,manifest,stage):
    pin=digest_json(profile)
    # A repeated actor may have many independently pinned invocation profiles
    # (e.g. flow noise seeds). Retain the legacy single-profile registry key.
    key=profile["source_qualification_key"]+":factory_objective:"+stage
    _match(registry.get(key+":"+pin,registry.get(key)),
        dict(schema=SCHEMA,profile_sha256=pin,dataset_manifest_sha256=manifest,
             independent_objective_input_review=True),"FACTORY_OBJECTIVE_EXTERNAL_PROFILE_HOLD")
    return pin


def _validate_objective_result_v8(result,profile,stage):
    loss=result.get("loss")
    if not isinstance(loss,torch.Tensor) or loss.ndim!=0 or not bool(torch.isfinite(loss)):
        raise ValueError("FACTORY_OBJECTIVE_LOSS_HOLD")
    terms=result.get("terms")
    if terms is None:
        weighted=result.get("weighted_terms")
        if isinstance(weighted,Mapping):
            terms={k:v[0] for k,v in weighted.items()}
        elif stage==TOKEN_STAGE:
            terms={"stationary_fsq_token":loss}
        else:
            raise ValueError("FACTORY_OBJECTIVE_TERM_BREAKDOWN_REQUIRED")
    if not isinstance(terms,Mapping) or any(not isinstance(v,torch.Tensor) or v.ndim!=0 or not bool(torch.isfinite(v)) for v in terms.values()):
        raise ValueError("FACTORY_OBJECTIVE_TERM_DOMAIN")
    report=profile["native_channels"]
    if report is not None:
        expected={v for group in report["expected_terms"].values() for v in group}
        if not expected<=set(terms):
            raise ValueError("FACTORY_OBJECTIVE_EXPECTED_TERM_MISSING:"+str(sorted(expected-set(terms))))
    return sorted(terms)


def execute_factory_objective_v8(*,model,candidate,manifest,registry,stage,inputs=None,
        channels=None,slr_subset_budgets=None):
    """Read-only objective execution: no optimizer, backward or admission."""
    kw,profile=bind_factory_objective_v8(model=model,candidate=candidate,manifest=manifest,
        registry=registry,stage=stage,inputs=inputs,channels=channels,slr_subset_budgets=slr_subset_budgets)
    pin=_require_reviewed_profile_v8(profile,registry,manifest,stage)
    result=getattr(model,OBJECTIVES[stage])(**kw)
    terms=_validate_objective_result_v8(result,profile,stage)
    return result,dict(profile_sha256=pin,stage=stage,actual_terms=terms,
        loss_finite=True,objective_executed=True,optimizer_started=False,backward_executed=False,
        gradient_qualified=False,training_admission=False,teacher_registry_written=False)


def calibrate_factory_native_objective_v8(*,model,candidate,manifest,registry,
        max_trainable_elements,inputs=None,channels=None,slr_subset_budgets=None,
        required_routes=None):
    """Actual reviewed native objective, exact gradients, no optimizer step.

    Runs configured native training-mode forward; caller controls RNG and
    checkpoint identity and should use a dedicated calibration model.
    """
    from models.rss_vnext.training_gradient_interference_v1 import audit_exact_material_gradient_reachability_v1
    from models.rss_vnext.material_loss_calibration_v1 import summarize_native_gradient_audit_v1
    kw,profile=bind_factory_objective_v8(model=model,candidate=candidate,manifest=manifest,
        registry=registry,stage=NATIVE_STAGE,inputs=inputs,channels=channels,
        slr_subset_budgets=slr_subset_budgets)
    pin=_require_reviewed_profile_v8(profile,registry,manifest,NATIVE_STAGE)
    result=getattr(model,OBJECTIVES[NATIVE_STAGE])(**kw)
    _validate_objective_result_v8(result,profile,NATIVE_STAGE)
    weights=kw["weights"]
    report=audit_exact_material_gradient_reachability_v1(named_parameters=model.named_parameters(),
        loss_terms={k:(v,getattr(weights,k)) for k,v in result["terms"].items()},
        total_loss=result["loss"],max_trainable_elements=max_trainable_elements,
        required_routes=required_routes)
    summary=summarize_native_gradient_audit_v1(report)
    return dict(profile_sha256=pin,source_qualification_key=profile["source_qualification_key"],
        calibration=summary,training_admission=False,optimizer_step_performed=False)


def train_factory_objective_v8(*,trainer,candidate,manifest,registry,stage,inputs=None,
        channels=None,slr_subset_budgets=None,gradient_audit_max_elements=None,
        gradient_required_routes=None,max_grad_norm=None,expected_profile_sha256=None):
    """Explicit optimizer entry for a reviewed V8 reconstruction profile.

    Reuse the real stage trainer and identical F16 binder; one forward.
    No self-admission or registry mutation. Stage A/B retain their trainers.
    """
    from models.rss_vnext.native_material_training_v1 import NativeMaterialTrainerV1
    if type(trainer) is not NativeMaterialTrainerV1 or trainer.stage!=stage:
        raise ValueError("FACTORY_OBJECTIVE_TRAINER_STAGE_DRIFT")
    kw,profile=bind_factory_objective_v8(model=trainer.model,candidate=candidate,
        manifest=manifest,registry=registry,stage=stage,inputs=inputs,
        channels=channels,slr_subset_budgets=slr_subset_budgets)
    pin=_require_reviewed_profile_v8(profile,registry,manifest,stage)
    if expected_profile_sha256 is not None and pin!=expected_profile_sha256:
        raise ValueError("FACTORY_OBJECTIVE_SCHEDULE_PROFILE_DRIFT")
    actual=[]
    def validate(result):
        actual.extend(_validate_objective_result_v8(result,profile,stage))
    result=trainer.train_step(**kw,result_validator=validate,
        gradient_audit_max_elements=gradient_audit_max_elements,
        gradient_required_routes=gradient_required_routes,max_grad_norm=max_grad_norm)
    return result,dict(profile_sha256=pin,stage=stage,actual_terms=actual,
        loss_finite=True,objective_executed=True,optimizer_started=True,backward_executed=True,
        optimizer_step_executed=True,gradient_gate_passed=True,
        gradient_qualified=False,training_admission=False,teacher_registry_written=False,
        optimizer_step_receipt=result["optimizer_step_receipt"])


def train_factory_ragged_step_v8(*,trainer,manifest,stage,actors,expected_profile_sha256s,
        max_grad_norm=None,gradient_audit_max_elements=None,gradient_required_routes=None):
    """One optimizer update for a pinned group of heterogeneous actor calls."""
    from models.rss_vnext.native_material_training_v1 import NativeMaterialTrainerV1
    if (type(trainer) is not NativeMaterialTrainerV1 or trainer.stage!=stage
            or type(expected_profile_sha256s) is not tuple or not expected_profile_sha256s):
        raise ValueError("FACTORY_RAGGED_STAGE_OR_SCHEDULE_DOMAIN")
    profiles=[]
    def invocations():
        for i,actor in enumerate(actors):
            if i>=len(expected_profile_sha256s) or not isinstance(actor,Mapping):
                raise ValueError("FACTORY_RAGGED_ACTOR_COUNT_DRIFT")
            if not {"candidate","registry"}<=set(actor) or set(actor)-{
                    "candidate","registry","inputs","channels","slr_subset_budgets"}:
                raise ValueError("FACTORY_RAGGED_ACTOR_FIELDS")
            kw,profile=bind_factory_objective_v8(model=trainer.model,manifest=manifest,stage=stage,**actor)
            pin=_require_reviewed_profile_v8(profile,actor["registry"],manifest,stage)
            if pin!=expected_profile_sha256s[i]:
                raise ValueError("FACTORY_OBJECTIVE_SCHEDULE_PROFILE_DRIFT")
            row=dict(profile_sha256=pin,source_qualification_key=profile["source_qualification_key"])
            profiles.append(row)
            def validate(result,profile=profile,row=row):
                row["actual_terms"]=_validate_objective_result_v8(result,profile,stage)
            yield kw,validate
            del kw,profile,actor,validate
    result=trainer.train_ragged_step(invocations(),actor_count=len(expected_profile_sha256s),
        max_grad_norm=max_grad_norm,gradient_audit_max_elements=gradient_audit_max_elements,
        gradient_required_routes=gradient_required_routes)
    return result,dict(stage=stage,profiles=profiles,optimizer_step_executed=True,
        gradient_gate_passed=True,gradient_qualified=False,training_admission=False,
        teacher_registry_written=False,optimizer_step_receipt=result["optimizer_step_receipt"])


def execute_factory_actor_objective_v8(*,stage,**kwargs):
    """Single Factory entry; delegate to existing source/model objective owner.

    Stage A/B remain independently admissible even when native mechanics
    is not available. Reconstruction stages retain the actor candidate
    and checkpoint dependency contracts. No stage advance is implied.
    """
    if stage in ("STAGE_A","STAGE_B"):
        from .native_factory_stageab_objective_v8 import execute_factory_stageab_objective_v8
        return execute_factory_stageab_objective_v8(stage=stage,**kwargs)
    return execute_factory_objective_v8(stage=stage,**kwargs)


# This is the candidate-native F16 entry, not a new admitted training stage.
# It deliberately does not route through the legacy rigid objective.
NATIVE_TRS_BINDING_SCHEMA_V8="BUSTED.NativeFactoryTRSSupervisionCandidate.v8"


@torch.no_grad()
def bind_factory_native_trs_candidate_v8(*,config,expected_review_sha256,**inputs):
    """Replay native supervision before model allocation; no DINO or GPU needed.

    Use the exact verification path consumed by the actual native TRS objective.
    Optional supplied evidence must verify; absent evidence remains unknown.
    The review pin is a caller-supplied provenance pin, not an independent
    qualification claim. VAL remains VAL and no registry entry is minted.
    """
    from dataclasses import asdict
    from models.rss_vnext.contracts import RSSvNextConfig
    from models.rss_vnext.native_material_training_v1 import bind_native_trs_diagnostic_supervision_v1
    if (type(config) is not RSSvNextConfig or type(inputs.get("review")) is not dict
            or type(expected_review_sha256) is not str or len(expected_review_sha256)!=64
            or digest_json(inputs["review"])!=expected_review_sha256
            or any(inputs.get(k) is None for k in (
                "raw_candidate","structural_binding","expected_structural_binding_sha256"))):
        raise ValueError("FACTORY_NATIVE_TRS_CANDIDATE_INPUT_PIN")
    verified=bind_native_trs_diagnostic_supervision_v1(config,**inputs)
    structural=verified["bound"]
    if structural is None:
        raise ValueError("FACTORY_NATIVE_TRS_STRUCTURAL_REQUIRED")
    identity=structural["identity"]
    report={k:dict(state=v["state"],owner=v["owner"],
                   target_sha256=digest_json(v["target"]))
            for k,v in identity["channels"].items()}
    for name,field in (("axis_body_roles","role_binding"),
                       ("parent_control_frame","parent_control_binding"),
                       ("attachment_response","attachment_response_binding"),
                       ("slr_role","slr_binding"),("slr_instance","instance_binding")):
        row=verified[field]
        report[name]=dict(state="WITHHELD_UNKNOWN" if row is None else "VERIFIED_CANDIDATE_EVIDENCE",
                          binding_sha256=None if row is None else row["binding_sha256"])
    for name in ("semantic_frame","legal_dof","control_absence","socket_faces","open_pin",
                 "physical_release","pixel_footprint_visibility"):
        report[name]=dict(state="WITHHELD_UNKNOWN")
    appearance=verified["appearance_evidence"]
    report["native_material_appearance"]=dict(state="WITHHELD_UNKNOWN")
    report["typed_diffuse"]=dict(state="WITHHELD_UNKNOWN")
    if appearance is not None:
        from .native_trs_appearance_binding_candidate_v1 import verify_native_trs_appearance_binding_candidate_v1
        ev=dict(appearance);raw=ev.pop("raw_candidate")
        actual=verify_native_trs_appearance_binding_candidate_v1(raw,inputs["record"],inputs["payload"],
            policy=config.material_record_policy_v1(),**ev)
        for name,state_key,count_key in (
                ("native_material_appearance","base_color_state","base_samples"),
                ("typed_diffuse","diffuse_state","diffuse_samples")):
            report[name]=dict(state=actual["identity"][state_key],count=actual["identity"][count_key],
                binding_sha256=actual["binding_sha256"],
                verification_route=actual.get("transport_policy","ORIGINAL_MEASUREMENT_REPLAY"))
    profile=dict(schema=NATIVE_TRS_BINDING_SCHEMA_V8,
        objective="native_material_trs_diagnostic_objective_v1",
        source_purpose=identity["source_purpose"],structural_binding_sha256=structural["binding_sha256"],
        review_sha256=expected_review_sha256,config_sha256=digest_json(asdict(config)),
        channels=report,fit_state_ids=list(inputs["fit_state_ids"]),
        holdout_state_ids=list(inputs["holdout_state_ids"]),
        policy=dict(weights=vars(verified["weights"]),seed=inputs.get("seed",0),
                    negative_budget=inputs.get("negative_budget",262144)),
        model_executed=False,teacher_admission=False,training_admission=False,
        registry_entries_issued=False)
    return dict(profile=profile,profile_sha256=digest_json(profile),
        objective_inputs=dict(inputs),teacher_admission=False,training_admission=False)


@torch.no_grad()
def native_factory_mechanical_grid_candidate_v8(source_adapter,*,reference_xyz,reference_joints,axis_config):
    """Native-only mechanical coordinate gauge, independent of optical projection.

    Preserve the source center, camera grid, and all native pivots. Choose the
    smallest power-of-two radius extension that contains every native joint.
    The actor's exact native joints are legitimate AE evidence, NOT available
    to image-conditioned inference. No generated grid or image teacher is
    qualified by this receipt. In-range graphs retain their original bins.
    """
    import math
    from models.rss_vnext.material_canonical_frame_v1 import (
        CanonicalGridAdapterV1,canonical_axis_bins_v1,canonical_axis_unbins_v1)
    if (type(source_adapter) is not CanonicalGridAdapterV1
            or axis_config.coord_min!=-1. or axis_config.coord_max!=1.
            or any(not isinstance(x,torch.Tensor) or x.ndim!=2 or x.shape[-1]!=3
                or not len(x) or x.dtype!=torch.float64 or x.device.type!="cpu"
                or not bool(torch.isfinite(x).all()) for x in (reference_xyz,reference_joints))):
        raise ValueError("FACTORY_NATIVE_MECHANICAL_GRID_DOMAIN")
    # The retained optical evidence must remain exactly valid. A failed
    # surface grid is not repaired by expanding its mechanical counterpart.
    sg=source_adapter.require_support(reference_xyz)
    jg=source_adapter.to_grid(reference_joints)
    maximum=float(jg.abs().max())
    if not math.isfinite(maximum):
        raise ValueError("FACTORY_NATIVE_MECHANICAL_GRID_NONFINITE")
    exponent=max(0,math.ceil(math.log2(max(1.,maximum))))
    expansion=2**exponent
    radius=source_adapter.radius_inf*expansion
    if not math.isfinite(radius):
        raise ValueError("FACTORY_NATIVE_MECHANICAL_GRID_RADIUS_HOLD")
    adapter=source_adapter if expansion==1 else CanonicalGridAdapterV1(
        source_adapter.center.clone(),radius,source_adapter.fill)
    kwargs=dict(coord_min=axis_config.coord_min,coord_max=axis_config.coord_max,
        coord_bins=axis_config.coord_bins)
    bins=canonical_axis_bins_v1(reference_joints,adapter,**kwargs)
    decoded=canonical_axis_unbins_v1(bins,adapter,**kwargs)
    error=(decoded-reference_joints).abs()
    half_bin=radius/source_adapter.fill/(axis_config.coord_bins-1)
    if float(error.max())>half_bin+max(1e-12,half_bin*1e-9):
        raise ValueError("FACTORY_NATIVE_MECHANICAL_GRID_QUANTIZATION_HOLD")
    identity=dict(schema="BUSTED.NativeFactoryMechanicalGridCandidate.v8",
        policy="NATIVE_ONLY_SOURCE_CENTER_DYADIC_MECHANICAL_SUPPORT_V1",
        source_adapter_sha256=source_adapter.sha256(),
        mechanical_adapter_sha256=adapter.sha256(),center=adapter.center.tolist(),
        radius_inf=adapter.radius_inf,fill=adapter.fill,expansion=expansion,
        source_surface_abs_max=float(sg.abs().max()),source_joint_abs_max=maximum,
        outside_source_joint_rows=torch.where((jg.abs()>1.).any(-1))[0].tolist(),
        mechanical_joint_abs_max=float(adapter.to_grid(reference_joints).abs().max()),
        joint_count=len(reference_joints),coord_bins=axis_config.coord_bins,
        quantization_half_bin_bound=half_bin,quantization_max_abs=float(error.max()),
        quantization_max_l2=float(error.norm(dim=-1).max()),
        source_camera_changed=False,native_extent_used=True,
        image_conditioned_qualified=False,teacher_admission=False,training_admission=False)
    return dict(adapter=adapter,bins=bins,identity=identity,binding_sha256=digest_json(identity))


@torch.no_grad()
def prepare_factory_native_trs_invocation_v8(*,config,record,payload,raw_candidate,
        structural_binding,expected_structural_binding_sha256,source_grid_identity,
        expected_source_grid_sha256,fit_state_ids,holdout_state_ids,
        axis_role_evidence=None,axis_role_binding=None,expected_axis_role_binding_sha256=None,
        appearance_measurement_receipt=None,appearance_measurement_samples=None,
        expected_appearance_evidence_sha256=None,appearance_binding=None,
        expected_appearance_binding_sha256=None,retained_appearance_samples=None,slr_role_binding_evidence=None,
        parent_control_binding_evidence=None,attachment_response_binding_evidence=None,
        slr_instance_binding_evidence=None,weights=None,seed=0,negative_budget=262144):
    """Assemble the actual native objective invocation from retained candidate owners.

    CPU only. Explicit source grid and structural evidence pins, no inferred
    anatomy, controls or FSQ labels. State split is caller-selected and
    revalidated by the same objective verifier; no actor split promotion.
    """
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,RigProgramEventV6 as E,RigTokenKindV6 as K,
        AXISRigProgramGrammarV6Product,RigGrammarStateV6,RigSectionV6)
    from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1,canonical_axis_bins_v1
    from models.rss_vnext.native_material_training_v1 import native_trs_diagnostic_review_fields_v1
    from .native_trs_structural_binding_candidate_v1 import verify_native_trs_structural_binding_candidate_v1
    from .native_axis_positive_role_candidate_v1 import verify_native_axis_positive_role_candidate_v1
    config.validate()
    if payload["witness"].vertices.device.type!="cpu":
        raise ValueError("FACTORY_NATIVE_TRS_ASSEMBLY_CPU_REQUIRED")
    bound=verify_native_trs_structural_binding_candidate_v1(raw_candidate,record,payload,
        policy=config.material_record_policy_v1(),identity=structural_binding,
        expected_binding_sha256=expected_structural_binding_sha256)
    grid=source_grid_identity
    if (type(grid) is not dict or digest_json(grid)!=expected_source_grid_sha256
            or grid.get("schema")!="BUSTED.NativeTRSSourceReferenceGridCandidate.v1"
            or grid.get("binder_sha256")!=record.candidate_sha256
            or grid.get("source_candidate_sha256")!=record.source_candidate_sha256
            or grid.get("grid_authority")!="PINNED_RENDERER_PROJECTION_ONLY"
            or any(grid.get(k) is not False for k in ("actor_native_extent_used",
                "iris_grid_qualified","trellis_grid_qualified","teacher_admission","training_admission"))):
        raise ValueError("FACTORY_NATIVE_TRS_SOURCE_GRID_PIN")
    adapter=CanonicalGridAdapterV1(torch.tensor(grid["grid_center"],dtype=torch.float64),
        grid["grid_radius_inf"],grid["grid_fill"])
    if adapter.sha256()!=grid.get("source_reference_adapter_sha256"):
        raise ValueError("FACTORY_NATIVE_TRS_SOURCE_GRID_ADAPTER_DRIFT")
    roles=[-1]*len(record.parents)
    if any(x is not None for x in (axis_role_evidence,axis_role_binding,expected_axis_role_binding_sha256)):
        role=verify_native_axis_positive_role_candidate_v1(raw_candidate,record,
            structural_binding=structural_binding,expected_structural_binding_sha256=expected_structural_binding_sha256,
            evidence=axis_role_evidence,identity=axis_role_binding,
            expected_binding_sha256=expected_axis_role_binding_sha256)
        roles=role["role_ids"].tolist()
    cfg=config.axis_config();n=len(roles);tokens=config.skin_tokens_per_joint
    if (n>cfg.max_pointer_entities or n*(2+tokens)+8>cfg.max_sequence_length
            or any(p>=i or p<-1 for i,p in enumerate(record.parents))):
        raise ValueError("FACTORY_NATIVE_TRS_AXIS_CAPACITY_OR_ORDER_HOLD")
    t=bound["reference_targets"]
    mechanical=native_factory_mechanical_grid_candidate_v8(adapter,
        reference_xyz=t["reference_xyz"],reference_joints=t["reference_joints"],axis_config=cfg)
    adapter=mechanical["adapter"]
    bins=mechanical["bins"]
    events=[E(K.BOS)]
    events.extend(E(K.JOINT,pointer_a=p,pointer_b=r,coord_indices=tuple(x))
        for p,r,x in zip(record.parents,roles,bins.tolist()))
    events.append(E(K.FRAMES_START))
    events.extend(E(K.FRAME,pointer_a=i) for i in range(n))
    events.extend(E(k) for k in (K.CONTROLS_START,K.CHAINS_START,K.CONSTRAINTS_START,K.ANCHORS_START,K.SKIN_START))
    events.extend(E(K.SKIN_CODE,skin_code_id=0) for _ in range(n*tokens))
    events.append(E(K.EOS))
    state=RigGrammarStateV6()
    for e in events:
        state=AXISRigProgramGrammarV6Product.advance(state,e.kind,tokens_per_joint=tokens)
    if state.section!=RigSectionV6.DONE:
        raise ValueError("FACTORY_NATIVE_TRS_AXIS_GRAMMAR_HOLD")
    sequence=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    sequence.validate(cfg)
    ev=dict(axis_role_evidence=axis_role_evidence,axis_role_binding=axis_role_binding,
        expected_axis_role_binding_sha256=expected_axis_role_binding_sha256,
        appearance_measurement_receipt=appearance_measurement_receipt,
        appearance_measurement_samples=appearance_measurement_samples,
        expected_appearance_evidence_sha256=expected_appearance_evidence_sha256,
        appearance_binding=appearance_binding,expected_appearance_binding_sha256=expected_appearance_binding_sha256,
        retained_appearance_samples=retained_appearance_samples,slr_role_binding_evidence=slr_role_binding_evidence,
        parent_control_binding_evidence=parent_control_binding_evidence,
        attachment_response_binding_evidence=attachment_response_binding_evidence,
        slr_instance_binding_evidence=slr_instance_binding_evidence)
    pin=lambda row: None if row is None else row["expected_binding_sha256"]
    review=native_trs_diagnostic_review_fields_v1(record=record,payload=payload,sequence=sequence,
        adapter=adapter,fit_state_ids=fit_state_ids,holdout_state_ids=holdout_state_ids,
        actor_domain_sha256=bound["actor_domain"]["domain_sha256"],
        structural_binding_sha256=expected_structural_binding_sha256,
        axis_role_binding_sha256=expected_axis_role_binding_sha256,
        appearance_binding_sha256=expected_appearance_binding_sha256,
        slr_role_binding_sha256=pin(slr_role_binding_evidence),
        parent_control_binding_sha256=pin(parent_control_binding_evidence),
        attachment_response_binding_sha256=pin(attachment_response_binding_evidence),
        slr_instance_binding_sha256=pin(slr_instance_binding_evidence))
    result=bind_factory_native_trs_candidate_v8(config=config,expected_review_sha256=digest_json(review),
        record=record,payload=payload,raw_candidate=raw_candidate,structural_binding=structural_binding,
        expected_structural_binding_sha256=expected_structural_binding_sha256,sequence=sequence,adapter=adapter,
        review=review,fit_state_ids=fit_state_ids,holdout_state_ids=holdout_state_ids,
        weights=weights,seed=seed,negative_budget=negative_budget,**ev)
    # Source grid receipt is an additional assembly provenance pin, not a
    # generated-grid qualification or new independent review.
    result["profile"]["source_grid_binding_sha256"]=expected_source_grid_sha256
    # Keep successful legacy in-range profiles byte-identical. A distinct
    # mechanical gauge is explicit and must travel with the new invocation.
    if mechanical["identity"]["expansion"]!=1:
        result["profile"]["mechanical_grid_binding"]=mechanical["identity"]
        result["profile"]["mechanical_grid_binding_sha256"]=mechanical["binding_sha256"]
    result["profile"]["sequence_policy"]="NATIVE_GRAPH_POSITIVE_ROLES_UNKNOWN_FRAME_AND_FSQ_V1"
    result["profile_sha256"]=digest_json(result["profile"])
    return result


@torch.no_grad()
def prepare_factory_projected_native_trs_candidate_v8(*,config,source_invocation,
        projection_review_bytes,expected_projection_review_byte_sha256):
    """Reverify original F16, then jointly prepare projected action targets.

    This is a second candidate ABI, not a substitute original binder. The
    neural objective does not consume this ABI until its own gate is added.
    Source material/appearance/SLR witnesses and face addresses remain pinned.
    """
    import numpy as np
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,RigProgramEventV6 as E,RigTokenKindV6 as K,
        AXISRigProgramGrammarV6Product,RigGrammarStateV6,RigSectionV6)
    from models.rss_vnext.native_material_training_v1 import bind_native_trs_diagnostic_supervision_v1
    from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
    from .native_learned_mechanics_projection_v1 import (
        prepare_native_learned_mechanics_projection_v1,project_verified_action_channels_v1)
    from .native_reference_render_plan_v1 import array_digest_v1
    inputs=source_invocation["objective_inputs"]
    source_profile=source_invocation["profile"]
    if digest_json(source_profile)!=source_invocation["profile_sha256"]:
        raise ValueError("FACTORY_PROJECTED_SOURCE_PROFILE_PIN")
    if source_profile.get("review_sha256")!=digest_json(inputs["review"]):
        raise ValueError("FACTORY_PROJECTED_SOURCE_REVIEW_PIN")
    v=bind_native_trs_diagnostic_supervision_v1(config,**inputs)
    if v["bound"] is None or v["w"].vertices.device.type!="cpu":
        raise ValueError("FACTORY_PROJECTED_SOURCE_REQUIRED")
    rec=inputs["record"];j=len(rec.parents)
    if v["role_binding"] is None:
        raise ValueError("FACTORY_PROJECTED_REFERENCE_EVIDENCE_REQUIRED")
    # Optional evidence is absent, not a negative control/attachment label.
    # The source profile binds its presence; supplied evidence still passes
    # the exact source verifier above before any positive addresses are used.
    roles=v["role_binding"]
    ctrl=None if v["parent_control_binding"] is None else inputs["parent_control_binding_evidence"]["arrays"]
    at=None if v["attachment_response_binding"] is None else inputs["attachment_response_binding_evidence"]
    refs=set(np.flatnonzero(roles["role_known"]).tolist())
    if ctrl is not None:
        refs.update(np.flatnonzero(ctrl["control_candidate_mask"]).tolist())
    if at is not None:
        for row in at["identity"]["pair_rows"]:
            if row["held_carrier_action"] is not None:refs.add(row["held_carrier_action"])
            for endpoint in row["endpoint_skin_mass"]:
                refs.update(k for k,w in endpoint if w>0)
        refs.update(row["action"] for row in at["identity"]["control_trials"])
    proj=prepare_native_learned_mechanics_projection_v1(inputs["raw_candidate"],rec,
        review_bytes=projection_review_bytes,expected_review_byte_sha256=expected_projection_review_byte_sha256,
        protected_action_rows=sorted(refs))
    p=proj["arrays"];keep=p["learned_to_source"];n=len(keep)
    channels=project_verified_action_channels_v1(proj,role_ids=roles["role_ids"],
        role_known=roles["role_known"],parent_control_arrays=ctrl,
        attachment_arrays={} if at is None else at["arrays"])
    # Use the optical source grid if the former mechanical expansion was
    # only needed for the now-rebased pivots. Never shrink the optical grid.
    from models.rss_vnext.material_canonical_frame_v1 import CanonicalGridAdapterV1
    source_adapter=inputs["adapter"]
    old_grid=source_profile.get("mechanical_grid_binding")
    if old_grid is not None:
        if digest_json(old_grid)!=source_profile.get("mechanical_grid_binding_sha256"):
            raise ValueError("FACTORY_PROJECTED_OLD_GRID_PIN")
        source_adapter=CanonicalGridAdapterV1(source_adapter.center.clone(),
            source_adapter.radius_inf/old_grid["expansion"],source_adapter.fill)
        if source_adapter.sha256()!=old_grid["source_adapter_sha256"]:
            raise ValueError("FACTORY_PROJECTED_OPTICAL_GRID_DRIFT")
    t=dict(v["targets"]);device=v["w"].vertices.device
    tt=lambda a:torch.from_numpy(np.array(a,copy=True)).to(device)
    t["parents"]=tuple(p["parents"].tolist());t["node_ids"]=tuple(p["node_ids"].tolist())
    t["reference_joints"]=tt(p["reference_joints"]);t["bind_parameters"]=tt(p["bind_parameters"])
    t["skin"]=t["skin"][:,keep].contiguous()
    ri=rec.reference_state_index
    t["reference_pose"]={**t["reference_pose"],**{k:tt(p[k][ri]) for k in ("translation","rotation6d","logscale")}}
    gt=v["gt"][:,keep].contiguous()
    if not torch.equal(gt,t["skin"].to(gt)) or not torch.equal(gt.sum(-1),v["gt"].sum(-1)):
        # Column deletion can change floating summation order, but never
        # change an actual weight. Accept only roundoff in the sum.
        if not torch.equal(gt,t["skin"].to(gt)) or not torch.allclose(gt.sum(-1),v["gt"].sum(-1),atol=1e-6,rtol=0):
            raise ValueError("FACTORY_PROJECTED_SKIN_DRIFT")
    cfg=config.axis_config();tokens=config.skin_tokens_per_joint
    mechanical=native_factory_mechanical_grid_candidate_v8(source_adapter,
        reference_xyz=t["reference_xyz"],reference_joints=t["reference_joints"],axis_config=cfg)
    if n>cfg.max_pointer_entities or n*(2+tokens)+8>cfg.max_sequence_length:
        raise ValueError("FACTORY_PROJECTED_AXIS_CAPACITY_HOLD")
    events=[E(K.BOS)]
    events.extend(E(K.JOINT,pointer_a=int(h),pointer_b=int(r),coord_indices=tuple(x))
        for h,r,x in zip(p["parents"],channels["role_ids"],mechanical["bins"].tolist()))
    events.append(E(K.FRAMES_START))
    events.extend(E(K.FRAME,pointer_a=i) for i in range(n))
    events.extend(E(k) for k in (K.CONTROLS_START,K.CHAINS_START,K.CONSTRAINTS_START,K.ANCHORS_START,K.SKIN_START))
    events.extend(E(K.SKIN_CODE,skin_code_id=0) for _ in range(n*tokens));events.append(E(K.EOS))
    state=RigGrammarStateV6()
    for e in events:state=AXISRigProgramGrammarV6Product.advance(state,e.kind,tokens_per_joint=tokens)
    if state.section!=RigSectionV6.DONE:raise ValueError("FACTORY_PROJECTED_GRAMMAR_HOLD")
    sequence=AXISSequenceV6.from_events(events,device=device);sequence.validate(cfg)
    identity=dict(schema="BUSTED.FactoryProjectedNativeTRSCandidate.v8",
        source_profile_sha256=source_invocation["profile_sha256"],
        projection_sha256=proj["binding_sha256"],
        source_structural_sha256=v["bound"]["binding_sha256"],
        sequence_sha256=axis_sequence_digest_v1(sequence),
        mechanical_grid_sha256=mechanical["binding_sha256"],
        skin_sha256=array_digest_v1(gt.numpy()),
        reference_joints_sha256=array_digest_v1(t["reference_joints"].numpy()),
        source_face_address_unchanged=True,source_appearance_and_slr_unchanged=True,
        root_reference_gauge_retained=True,root_control_learning_qualified=False,
        attachment_world_trials_transported=False,
        objective_consumes_projection=False,teacher_admission=False,training_admission=False)
    return dict(identity=identity,binding_sha256=digest_json(identity),projection=proj,
        targets=t,skin=gt,sequence=sequence,adapter=mechanical["adapter"],
        mechanical_grid=mechanical["identity"],channels=channels,
        source_verified=v,teacher_admission=False,training_admission=False)


def prepare_factory_axis3_review_candidate_v8(*,config,bound,actor,ledger_bytes,
        expected_ledger_sha256,split_native_nodes=(),reviewed_body_updates=()):
    """Transport explicit review into the actual projected source AXIS owner.

    The externally pinned ledger is a candidate review, NOT a registry or
    teacher receipt. Never replace the immutable projected binding. The
    caller must have passed the existing projected runtime replay court.
    A structural path is deterministic; only reviewed PART and morphology
    decisions become proposals. Review updates are loss-side candidates.
    """
    import csv,io
    from collections import Counter
    from dataclasses import fields,replace
    from hashlib import sha256
    from models.axis.rig_program_model_v6 import (
        AXISSequenceV6,RigProgramEventV6 as E,RigTokenKindV6 as K,
        AXISRigProgramGrammarV6Product,RigGrammarStateV6,RigSectionV6)
    from models.rss_vnext.attachment_face_correspondence_v1 import axis_sequence_digest_v1
    from models.rss_vnext.skeleton_topological_chains_v1 import skeleton_topological_chains_v1
    from models.rss_vnext.axis_mechanical_chain_partition_v1 import decode_axis_joint_chain_partition_v1
    from models.rss_vnext.axis_mechanical_part_graph_v1 import (
        candidate_axis_part_pointer_choices_v1,decode_axis_mechanical_part_graph_v1,
        declared_joint_part_ids_v1)
    from models.rss_vnext.axis_dynamic_body_role_grammar_v2 import source_body_path_mask_v2
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8,BODY_V2,ROLE_NAMES_V2
    from models.rss_vnext.native_semantic_standardization_v8 import (
        ROLE_REGION,NativeJointMorphologyTargetsV8)
    def need(ok,why):
        if not ok:raise ValueError("FACTORY_AXIS3_REVIEW_"+why)
    def is_sha(s):
        return type(s) is str and len(s)==64 and all(c in "0123456789abcdef" for c in s)
    need(type(ledger_bytes) is bytes and is_sha(expected_ledger_sha256)
         and sha256(ledger_bytes).hexdigest()==expected_ledger_sha256,"LEDGER_PIN")
    seq=bound["sequence"];t=bound["targets"];cfg=config.axis_config()
    need(type(seq) is AXISSequenceV6 and seq.kind_ids.shape[0]==1
         and bool(seq.attention_mask.all()) and
         axis_sequence_digest_v1(seq)==bound["identity"]["sequence_sha256"],"SOURCE_SEQUENCE")
    seq.validate(cfg)
    parents=tuple(t["parents"]);nodes=tuple(t["node_ids"]);j=len(nodes)
    need(len(parents)==j and len(set(nodes))==j and all(type(n) is int for n in nodes),"NATIVE_ORDER")
    rows=[x for x in csv.DictReader(io.StringIO(ledger_bytes.decode("utf-8"))) if x["actor"]==actor]
    rows.sort(key=lambda x:int(x["projected_joint"]))
    need(len(rows)==j and [int(x["projected_joint"]) for x in rows]==list(range(j))
         and tuple(int(x["native_node_id"]) for x in rows)==nodes
         and tuple(int(x["parent"]) for x in rows)==parents,"REVIEW_NATIVE_ADDRESS")
    device=seq.kind_ids.device
    kinds=seq.kind_ids[0];jp=kinds==int(K.JOINT)
    role_ids=seq.pointer_b[0,jp]
    need(tuple(seq.pointer_a[0,jp].tolist())==parents and
         role_ids.tolist()==[ROLE_NAMES_V2.index(x["a19"]) if x["a19"] else -1 for x in rows],
         "SOURCE_PARENT_ROLE_DRIFT")
    need(not bool((kinds==int(K.CHAIN)).any()),"SOURCE_ALREADY_HAS_CHAINS")
    original=skeleton_topological_chains_v1(parents,allow_forest=cfg.allow_deform_forest)
    paths=list(original.paths)
    need(len(set(split_native_nodes))==len(split_native_nodes),"DUPLICATE_SPLIT")
    for node in split_native_nodes:
        need(node in nodes,"SPLIT_NODE")
        idx=nodes.index(node);match=[i for i,p in enumerate(paths) if idx in p[1:-1]]
        need(len(match)==1,"SPLIT_NOT_UNIQUE_INTERIOR")
        i=match[0];p=paths[i];k=p.index(idx);paths[i:i+1]=[p[:k+1],p[k:]]
    edge=lambda ps:Counter((a,b) for p in ps for a,b in zip(p,p[1:]))
    need(edge(paths)==Counter((p,i) for i,p in enumerate(parents) if p>=0),"EDGE_COVER")
    reviewed_parts=[int(x["declared_part_candidate"]) for x in rows]
    need(all(x>=-1 for x in reviewed_parts),"PART_DOMAIN")
    chains=[]
    for p in paths:
        explicit={reviewed_parts[i] for i in p if reviewed_parts[i]>=0}
        need(len(explicit)<=1,"PART_PATH_CONFLICT")
        part=next(iter(explicit)) if explicit else -1
        allowed=candidate_axis_part_pointer_choices_v1(parents=parents,
            existing_chains=chains,start_joint=p[0],end_joint=p[-1])
        need(part in allowed,"PART_CAUSAL_ADDRESS")
        chains.append((p[0],p[-1],part))
    positions=torch.where(kinds==int(K.CONSTRAINTS_START))[0]
    need(positions.numel()==1,"CHAIN_SECTION")
    pos=int(positions.item())
    inserted=AXISSequenceV6.from_events([E(K.CHAIN,pointer_a=a,pointer_b=b,pointer_c=c)
        for a,b,c in chains],device=device)
    values={}
    for f in fields(seq):
        old=getattr(seq,f.name);new=getattr(inserted,f.name).to(old)
        values[f.name]=torch.cat((old[:,:pos],new,old[:,pos:]),dim=1)
    candidate=replace(seq,**values);candidate.validate(cfg)
    state=RigGrammarStateV6()
    for k in candidate.kind_ids[0].tolist():
        state=AXISRigProgramGrammarV6Product.advance(state,K(k),
            tokens_per_joint=config.skin_tokens_per_joint)
    need(state.section==RigSectionV6.DONE,"GRAMMAR")
    partition=decode_axis_joint_chain_partition_v1(candidate)
    graph=decode_axis_mechanical_part_graph_v1(candidate)
    declared=declared_joint_part_ids_v1(graph)
    need(partition.parent_joint_indices==parents and partition.causal_chain_paths==tuple(paths)
         and declared.tolist()==reviewed_parts,"OWNER_PART_DRIFT")
    labels=torch.tensor([[LABELS_V8.index(x["morphology_candidate"])
        if x["morphology_candidate"] else -1 for x in rows]],device=device,dtype=torch.long)
    delta=[];seen=set()
    for node,category,evidence_sha in reviewed_body_updates:
        need(node in nodes and node not in seen and category in BODY_V2 and is_sha(evidence_sha),"DELTA_DOMAIN")
        i=nodes.index(node);need(int(labels[0,i])==-1 and int(declared[i])==-1,"DELTA_NOT_UNKNOWN")
        labels[0,i]=LABELS_V8.index(category);seen.add(node);delta.append((node,category,evidence_sha))
    known=labels>=0;aux=labels>=len(BODY_V2)
    anchors=role_ids>=0
    need(torch.equal(labels[0,anchors],labels.new_tensor(ROLE_REGION)[role_ids[anchors]])
         and torch.equal(aux[0],declared>=0),"MORPHOLOGY_PART_ROLE")
    if config.humanoid_body_template_parents:
        body=source_body_path_mask_v2(joint_parents=seq.pointer_a[0,jp],
            joint_roles=role_ids,role_parents=config.humanoid_body_template_parents,
            allow_forest=cfg.allow_deform_forest)
        need(not bool((aux[0]&body).any()),"BODY_AUX_CONFLICT")
    for part in range(graph.declared_part_count):
        mask=declared==part
        need(bool(mask.any()) and labels[0,mask].unique().numel()==1,"PART_CATEGORY_CONFLICT")
    review_sha=digest_json(dict(ledger_sha256=expected_ledger_sha256,actor=actor,
        split_native_nodes=list(split_native_nodes),reviewed_body_updates=delta))
    morphology=NativeJointMorphologyTargetsV8(labels,known,review_sha)
    return dict(sequence=candidate,morphology_targets=morphology,part_graph=graph,
        declared_joint_part_ids=declared,auxiliary_labels=torch.where(aux,labels,-1),
        auxiliary_mask=aux,source_binding_sha256=bound["binding_sha256"],
        candidate_sequence_sha256=axis_sequence_digest_v1(candidate),
        review_sha256=review_sha,source_teacher_is_loss_only=True,
        candidate_only=True,teacher_admission=False,training_admission=False)
