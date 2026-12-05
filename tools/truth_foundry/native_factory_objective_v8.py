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
    record_proposal_binding_fields_v1,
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
        parent_base,parent_teacher_channels=bind_conditional_native_v8(model=model,base=base,channels=channels)
        kw={k:v for k,v in parent_base.items() if k!="auxiliary_joint_owner_fields"}
        if stage==TOKEN_STAGE:
            if inputs:raise ValueError("FACTORY_OBJECTIVE_TOKEN_INPUT_FIELDS")
            stage_fields=material_stationary_fields_v1(model,kw["teacher"],kw["sequence"],manifest,
                canonical=kw["canonical"],canonical_axis=kw["canonical_axis"],registry=registry)
            _match(registry.get(key+":material_stationary_fsq"),stage_fields,"FACTORY_OBJECTIVE_STATIONARY_HOLD")
            parents["stationary_fsq"]=digest_json(stage_fields);stage_policy={}
        else:
            common={"state","proposal","observation_grid_target"}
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
            state=kw["state"]
            if (not isinstance(state,RSSvNextSceneState) or state.observed_rgba.ndim!=5
                    or state.observed_rgba.shape[:3]!=(1,1,4) or state.camera_features is not None
                    or state.generated_view_count!=6):
                raise ValueError("FACTORY_OBJECTIVE_SINGLE_ORIGINAL_CONDITION_REQUIRED")
            flow=material_flow_fields_v1(model,kw["teacher"],kw["state"],manifest,proposal=kw["proposal"],
                sequence=kw["sequence"],canonical=kw["canonical"],canonical_axis=kw["canonical_axis"],
                observation_grid_target=kw["observation_grid_target"],registry=registry)
            _match(registry.get(key+":material_flow"),flow,"FACTORY_OBJECTIVE_FLOW_HOLD")
            proposal=record_proposal_binding_fields_v1(kw["state"],kw["proposal"])
            _match(registry.get(key+":record_proposal"),dict(**proposal,upstream_execution_qualified=True,
                dataset_manifest_sha256=manifest,source_qualification_key=key),"FACTORY_OBJECTIVE_PROPOSAL_HOLD")
            parents.update(flow=digest_json(flow),proposal=digest_json(proposal))
            stage_fields=flow;stage_policy={}
            if stage==FLOW_STAGE:
                stage_policy["seed"]=flow_seed
                kw["generator"]=torch.Generator(device=state.scene_triplanes.device).manual_seed(flow_seed)
            if stage==OBSERVATION_POSE_STAGE:
                from models.rss_vnext.material_observation_pose_v1 import material_observation_pose_fields_v1,generated_observation_pose_fields_v1
                stage_fields=material_observation_pose_fields_v1(model,kw["teacher"],kw["state"],manifest,
                    sequence=kw["sequence"],canonical=kw["canonical"],canonical_axis=kw["canonical_axis"],
                    observation_grid_target=kw["observation_grid_target"],proposal=kw["proposal"],
                    targets=kw["targets"],registry=registry)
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
    profile=dict(schema=SCHEMA,stage=stage,objective=OBJECTIVES[stage],
        dataset_manifest_sha256=manifest,source_qualification_key=key,
        factory_actor_candidate_sha256=candidate["candidate_sha256"],
        native_teacher_sha256=kw["teacher"].receipt_sha256(),
        stage_source_fields_sha256=digest_json(stage_fields),checkpoint_dependent_parents=parents,
        native_channels=channel_report,parent_teacher_channels=parent_teacher_channels,stage_policy=stage_policy,
        source_targets_loss_only_for_generated_stages=True)
    return kw,profile


def execute_factory_objective_v8(*,model,candidate,manifest,registry,stage,inputs=None,
        channels=None,slr_subset_budgets=None):
    """Invoke the actual model objective; no optimizer/backward/approval.

    The external F16 row must pin the prepared profile. A successful return
    measures loss presence and finiteness, not gradient reachability, quality,
    production admission or a completed training step. Existing objective
    errors propagate; they cannot be converted into silent optional skips.
    """
    kw,profile=bind_factory_objective_v8(model=model,candidate=candidate,manifest=manifest,
        registry=registry,stage=stage,inputs=inputs,channels=channels,slr_subset_budgets=slr_subset_budgets)
    pin=digest_json(profile)
    _match(registry.get(profile["source_qualification_key"]+":factory_objective:"+stage),
        dict(schema=SCHEMA,profile_sha256=pin,dataset_manifest_sha256=manifest,
             independent_objective_input_review=True),"FACTORY_OBJECTIVE_EXTERNAL_PROFILE_HOLD")
    result=getattr(model,OBJECTIVES[stage])(**kw)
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
    return result,dict(profile_sha256=pin,stage=stage,actual_terms=sorted(terms),
        loss_finite=True,objective_executed=True,optimizer_started=False,backward_executed=False,
        gradient_qualified=False,training_admission=False,teacher_registry_written=False)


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
