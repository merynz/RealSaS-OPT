"""Stage A/B objective preflight, reusing the native model owners.

This is not a new optimizer or data scheduler. Only independently admitted
same-actor source batches and verified ancestry are accepted. The profile
pins current task state and exact invocation, not arbitrary caller claims.
No teacher registry is written and no backward/update is run.
"""
from collections.abc import Mapping
import torch
from .native_factory_actor_v1 import bind_factory_reference_batches_v1
from .native_factory_conditional_v8 import _match,_sha
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
from models.rss_vnext.realsas_single_reference_stage_a_v1 import (
    NativeSingleReferenceCanonicalizerV1,scheduler_identity_v1,
)
from models.rss_vnext.realsas_native_stage_b_reference_v1 import NativeStageBReferenceV1
from models.rss_vnext.realsas_native_stage_b_trainer_v1 import native_stage_b_objective_v1

SCHEMA="BUSTED.FactoryReferenceObjectiveProfile.v8"


def _task_pin(modules):
    # Preflight only, not per optimizer update. Hash actual current task
    # bytes; frozen non-task graph still belongs to existing ancestry court.
    rows={}
    for name,module in modules:
        for key,t in module.state_dict().items():
            k=name+"."+key
            if k in rows:raise ValueError("FACTORY_AB_DUPLICATE_TASK_STATE")
            rows[k]=tensor_sha256_v1(t)
    if not rows:raise ValueError("FACTORY_AB_EMPTY_TASK_STATE")
    return digest_json(rows)


def bind_factory_stageab_objective_v8(*,model,manifest,registry,source_asset_sha256,
        reference_program_sha256,stage,batch,scheduler,inputs,render_plan=None):
    if not isinstance(inputs,Mapping) or stage not in ("STAGE_A","STAGE_B"):
        raise ValueError("FACTORY_AB_OBJECTIVE_DOMAIN")
    if stage=="STAGE_A":
        if type(model) is not NativeSingleReferenceCanonicalizerV1 or not {"timesteps","noise"}<=set(inputs) or set(inputs)-{"timesteps","noise","drop_image"}:
            raise ValueError("FACTORY_AB_A_DOMAIN")
        bind_factory_reference_batches_v1(manifest=manifest,registry=registry,
            source_asset_sha256=source_asset_sha256,reference_program_sha256=reference_program_sha256,
            stage_a=batch,render_plan=render_plan)
        key=batch.source_render_qualification_key;row=registry[key]
        ancestor=getattr(model,"_verified_native_stage_a_ancestor_sha256",None)
        schedule=scheduler_identity_v1(scheduler)
        if (not _sha(ancestor) or row.get("stage_a_pretrained_graph_sha256")!=ancestor
                or getattr(model,"_verified_native_training_scheduler_sha256",None)!=schedule):
            raise ValueError("FACTORY_AB_A_ANCESTRY_HOLD")
        if any(x is not None and (not isinstance(x,torch.Tensor) or x.requires_grad)
               for x in inputs.values()):
            raise ValueError("FACTORY_AB_A_INVOCATION_DOMAIN")
        policy={k:None if x is None else tensor_sha256_v1(x) for k,x in inputs.items()}
        task=_task_pin(model.task_modules());level=None
    else:
        if type(model) is not NativeStageBReferenceV1 or set(inputs)!={"seed"} or type(inputs["seed"]) is not int or not 0<=inputs["seed"]<2**63:
            raise ValueError("FACTORY_AB_B_DOMAIN")
        bound=bind_factory_reference_batches_v1(manifest=manifest,registry=registry,
            source_asset_sha256=source_asset_sha256,reference_program_sha256=reference_program_sha256,
            stage_b=(batch,),render_plan=render_plan)
        key=batch.key;row=registry[key];level=row["semantic_level"]
        if bound["stage_b_by_level"].get(level) is not batch:raise ValueError("FACTORY_AB_B_LEVEL_DRIFT")
        ancestor=model.ancestor_sha256
        s=scheduler.config
        if (not _sha(ancestor) or s.num_train_timesteps!=1000 or s.beta_schedule!="linear"
                or abs(s.beta_start-.00085)>1e-9 or abs(s.beta_end-.012)>1e-9
                or s.prediction_type not in ("epsilon","v_prediction")):
            raise ValueError("FACTORY_AB_B_ANCESTRY_OR_SCHEDULER_HOLD")
        schedule=scheduler_identity_v1(scheduler)
        task=_task_pin((("unet",model.pipeline.unet),));policy=dict(inputs)
    # Both native tasks must have their actual verified graph ancestry
    # independently bound, even if a render row is valid by itself.
    if stage=="STAGE_B":
        _match(row,dict(stage_b_pretrained_graph_sha256=ancestor),
            "FACTORY_AB_B_GRAPH_ANCESTRY_HOLD")
    profile=dict(schema=SCHEMA,stage=stage,dataset_manifest_sha256=manifest,
        source_asset_sha256=source_asset_sha256,reference_program_sha256=reference_program_sha256,
        source_qualification_key=key,source_registry_row_sha256=digest_json(row),
        pretrained_ancestor_sha256=ancestor,current_task_state_sha256=task,
        scheduler_sha256=schedule,semantic_level=level,invocation=policy,
        source_only_batch=True)
    return profile


def execute_factory_stageab_objective_v8(*,model,manifest,registry,source_asset_sha256,
        reference_program_sha256,stage,batch,scheduler,inputs,render_plan=None):
    profile=bind_factory_stageab_objective_v8(model=model,manifest=manifest,registry=registry,
        source_asset_sha256=source_asset_sha256,reference_program_sha256=reference_program_sha256,
        stage=stage,batch=batch,scheduler=scheduler,inputs=inputs,render_plan=render_plan)
    pin=digest_json(profile)
    _match(registry.get(profile["source_qualification_key"]+":factory_objective:"+stage),
        dict(schema=SCHEMA,profile_sha256=pin,dataset_manifest_sha256=manifest,
            independent_objective_input_review=True),"FACTORY_AB_EXTERNAL_PROFILE_HOLD")
    if stage=="STAGE_A":
        loss=model.objective(batch,scheduler=scheduler,**inputs)
    else:
        dev=next(model.pipeline.unet.parameters()).device
        generator=torch.Generator(device=dev).manual_seed(inputs["seed"])
        loss=native_stage_b_objective_v1(model,batch,scheduler=scheduler,
            level=profile["semantic_level"],generator=generator)
    if not isinstance(loss,torch.Tensor) or loss.ndim!=0 or not bool(torch.isfinite(loss)):
        raise ValueError("FACTORY_AB_NONFINITE_LOSS")
    return dict(loss=loss),dict(profile_sha256=pin,stage=stage,
        objective_executed=True,loss_finite=True,optimizer_started=False,
        backward_executed=False,gradient_qualified=False,training_admission=False)
