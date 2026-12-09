"""F16 A/B execution schedule over the EXISTING native diffusion optimizers.

Source authorization is stationary, task weights are not. Review the ordered
source addresses, initial task bytes, optimizer policy and RNG recipe once.
Every update replays its source/render court before calling the real trainer.
No external review of every newly learned parameter tensor, no new optimizer,
no generated image as teacher, no corpus construction or self-admission.
"""
from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.realsas_single_reference_stage_a_trainer_v1 import NativeStageAOptimizerV1
from models.rss_vnext.realsas_native_stage_b_trainer_v1 import NativeStageBOptimizerV1
from models.rss_vnext.realsas_single_reference_stage_a_v1 import scheduler_identity_v1
from .native_factory_stageab_objective_v8 import _task_pin
from .native_factory_actor_v1 import bind_factory_reference_batches_v1
from .native_factory_training_session_v8 import _file_sha,_pin

SCHEMA="BUSTED.FactoryReferenceTrainingPlan.v8.1"
RESUME="BUSTED.FactoryReferenceTrainingResume.v8.1"
EXPORT="BUSTED.FactoryReferenceTaskExport.v8.1"


@dataclass(frozen=True)
class ReferenceTrainingSourceV8:
    key:str
    asset_sha256:str
    family:str
    reference_program_sha256:str
    row_sha256:str
    render_plan_sha256:str|None=None

    def fields(self,stage):
        if (type(self.key) is not str or not self.key.strip()
            or type(self.family) is not str or not self.family.strip()
            or not all(_pin(v) for v in (self.asset_sha256,self.reference_program_sha256,self.row_sha256))
            or (stage=="STAGE_B" and not _pin(self.render_plan_sha256))
            or (self.render_plan_sha256 is not None and not _pin(self.render_plan_sha256))):
            raise ValueError("FACTORY_AB_SCHEDULE_SOURCE_DOMAIN")
        return dict(key=self.key,asset_sha256=self.asset_sha256,family=self.family,
            reference_program_sha256=self.reference_program_sha256,row_sha256=self.row_sha256,
            render_plan_sha256=self.render_plan_sha256)


@dataclass(frozen=True)
class ReferenceTrainingPlanV8:
    stage:str
    manifest_sha256:str
    initial_task_state_sha256:str
    trainer_policy_sha256:str
    source_registry_sha256:str
    scheduler_sha256:str
    parent_checkpoint_sha256:str
    actors_per_step:int
    sources:tuple[ReferenceTrainingSourceV8,...]
    reference_gate_prefit_sha256:str|None=None
    reference_pose_policy:str="SOURCE_ARBITRARY_POSE_TO_CANONICAL_A_POSE_V1"
    canonical_input_policy:str="STDGEN_HEIGHT_FIT_WHITE_SQUARE_BILINEAR_CENTER_CROP_V1"

    def identity(self):
        if (self.stage not in ("STAGE_A","STAGE_B")
            or not all(_pin(v) for v in (self.manifest_sha256,self.initial_task_state_sha256,
                self.trainer_policy_sha256,self.source_registry_sha256,self.scheduler_sha256,
                self.parent_checkpoint_sha256))
            or type(self.actors_per_step) is not int or not 1<=self.actors_per_step<=32
            or (self.stage=="STAGE_A" and self.actors_per_step!=1)
            or type(self.sources) is not tuple or not self.sources
            or len(self.sources)%self.actors_per_step
            or any(type(s) is not ReferenceTrainingSourceV8 for s in self.sources)):
            raise ValueError("FACTORY_AB_SCHEDULE_DOMAIN")
        from models.rss_vnext.reference_pose_policy_v8 import reference_pose_policy_fields_v8
        from models.rss_vnext.reference_framing_policy_v8 import reference_framing_fields_v8
        result=dict(schema=SCHEMA,stage=self.stage,manifest_sha256=self.manifest_sha256,
            **reference_framing_fields_v8(self.canonical_input_policy),
            **reference_pose_policy_fields_v8(self.reference_pose_policy),
            initial_task_state_sha256=self.initial_task_state_sha256,
            trainer_policy_sha256=self.trainer_policy_sha256,source_registry_sha256=self.source_registry_sha256,
            scheduler_sha256=self.scheduler_sha256,parent_checkpoint_sha256=self.parent_checkpoint_sha256,
            actors_per_step=self.actors_per_step,steps=len(self.sources)//self.actors_per_step,
            source_schedule_sha256=digest_json([s.fields(self.stage) for s in self.sources]))
        if self.reference_gate_prefit_sha256 is not None:
            if not _pin(self.reference_gate_prefit_sha256):raise ValueError("FACTORY_AB_PREFIT_PIN")
            result["reference_gate_prefit_sha256"]=self.reference_gate_prefit_sha256
        return result


def _registry(trainer,stage):
    return trainer.trusted_source_registry if stage=="STAGE_A" else trainer.registry


def _task_modules(trainer,stage):
    return trainer.model.task_modules() if stage=="STAGE_A" else (("unet",trainer.model.pipeline.unet),)


def _source_split(s,manifest,review):
    expected=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",dataset_manifest_sha256=manifest,
        source_qualification_key=s.key,source_asset_sha256=s.asset_sha256,source_family_id=s.family,
        split="fit",independent_source_family_review=True)
    if review.get(s.key+":phase_source_split")!=expected:
        raise ValueError("FACTORY_AB_SCHEDULE_SOURCE_SPLIT_HOLD")


class ReferenceTrainingSessionV8:
    def __init__(self,trainer,plan,*,review_registry):
        if type(plan) is not ReferenceTrainingPlanV8 or not isinstance(review_registry,Mapping):
            raise ValueError("FACTORY_AB_SESSION_DOMAIN")
        fields=plan.identity()
        stage=plan.stage;a=stage=="STAGE_A"
        from models.rss_vnext.reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY
        from models.rss_vnext.reference_framing_policy_v8 import LEGACY_INPUT_POLICY
        if getattr(trainer,"canonical_input_policy",LEGACY_INPUT_POLICY)!=plan.canonical_input_policy:
            raise ValueError("FACTORY_AB_SESSION_FRAMING_POLICY_DRIFT")
        if getattr(trainer,"reference_pose_policy",LEGACY_REFERENCE_POLICY)!=plan.reference_pose_policy:
            raise ValueError("FACTORY_AB_SESSION_REFERENCE_POLICY_DRIFT")
        if (type(trainer) is not (NativeStageAOptimizerV1 if a else NativeStageBOptimizerV1)
            or trainer.step!=0 or trainer.optimizer.state
            or trainer.dataset_manifest_sha256!=plan.manifest_sha256
            or trainer.objective_policy_sha256!=plan.trainer_policy_sha256
            or trainer.source_registry_sha256!=plan.source_registry_sha256
            or trainer.pretrained_source_sha256!=plan.parent_checkpoint_sha256
            or scheduler_identity_v1(trainer.scheduler)!=plan.scheduler_sha256
            or fields["steps"]!=(trainer.curriculum.total_steps if a else sum(trainer.plan.steps))
            or plan.actors_per_step!=(1 if a else trainer.plan.actors_per_update)):
            raise ValueError("FACTORY_AB_SESSION_TRAINER_DRIFT")
        source_registry=_registry(trainer,stage)
        if digest_json({k:dict(v) for k,v in source_registry.items()})!=plan.source_registry_sha256:
            raise ValueError("FACTORY_AB_SESSION_REGISTRY_DRIFT")
        if _task_pin(_task_modules(trainer,stage))!=plan.initial_task_state_sha256:
            raise ValueError("FACTORY_AB_SESSION_INITIAL_TASK_DRIFT")
        pin=digest_json(fields)
        expected=dict(schema=SCHEMA,plan_sha256=pin,dataset_manifest_sha256=plan.manifest_sha256,
            independent_source_schedule_review=True,initial_task_and_optimizer_reviewed=True)
        if review_registry.get("factory_reference_training_plan:"+pin)!=expected:
            raise ValueError("FACTORY_AB_SESSION_EXTERNAL_PLAN_HOLD")
        if plan.reference_gate_prefit_sha256 is not None:
            from .native_factory_reference_gate_v8 import require_reference_prefit_v8
            require_reference_prefit_v8(plan.reference_gate_prefit_sha256,"AB",plan.manifest_sha256,
                [(s.key,s.asset_sha256,s.family) for s in plan.sources],review_registry)
        self.trainer,self.plan,self.review_registry=trainer,plan,review_registry
        self.plan_sha256=pin
        self._cursor=0;self._failed=False
        self._owners=self._owner_ids()
        for s in plan.sources:
            self._source(s)
        self._check()

    def _owner_ids(self):
        modules=_task_modules(self.trainer,self.plan.stage)
        expected={id(p) for _,m in modules for p in m.parameters() if p.requires_grad}
        actual=[id(p) for g in self.trainer.optimizer.param_groups for p in g["params"]]
        if not expected or len(actual)!=len(expected) or set(actual)!=expected:
            raise ValueError("FACTORY_AB_SESSION_OPTIMIZER_OWNERSHIP")
        # A is an nn.Module, B's pipeline has separate frozen encoders.
        if self.plan.stage=="STAGE_A":
            if any(p.requires_grad and id(p) not in expected for p in self.trainer.model.parameters()):
                raise ValueError("FACTORY_AB_SESSION_FOREIGN_TRAINABLE")
        else:
            pipe=self.trainer.model.pipeline
            for m in (pipe.vae,pipe.image_encoder,pipe.text_encoder,pipe.image_normalizer):
                if m.training or any(p.requires_grad for p in m.parameters()):
                    raise ValueError("FACTORY_AB_SESSION_FOREIGN_TRAINABLE")
        return tuple(actual)

    def _source(self,s):
        p=self.plan;t=self.trainer;reg=_registry(t,p.stage);row=reg.get(s.key)
        if (not isinstance(row,Mapping) or digest_json(dict(row))!=s.row_sha256
            or row.get("split")!="TRAIN" or row.get("dataset_manifest_sha256")!=p.manifest_sha256
            or row.get("source_asset_sha256")!=s.asset_sha256
            or row.get("canonical_pose_program_sha256")!=s.reference_program_sha256
            or row.get("stage_a_pretrained_graph_sha256" if p.stage=="STAGE_A" else
                "stage_b_pretrained_graph_sha256")!=p.parent_checkpoint_sha256):
            raise ValueError("FACTORY_AB_SCHEDULE_SOURCE_ROW_DRIFT")
        _source_split(s,p.manifest_sha256,self.review_registry)
        return reg

    @property
    def cursor(self):return self._cursor

    def _check(self):
        p=self.plan;t=self.trainer
        if (self._failed or self.cursor%p.actors_per_step
            or t.step!=self.cursor//p.actors_per_step
            or scheduler_identity_v1(t.scheduler)!=p.scheduler_sha256
            or t.objective_policy_sha256!=p.trainer_policy_sha256
            or self._owner_ids()!=self._owners):
            raise ValueError("FACTORY_AB_SESSION_DRIFT")

    def step(self,invocations):
        """Each invocation is (existing source batch, exact F05 render plan or None)."""
        self._check()
        p=self.plan;t=self.trainer;k=p.actors_per_step
        if self.cursor+k>len(p.sources) or type(invocations) not in (list,tuple) or len(invocations)!=k:
            raise ValueError("FACTORY_AB_SCHEDULE_GROUP_DOMAIN")
        try:
            batches=[]
            for s,(batch,render_plan) in zip(p.sources[self.cursor:self.cursor+k],invocations):
                reg=self._source(s)
                a=p.stage=="STAGE_A"
                key=batch.source_render_qualification_key if a else batch.key
                if key!=s.key or (None if render_plan is None else digest_json(render_plan))!=s.render_plan_sha256:
                    raise ValueError("FACTORY_AB_SCHEDULE_INVOCATION_DRIFT")
                bind_factory_reference_batches_v1(manifest=p.manifest_sha256,registry=reg,
                    source_asset_sha256=s.asset_sha256,reference_program_sha256=s.reference_program_sha256,
                    stage_a=batch if a else None,stage_b=() if a else (batch,),render_plan=render_plan)
                batches.append(batch)
            before=t.step
            result=t.train_step(batches[0]) if p.stage=="STAGE_A" else t.train_update(batches)
            if t.step!=before+1:
                raise RuntimeError("FACTORY_AB_OPTIMIZER_STEP_DRIFT")
            self._cursor+=k
            self._check()
        except Exception:
            self._failed=True
            raise
        return result,dict(plan_sha256=self.plan_sha256,stage=p.stage,optimizer_step=t.step,
            cursor=self.cursor,source_keys=[s.key for s in p.sources[self.cursor-k:self.cursor]],
            optimizer_executed=True,training_admission=False)

    def save(self,path):
        self._check()
        if not self.cursor:raise ValueError("FACTORY_AB_RESUME_EMPTY")
        self.trainer.save_resume_checkpoint(path)
        receipt=dict(schema=RESUME,plan_sha256=self.plan_sha256,checkpoint_sha256=_file_sha(path),
            cursor=self.cursor,step=self.trainer.step)
        return receipt,digest_json(receipt)

    def restore(self,path,*,receipt,expected_receipt_sha256):
        self._check();k=self.plan.actors_per_step
        if (self.cursor or not isinstance(receipt,Mapping) or not _pin(expected_receipt_sha256)
            or digest_json(dict(receipt))!=expected_receipt_sha256
            or receipt.get("schema")!=RESUME or receipt.get("plan_sha256")!=self.plan_sha256
            or type(receipt.get("cursor")) is not int or not 0<receipt["cursor"]<=len(self.plan.sources)
            or receipt["cursor"]%k or receipt.get("step")!=receipt["cursor"]//k
            or receipt.get("checkpoint_sha256")!=_file_sha(path)):
            raise ValueError("FACTORY_AB_RESUME_RECEIPT_DRIFT")
        try:
            self.trainer.load_resume_checkpoint(path,expected_sha256=receipt["checkpoint_sha256"])
            self._cursor=receipt["cursor"];self._check()
        except Exception:
            self._failed=True
            raise

    def export(self,path):
        self._check()
        if self.cursor!=len(self.plan.sources):
            raise ValueError("FACTORY_AB_EXPORT_UNFINISHED")
        self.trainer.export_trained_task_weights(path)
        from models.rss_vnext.reference_pose_policy_v8 import reference_pose_policy_fields_v8
        from models.rss_vnext.reference_framing_policy_v8 import reference_framing_fields_v8
        result=dict(schema=EXPORT,plan_sha256=self.plan_sha256,stage=self.plan.stage,
            **reference_framing_fields_v8(self.plan.canonical_input_policy),
            **reference_pose_policy_fields_v8(self.plan.reference_pose_policy),
            task_checkpoint_sha256=_file_sha(path),dataset_manifest_sha256=self.plan.manifest_sha256,
            optimizer_steps=self.trainer.step,product_release_qualified=False,
            heldout_evaluation_qualified=False)
        if self.plan.reference_gate_prefit_sha256 is not None:
            result["reference_gate_prefit_sha256"]=self.plan.reference_gate_prefit_sha256
        return result
