"""V8 H baseline: use existing S-LRM ray owner on FULL native actors.

A/B checkpoints are generated-condition dependencies, not H parameters.
The native codec is independent of images; initialize it from the exact
same unified model after H warmup, keeping H frozen in the native curriculum.
No role-derived peeling or legacy M* / signed-only mesh objective.
"""
from dataclasses import dataclass,asdict
from collections.abc import Mapping
import torch
from models.rss_vnext.busted_humanoid_taxonomy_v2 import SLR_ROLES_V8,SURFACE_ROLE_SCHEMA_V8
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.realsas_scene_conditioning_v1 import native_single_generation_binding_v1
from models.rss_vnext.realsas_slrm_training_driver_v1 import (
    RealSaSSLRMTrainerV1,RealSaSSLRMBatchV1,V8_SHARED_H_PROFILE)
from models.rss_vnext.training_phase_handoff_v1 import (
    _model_state_digest,import_rss_vnext_training_phase_handoff_v1)
from models.rss_vnext.training_engine import architecture_digest
from models.rss_vnext.native_material_training_v1 import NATIVE_STAGE
from .native_factory_training_session_v8 import _pin,_file_sha,NativeFactoryTrainingSessionV8
from .native_factory_stageab_session_v8 import EXPORT as AB_EXPORT

SCHEMA="BUSTED.FactorySharedHTrainingPlan.v8.1"
HANDOFF="BUSTED.FactorySharedHNativeHandoff.v8.1"
OWNERS=("iris.","early_semantics.","normal_condition_proj.","graphics.","presentation_role_head.","render_membership_head.")
REQUIRED=("iris.","normal_condition_proj.","graphics.","presentation_role_head.")


def configure_shared_h_v8(model):
    if (model.cfg.material_domain_policy!="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
        or model.cfg.semantic_role_schema_id!=SURFACE_ROLE_SCHEMA_V8
        or model.cfg.semantic_role_names!=SLR_ROLES_V8):
        raise ValueError("FACTORY_H_ARCHITECTURE_DOMAIN")
    model.eval()
    for p in model.parameters():p.requires_grad_(False);p.grad=None
    # Existing trainer checks root model.training; only selected submodules
    # train. Frozen modules, including DINO and native codec, stay in eval.
    model.training=True
    for n in OWNERS:
        m=getattr(model,n[:-1]);m.train();m.requires_grad_(True)
    return tuple(n for n,p in model.named_parameters() if p.requires_grad)


@dataclass(frozen=True)
class SharedHPlanV8:
    manifest_sha256:str
    architecture_sha256:str
    initial_state_sha256:str
    stage_a_task_sha256:str
    stage_b_task_sha256:str
    objective_policy_sha256:str
    source_registry_sha256:str
    # Ordered source key / asset / family / per-actor canonical pose program /
    # exact existing S-LRM render receipt digest.
    sources:tuple[tuple[str,str,str,str,str],...]
    reference_gate_prefit_sha256:str|None=None
    reference_pose_policy:str="SOURCE_ARBITRARY_POSE_TO_CANONICAL_A_POSE_V1"

    def fields(self):
        if (not all(_pin(v) for v in (self.manifest_sha256,self.architecture_sha256,
            self.initial_state_sha256,self.stage_a_task_sha256,self.stage_b_task_sha256,
            self.objective_policy_sha256,self.source_registry_sha256))
            or self.stage_a_task_sha256==self.stage_b_task_sha256
            or type(self.sources) is not tuple or not self.sources):
            raise ValueError("FACTORY_H_PLAN_DOMAIN")
        for r in self.sources:
            if (type(r) is not tuple or len(r)!=5 or any(type(r[i]) is not str or not r[i].strip() for i in (0,2))
                or not all(_pin(r[i]) for i in (1,3,4))):
                raise ValueError("FACTORY_H_SOURCE_DOMAIN")
        result=dict(schema=SCHEMA,**asdict(self),profile=V8_SHARED_H_PROFILE,
            ownership=list(OWNERS),required_gradient_connectivity=list(REQUIRED),peeled_required_owner="render_membership_head.")
        from models.rss_vnext.reference_pose_policy_v8 import NATIVE_REFERENCE_POLICY,require_reference_policy_v8
        if require_reference_policy_v8(self.reference_pose_policy)!=NATIVE_REFERENCE_POLICY:
            result.pop("reference_pose_policy")
        elif self.reference_gate_prefit_sha256 is None:
            raise ValueError("FACTORY_H_NATIVE_REFERENCE_PREFIT_REQUIRED")
        if self.reference_gate_prefit_sha256 is None:result.pop("reference_gate_prefit_sha256")
        elif not _pin(self.reference_gate_prefit_sha256):raise ValueError("FACTORY_H_PREFIT_PIN")
        return result


def _check_ab_parent(stage,sha,path,receipt,manifest,registry):
    if (_file_sha(path)!=sha or not isinstance(receipt,Mapping)
        or receipt.get("schema")!=AB_EXPORT or receipt.get("stage")!=stage
        or receipt.get("task_checkpoint_sha256")!=sha
        or receipt.get("dataset_manifest_sha256")!=manifest
        or not _pin(receipt.get("plan_sha256"))
        or type(receipt.get("optimizer_steps")) is not int or receipt["optimizer_steps"]<1):
        raise ValueError("FACTORY_H_AB_PARENT_DRIFT")
    expected=dict(schema="BUSTED.ReferenceTaskHeldoutReview.v8.1",stage=stage,
        task_checkpoint_sha256=sha,dataset_manifest_sha256=manifest,
        export_receipt_sha256=digest_json(dict(receipt)),
        independent_generation_evaluation_passed=True,source_family_split_verified=True)
    if registry.get("factory_reference_task_heldout:"+sha)!=expected:
        raise ValueError("FACTORY_H_AB_PARENT_EVALUATION_HOLD")


class SharedHTrainingSessionV8:
    def __init__(self,trainer,plan,*,a_path,b_path,a_export,b_export,review_registry):
        if type(trainer) is not RealSaSSLRMTrainerV1 or type(plan) is not SharedHPlanV8:
            raise ValueError("FACTORY_H_SESSION_DOMAIN")
        fields=plan.fields()
        if (trainer.global_step or trainer.optimizer.state
            or trainer.input_profile!=V8_SHARED_H_PROFILE
            or trainer.manifest_sha256!=plan.manifest_sha256
            or trainer.architecture_sha256!=plan.architecture_sha256
            or trainer.policy_sha256!=plan.objective_policy_sha256
            or trainer.registry_sha256!=plan.source_registry_sha256
            or trainer.optimizer_ownership.optimizer_registered_frozen_parameter_tensors
            or _model_state_digest(dict(trainer.model.state_dict()))!=plan.initial_state_sha256):
            raise ValueError("FACTORY_H_SESSION_TRAINER_DRIFT")
        self.trainer,self.plan,self.registry=trainer,plan,review_registry
        self.plan_sha256=digest_json(fields)
        expected=dict(schema=SCHEMA,plan_sha256=self.plan_sha256,independent_source_schedule_review=True,
            initial_model_and_optimizer_reviewed=True,dataset_manifest_sha256=plan.manifest_sha256)
        if review_registry.get("factory_shared_h_plan:"+self.plan_sha256)!=expected:
            raise ValueError("FACTORY_H_PLAN_REVIEW_HOLD")
        from models.rss_vnext.reference_pose_policy_v8 import require_reference_export_pair_v8
        if require_reference_export_pair_v8(a_export,b_export)!=plan.reference_pose_policy:
            raise ValueError("FACTORY_H_REFERENCE_POLICY_DRIFT")
        for args in (("STAGE_A",plan.stage_a_task_sha256,a_path,a_export),
                     ("STAGE_B",plan.stage_b_task_sha256,b_path,b_export)):
            _check_ab_parent(*args,plan.manifest_sha256,review_registry)
        from .native_factory_reference_gate_v8 import require_reference_gate_v8
        require_reference_gate_v8("AB",plan.manifest_sha256,
            {"STAGE_A":a_export,"STAGE_B":b_export},review_registry)
        if plan.reference_gate_prefit_sha256 is not None:
            from .native_factory_reference_gate_v8 import require_reference_prefit_v8
            require_reference_prefit_v8(plan.reference_gate_prefit_sha256,"H",plan.manifest_sha256,
                [(r[0],r[1],r[2]) for r in plan.sources],review_registry)
            if any(not _pin(v.get("reference_gate_prefit_sha256")) for v in (a_export,b_export)):
                raise ValueError("FACTORY_H_AB_PREFIT_REQUIRED")
        self._failed=False;self._cursor=0
        self._groups=trainer.optimizer.state_dict()["param_groups"]
        self._modes={n:m.training for n,m in trainer.model.named_modules()}
        self._check()
        per_actor={}
        for r in plan.sources:
            row=self._source(r)
            info=per_actor.setdefault((r[1],r[2],r[3]),dict(levels=set(),condition=None))
            condition=tuple(row.get(n) for n in ("native_render_plan_sha256",
                "original_source_rgba_sha256","conditioning_rgba_sha256",
                "conditioning_normals_sha256","conditioning_cameras_sha256"))
            if plan.reference_gate_prefit_sha256 is not None:
                raw_key=row.get("raw_condition_source_key");raw_pin=row.get("raw_condition_execution_sha256")
                if type(raw_key) is not str or not raw_key.strip() or not _pin(raw_pin):
                    raise ValueError("FACTORY_H_RAW_CONDITION_REQUIRED")
                condition=condition+(raw_key,raw_pin)
            if not all(_pin(x) for x in condition[:5]) or (info["condition"] is not None and info["condition"]!=condition):
                raise ValueError("FACTORY_H_NESTED_CONDITION_DRIFT")
            info["condition"]=condition;info["levels"].add(row["native_render_level"])
        if any(0 not in info["levels"] for info in per_actor.values()):
            raise ValueError("FACTORY_H_FULL_ACTOR_ANCHOR_REQUIRED")
        if not any(info["levels"] & {1,2} for info in per_actor.values()):
            raise ValueError("FACTORY_H_PEELED_SUPERVISION_REQUIRED")
        if trainer.native_membership_point_weight>0 and not any(
                "native_membership_points" in self._source(r) for r in plan.sources):
            raise ValueError("FACTORY_H_MEMBERSHIP_POINT_SCHEDULE_EMPTY")

    def _check(self):
        t=self.trainer
        t._assert_optimizer_ownership()
        if (self._failed or t.global_step!=self._cursor
            or t.optimizer.state_dict()["param_groups"]!=self._groups
            or {n:m.training for n,m in t.model.named_modules()}!=self._modes
            or any(p.requires_grad!=n.startswith(OWNERS) for n,p in t.model.named_parameters())
            or any(m.training for n,m in t.model.named_modules() if n in ("vision","axis","mira","tessa"))):
            raise ValueError("FACTORY_H_SESSION_DRIFT")

    def _source(self,r):
        key,asset,family,pose,row_sha=r;p=self.plan
        row=self.trainer.trusted_source_3d_render_registry.get(key)
        if (not isinstance(row,Mapping) or digest_json(dict(row))!=row_sha
            or any(row.get(k)!=v for k,v in dict(split="TRAIN",
                dataset_manifest_sha256=p.manifest_sha256,source_asset_sha256=asset,
                canonical_pose_program_sha256=pose,
                stage_a_checkpoint_sha256=p.stage_a_task_sha256,
                stage_b_checkpoint_sha256=p.stage_b_task_sha256,
                native_ab_execution_independently_qualified=True).items())):
            raise ValueError("FACTORY_H_SOURCE_ROW_DRIFT")
        from models.rss_vnext.reference_pose_policy_v8 import require_checkpoint_reference_policy_v8
        require_checkpoint_reference_policy_v8(row,p.reference_pose_policy)
        if (type(row.get("native_render_level")) is not int or not 0<=row["native_render_level"]<=2
            or not _pin(row.get("native_render_plan_sha256")) or not _pin(row.get("native_render_selection_sha256"))
            or row.get("native_render_selection_independently_reviewed") is not True):
            raise ValueError("FACTORY_H_MEMBERSHIP_SOURCE_HOLD")
        if self.registry.get(key+":phase_source_split")!=dict(
            schema="BUSTED.PhaseSourceSplitReview.v8.1",dataset_manifest_sha256=p.manifest_sha256,
            source_qualification_key=key,source_asset_sha256=asset,source_family_id=family,
            split="fit",independent_source_family_review=True):
            raise ValueError("FACTORY_H_SOURCE_SPLIT_HOLD")
        return row

    def step(self,batch):
        self._check()
        if self._cursor>=len(self.plan.sources):raise ValueError("FACTORY_H_SCHEDULE_EXHAUSTED")
        try:
            r=self.plan.sources[self._cursor];row=self._source(r);p=self.plan
            if (type(batch) is not RealSaSSLRMBatchV1 or batch.admitted_3d_render_key!=r[0]
                or batch.generating_checkpoint_sha256!=native_single_generation_binding_v1(
                    stage_a_checkpoint_sha256=p.stage_a_task_sha256,stage_b_checkpoint_sha256=p.stage_b_task_sha256,
                    source_binding_sha256=batch.source_binding_sha256,pose_program_sha256=r[3],
                     reference_pose_policy=p.reference_pose_policy)):
                raise ValueError("FACTORY_H_GENERATION_PARENT_DRIFT")
            if p.reference_gate_prefit_sha256 is not None:
                from models.rss_vnext.material_live_iris_v8 import require_h_raw_condition_v8
                require_h_raw_condition_v8(batch,row,manifest=p.manifest_sha256,asset=r[1],family=r[2],
                    pose=r[3],registry=self.registry,evaluation_only=False)
            result=self.trainer.train_step(batch)
            self._cursor+=1;self._check()
        except Exception:
            self._failed=True
            raise
        return result

    def save(self,path):
        self._check()
        if not self._cursor:raise ValueError("FACTORY_H_RESUME_EMPTY")
        self.trainer.save_checkpoint(path,sampler_cursor=self._cursor)
        return dict(schema=SCHEMA,plan_sha256=self.plan_sha256,checkpoint_sha256=_file_sha(path),
            cursor=self._cursor)

    def restore(self,path,*,receipt,expected_receipt_sha256):
        self._check()
        if (self._cursor or digest_json(receipt)!=expected_receipt_sha256
            or receipt.get("schema")!=SCHEMA or receipt.get("plan_sha256")!=self.plan_sha256
            or receipt.get("checkpoint_sha256")!=_file_sha(path)
            or type(receipt.get("cursor")) is not int or not 0<receipt["cursor"]<=len(self.plan.sources)):
            raise ValueError("FACTORY_H_RESUME_DRIFT")
        try:
            self._cursor=self.trainer.load_checkpoint(path)
            if self._cursor!=receipt["cursor"]:raise ValueError("FACTORY_H_RESUME_CURSOR_DRIFT")
            self._check()
        except Exception:
            self._failed=True
            raise

    def export(self,path):
        self._check()
        if self._cursor!=len(self.plan.sources):raise ValueError("FACTORY_H_EXPORT_UNFINISHED")
        h=self.trainer.export_phase_handoff(path,target_kind="NATIVE_MATERIAL")
        from models.rss_vnext.reference_pose_policy_v8 import reference_pose_policy_fields_v8
        result=dict(schema=HANDOFF,plan_sha256=self.plan_sha256,source_checkpoint_sha256=_file_sha(path),
             **reference_pose_policy_fields_v8(self.plan.reference_pose_policy),
            architecture_sha256=self.plan.architecture_sha256,dataset_manifest_sha256=self.plan.manifest_sha256,
            stage_a_task_sha256=self.plan.stage_a_task_sha256,stage_b_task_sha256=self.plan.stage_b_task_sha256,
            objective_policy_sha256=h.source_objective_policy_sha256,
            optimizer_binding_sha256=h.source_optimizer_binding_sha256,
            model_state_sha256=h.model_state_sha256,source_steps=self._cursor,
            training_admission=False)
        if self.plan.reference_gate_prefit_sha256 is not None:
            result["reference_gate_prefit_sha256"]=self.plan.reference_gate_prefit_sha256
        return result


def load_shared_h_into_native_v8(session,path,*,receipt,registry):
    """Same model, weights only; external heldout evidence is mandatory."""
    if type(session) is not NativeFactoryTrainingSessionV8:
        raise ValueError("FACTORY_H_NATIVE_DESTINATION")
    session._check();p=session.plan;t=session.trainer;sha=_file_sha(path)
    if (p.stage!=NATIVE_STAGE or session.cursor or t.optimizer.state
        or receipt.get("schema")!=HANDOFF or receipt.get("source_checkpoint_sha256")!=sha
        or p.parent_checkpoint_sha256!=sha or receipt.get("architecture_sha256")!=p.architecture_sha256
        or receipt.get("dataset_manifest_sha256")!=p.manifest_sha256
        or any(q.requires_grad for n,q in t.model.named_parameters() if n.startswith(OWNERS))):
        raise ValueError("FACTORY_H_NATIVE_PARENT_DRIFT")
    review=dict(schema="BUSTED.SharedHHeldoutReview.v8.1",checkpoint_sha256=sha,
        handoff_sha256=digest_json(receipt),dataset_manifest_sha256=p.manifest_sha256,
        independent_full_actor_render_evaluation_passed=True,source_family_split_verified=True)
    if registry.get("factory_shared_h_heldout:"+sha)!=review:
        raise ValueError("FACTORY_H_NATIVE_EVALUATION_HOLD")
    from .native_factory_reference_gate_v8 import require_reference_gate_v8
    require_reference_gate_v8("H",p.manifest_sha256,{"H":receipt},registry)
    # Independently check export receipt against actual stored weights BEFORE mutation.
    d=torch.load(path,map_location="cpu",weights_only=True)
    h=d["receipt"]
    if (h.get("model_state_sha256")!=receipt["model_state_sha256"]
        or h.get("source_global_step")!=receipt["source_steps"]
        or architecture_digest(t.model.cfg)!=p.architecture_sha256):
        raise ValueError("FACTORY_H_NATIVE_EXPORT_BYTES_DRIFT")
    return import_rss_vnext_training_phase_handoff_v1(path,model=t.model,optimizer=t.optimizer,
        target_kind="NATIVE_MATERIAL",expected_source_kind="SLRM",
        expected_source_objective_policy_sha256=receipt["objective_policy_sha256"],
        expected_source_optimizer_binding_sha256=receipt["optimizer_binding_sha256"],
        dataset_manifest_sha256=p.manifest_sha256,architecture_id=t.model.architecture_id,
        architecture_digest=p.architecture_sha256)
