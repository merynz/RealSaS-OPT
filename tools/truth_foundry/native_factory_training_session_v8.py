"""Deterministic first V8 training baseline: one reviewed actor per step.

A session pins the exact ordered F16 invocation profiles. Profiles can be
prepared in advance by an external scheduler; this module neither invents
teacher evidence nor mints independent admission. Resume is same phase only.
A different curriculum/optimizer/stage needs a new session, with weights-only
handoff and independent phase qualification. No implicit LR scheduler, AMP,
gradient accumulation, DDP, or Python/NumPy random sampler in this baseline.
"""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
import torch

from models.rss_vnext.native_material_training_v1 import NativeMaterialTrainerV1,FLOW_STAGE
from models.rss_vnext.training_optimizer_ownership_v1 import qualify_rss_vnext_optimizer_ownership_v1
from .native_factory_objective_v8 import train_factory_objective_v8,train_factory_ragged_step_v8,STAGES

SCHEMA="BUSTED.NativeFactoryTrainingSession.v8.1"


def _pin(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def _digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def _file_sha(path):
    h=sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):h.update(chunk)
    return h.hexdigest()


def _finite(t):
    return not (t.is_floating_point() or t.is_complex()) or bool(torch.isfinite(t).all())


@dataclass(frozen=True)
class NativeFactoryTrainingPlanV8:
    manifest_sha256: str
    architecture_sha256: str
    objective_policy_sha256: str
    parent_checkpoint_sha256: str
    stage: str
    profile_sha256s: tuple[str,...]
    max_grad_norm: float|None=None
    phase_gate_policy_sha256: str|None=None
    actors_per_step: int=1
    # Optional new reviewed phase execution path. Each invocation pins
    # (source key, source asset SHA, reviewed source family).
    phase_evaluation_plan_sha256: str|None=None
    training_source_addresses: tuple[tuple[str,str,str],...]=()
    live_iris: bool=False
    retention_plan_sha256: str|None=None
    frozen_iris_from_raw: bool=False

    def identity(self):
        if (self.stage not in STAGES or type(self.actors_per_step) is not int or self.actors_per_step<1
                or type(self.profile_sha256s) is not tuple
                or not self.profile_sha256s or not all(_pin(x) for x in (
                    self.manifest_sha256,self.architecture_sha256,
                    self.objective_policy_sha256,self.parent_checkpoint_sha256,*self.profile_sha256s))
                or (self.phase_gate_policy_sha256 is not None and not _pin(self.phase_gate_policy_sha256))
                or (self.max_grad_norm is not None and
                    (type(self.max_grad_norm) not in (float,int) or not math.isfinite(self.max_grad_norm)
                    or self.max_grad_norm<=0))):
            raise ValueError("FACTORY_TRAINING_PLAN_DOMAIN")
        fields=dict(schema=SCHEMA,manifest_sha256=self.manifest_sha256,
            architecture_sha256=self.architecture_sha256,objective_policy_sha256=self.objective_policy_sha256,
            parent_checkpoint_sha256=self.parent_checkpoint_sha256,stage=self.stage,
            schedule_sha256=_digest(self.profile_sha256s),steps=len(self.profile_sha256s),
            max_grad_norm=self.max_grad_norm,optimizer_policy="ADAMW_CONSTANT_LR_ONE_ACTOR_V1")
        if type(self.live_iris) is not bool or (self.live_iris and self.stage!=FLOW_STAGE):
            raise ValueError("FACTORY_TRAINING_LIVE_IRIS_STAGE")
        if self.live_iris:
            fields["condition_execution_policy"]="FRESH_IRIS_PER_FORWARD_V8"
            if self.phase_evaluation_plan_sha256 is not None:
                if not _pin(self.retention_plan_sha256):
                    raise ValueError("FACTORY_TRAINING_LIVE_H_RETENTION_PLAN_REQUIRED")
                fields["retention_plan_sha256"]=self.retention_plan_sha256
            elif self.retention_plan_sha256 is not None:
                raise ValueError("FACTORY_TRAINING_LIVE_H_RETENTION_PLAN_REQUIRED")
        elif self.retention_plan_sha256 is not None:
            raise ValueError("FACTORY_TRAINING_FOREIGN_RETENTION_PLAN")
        from models.rss_vnext.native_material_training_v1 import OBSERVATION_POSE_STAGE,EDIT_STAGE
        from models.rss_vnext.material_live_iris_v8 import FROZEN_DOWNSTREAM_POLICY_V8
        if (type(self.frozen_iris_from_raw) is not bool or (self.frozen_iris_from_raw and
                (self.live_iris or self.stage not in (OBSERVATION_POSE_STAGE,EDIT_STAGE)))):
            raise ValueError("FACTORY_TRAINING_DOWNSTREAM_IRIS_STAGE")
        if self.frozen_iris_from_raw:fields["condition_execution_policy"]=FROZEN_DOWNSTREAM_POLICY_V8
        # Preserve old resume identity when no next-phase policy was declared.
        if self.phase_gate_policy_sha256 is not None:
            fields["phase_gate_policy_sha256"]=self.phase_gate_policy_sha256
        if self.actors_per_step!=1:
            fields.update(actors_per_step=self.actors_per_step,
                optimizer_policy="ADAMW_CONSTANT_LR_EQUAL_ACTOR_MEAN_V1")
        if self.phase_evaluation_plan_sha256 is not None:
            if (not _pin(self.phase_evaluation_plan_sha256)
                    or not _pin(self.phase_gate_policy_sha256)
                    or type(self.training_source_addresses) is not tuple
                    or len(self.training_source_addresses)!=len(self.profile_sha256s)):
                raise ValueError("FACTORY_TRAINING_EVALUATION_PLAN_DOMAIN")
            for r in self.training_source_addresses:
                if (type(r) is not tuple or len(r)!=3 or not _pin(r[1])
                        or any(type(r[i]) is not str or not r[i].strip() for i in (0,2))):
                    raise ValueError("FACTORY_TRAINING_SOURCE_ADDRESS_DOMAIN")
            fields.update(phase_evaluation_plan_sha256=self.phase_evaluation_plan_sha256,
                          training_source_addresses=self.training_source_addresses)
        elif self.training_source_addresses:
            raise ValueError("FACTORY_TRAINING_EVALUATION_PLAN_REQUIRED")
        return fields

    def optimizer_steps_at(self,cursor):
        n=len(self.profile_sha256s);k=self.actors_per_step
        if type(cursor) is not int or not 0<=cursor<=n or (cursor!=n and cursor%k):
            raise ValueError("FACTORY_TRAINING_CURSOR_NOT_GROUP_BOUNDARY")
        return (cursor+k-1)//k


def _validate_optimizer(opt,current,model_optimizer,step):
    if (type(opt) is not dict or set(opt)!={"state","param_groups"}
            or type(opt["state"]) is not dict or type(opt["param_groups"]) is not list
            or opt["param_groups"]!=current["param_groups"]):
        raise ValueError("FACTORY_RESUME_OPTIMIZER_GROUP_DRIFT")
    by_id={i:p for group,actual in zip(current["param_groups"],model_optimizer.param_groups)
           for i,p in zip(group["params"],actual["params"])}
    ams={i:g["amsgrad"] for g in current["param_groups"] for i in g["params"]}
    if not opt["state"] or set(opt["state"])-set(by_id):
        raise ValueError("FACTORY_RESUME_OPTIMIZER_STATE_DOMAIN")
    for i,row in opt["state"].items():
        expected={"step","exp_avg","exp_avg_sq"}|({"max_exp_avg_sq"} if ams[i] else set())
        if type(row) is not dict or set(row)!=expected:
            raise ValueError("FACTORY_RESUME_OPTIMIZER_STATE_FIELDS")
        p=by_id[i]
        for n,v in row.items():
            if not isinstance(v,torch.Tensor) or not _finite(v):
                raise ValueError("FACTORY_RESUME_OPTIMIZER_TENSOR")
            if n=="step":
                if v.ndim!=0 or not 1<=float(v)<=step or float(v)!=int(v):
                    raise ValueError("FACTORY_RESUME_OPTIMIZER_STEP")
            elif v.shape!=p.shape or v.dtype!=p.dtype:
                raise ValueError("FACTORY_RESUME_OPTIMIZER_TENSOR_ABI")


class NativeFactoryTrainingSessionV8:
    """Own the schedule cursor and checkpoint of the existing native trainer."""

    def __init__(self,trainer,plan):
        if (type(trainer) is not NativeMaterialTrainerV1
                or type(plan) is not NativeFactoryTrainingPlanV8
                or trainer.stage!=plan.stage or trainer.live_iris!=plan.live_iris
                or trainer.global_step or trainer.optimizer.state
                or type(trainer.optimizer) is not torch.optim.AdamW):
            raise ValueError("FACTORY_TRAINING_FRESH_SESSION_REQUIRED")
        self.trainer,self.plan=trainer,plan
        self._cursor=0
        self._failed=False
        devices={p.device for p in trainer.model.parameters()}
        if len(devices)!=1 or next(iter(devices)).type not in ("cpu","cuda"):
            raise ValueError("FACTORY_TRAINING_SINGLE_DEVICE_REQUIRED")
        self.device=next(iter(devices))
        self._groups=trainer.optimizer.state_dict()["param_groups"]
        self._identity=dict(plan.identity(),optimizer_binding_sha256=trainer.binding.binding_sha256,
            torch_version=str(torch.__version__),device=str(self.device),
            cuda_devices=torch.cuda.device_count() if self.device.type=="cuda" else 0,
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            deterministic_warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
            matmul_precision=torch.get_float32_matmul_precision(),
            module_modes={n:m.training for n,m in trainer.model.named_modules()})
        if trainer.stability_policy is not None:
            if plan.phase_evaluation_plan_sha256 is not None or plan.actors_per_step!=1:
                raise ValueError("FACTORY_STABILITY_DIAGNOSTIC_ONLY")
            self._identity["native_stability_policy"]=trainer.stability_policy.identity()

    def _check(self):
        t=self.trainer
        current_policy=None if t.stability_policy is None else t.stability_policy.identity()
        if current_policy!=self._identity.get("native_stability_policy"):
            raise ValueError("FACTORY_STABILITY_POLICY_DRIFT")
        if (self._failed or t.global_step!=self.plan.optimizer_steps_at(self._cursor)
                or qualify_rss_vnext_optimizer_ownership_v1(t.model,t.optimizer)!=t.binding
                or t.optimizer.state_dict()["param_groups"]!=self._groups
                or {n:m.training for n,m in t.model.named_modules()}!=self._identity["module_modes"]
                or torch.are_deterministic_algorithms_enabled()!=self._identity["deterministic_algorithms"]
                or torch.is_deterministic_algorithms_warn_only_enabled()!=self._identity["deterministic_warn_only"]
                or torch.get_float32_matmul_precision()!=self._identity["matmul_precision"]):
            raise ValueError("FACTORY_TRAINING_SESSION_DRIFT")

    @property
    def cursor(self):return self._cursor

    def _check_source_address(self,candidate,registry,index):
        if self.plan.phase_evaluation_plan_sha256 is None:return
        key,asset,family=self.plan.training_source_addresses[index]
        ident=candidate["identity"]
        if (ident.get("source_qualification_key")!=key
                or ident.get("source_asset_sha256")!=asset):
            raise ValueError("FACTORY_TRAINING_SOURCE_ADDRESS_DRIFT")
        row=registry.get(key+":phase_source_split")
        expected=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",
            dataset_manifest_sha256=self.plan.manifest_sha256,source_qualification_key=key,
            source_asset_sha256=asset,source_family_id=family,split="fit",
            independent_source_family_review=True)
        if row!=expected:
            raise ValueError("FACTORY_TRAINING_SOURCE_SPLIT_HOLD")

    def _check_condition_policy(self,inputs,candidate=None,registry=None):
        raw=inputs is not None and "live_condition" in inputs
        if raw!=(self.plan.live_iris or self.plan.frozen_iris_from_raw):
            raise ValueError("FACTORY_TRAINING_CONDITION_POLICY_DRIFT")
        if raw and self.plan.phase_evaluation_plan_sha256 is not None:
            from models.rss_vnext.material_live_iris_v8 import require_raw_condition_execution_v8
            ident=candidate["identity"]
            require_raw_condition_execution_v8(inputs["live_condition"],manifest=self.plan.manifest_sha256,
                source_key=ident["source_qualification_key"],asset=ident["source_asset_sha256"],registry=registry)

    def step(self,*,candidate,registry,inputs=None,channels=None,slr_subset_budgets=None,
             gradient_audit_max_elements=None,gradient_required_routes=None):
        self._check()
        if self.plan.actors_per_step!=1:
            raise ValueError("FACTORY_TRAINING_RAGGED_STEP_REQUIRED")
        if self.cursor>=len(self.plan.profile_sha256s):
            raise ValueError("FACTORY_TRAINING_SCHEDULE_EXHAUSTED")
        # If anything fails during a step, do not retry from potentially
        # mutated optimizer/weights/RNG. Reopen the last durable checkpoint.
        try:
            self._check_source_address(candidate,registry,self.cursor)
            self._check_condition_policy(inputs,candidate,registry)
            result,report=train_factory_objective_v8(trainer=self.trainer,candidate=candidate,
                manifest=self.plan.manifest_sha256,registry=registry,stage=self.plan.stage,
                inputs=inputs,channels=channels,slr_subset_budgets=slr_subset_budgets,
                gradient_audit_max_elements=gradient_audit_max_elements,
                gradient_required_routes=gradient_required_routes,max_grad_norm=self.plan.max_grad_norm,
                expected_profile_sha256=self.plan.profile_sha256s[self.cursor])
        except Exception:
            self._failed=True
            raise
        self._cursor+=1
        report["schedule_cursor"]=self.cursor
        return result,report

    def step_batch(self,actors,*,gradient_audit_max_elements=None,gradient_required_routes=None):
        self._check()
        end=min(self.cursor+self.plan.actors_per_step,len(self.plan.profile_sha256s))
        if end==self.cursor:
            raise ValueError("FACTORY_TRAINING_SCHEDULE_EXHAUSTED")
        try:
            def checked():
                for i,actor in enumerate(actors):
                    if self.cursor+i>=end:
                        raise ValueError("FACTORY_TRAINING_SOURCE_ADDRESS_DRIFT")
                    self._check_source_address(actor["candidate"],actor["registry"],self.cursor+i)
                    self._check_condition_policy(actor.get("inputs"),actor["candidate"],actor["registry"])
                    yield actor
            from models.rss_vnext.native_material_training_v1 import OBSERVATION_POSE_STAGE,EDIT_STAGE
            source=(checked() if self.plan.phase_evaluation_plan_sha256 is not None
                or self.plan.stage in (FLOW_STAGE,OBSERVATION_POSE_STAGE,EDIT_STAGE) else actors)
            result,report=train_factory_ragged_step_v8(trainer=self.trainer,
                manifest=self.plan.manifest_sha256,stage=self.plan.stage,actors=source,
                expected_profile_sha256s=self.plan.profile_sha256s[self.cursor:end],
                max_grad_norm=self.plan.max_grad_norm,
                gradient_audit_max_elements=gradient_audit_max_elements,
                gradient_required_routes=gradient_required_routes)
        except Exception:
            self._failed=True
            raise
        self._cursor=end
        report["schedule_cursor"]=self.cursor
        return result,report

    def save(self,path):
        self._check()
        if not 1<=self.cursor<=len(self.plan.profile_sha256s):
            raise ValueError("FACTORY_RESUME_PROGRESS_DOMAIN")
        t=self.trainer
        state=dict(t.model.state_dict())
        if not all(isinstance(v,torch.Tensor) and _finite(v) for v in state.values()):
            raise ValueError("FACTORY_RESUME_MODEL_NONFINITE")
        opt=t.optimizer.state_dict()
        _validate_optimizer(opt,opt,t.optimizer,t.global_step)
        payload=dict(identity=self._identity,cursor=self.cursor,optimizer_steps=t.global_step,model=state,optimizer=opt,
            cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()
                if self.device.type=="cuda" else [])
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix="native-v8-",suffix=".pt",delete=False) as f:
            temporary=Path(f.name)
        try:
            with open(temporary,"wb") as f:
                torch.save(payload,f);f.flush();os.fsync(f.fileno())
            digest=_file_sha(temporary)
            os.replace(temporary,path)
        finally:temporary.unlink(missing_ok=True)
        return digest

    def restore(self,path,*,expected_sha256):
        self._check();t=self.trainer
        if self.cursor or t.optimizer.state or not _pin(expected_sha256) or _file_sha(path)!=expected_sha256:
            raise ValueError("FACTORY_RESUME_FILE_OR_DESTINATION")
        payload=torch.load(path,map_location="cpu",weights_only=True)
        if type(payload) is not dict or payload.get("identity")!=self._identity:
            raise ValueError("FACTORY_RESUME_IDENTITY_DRIFT")
        cursor=payload.get("cursor")
        if type(cursor) is not int or not 1<=cursor<=len(self.plan.profile_sha256s):
            raise ValueError("FACTORY_RESUME_PROGRESS_DOMAIN")
        optimizer_steps=self.plan.optimizer_steps_at(cursor)
        if payload.get("optimizer_steps",cursor)!=optimizer_steps:
            raise ValueError("FACTORY_RESUME_OPTIMIZER_CLOCK_DRIFT")
        state=payload.get("model");current=t.model.state_dict()
        if (type(state) is not dict or set(state)!=set(current)
                or any(not isinstance(v,torch.Tensor) or v.shape!=current[k].shape
                       or v.dtype!=current[k].dtype or not _finite(v) for k,v in state.items())):
            raise ValueError("FACTORY_RESUME_MODEL_ABI")
        _validate_optimizer(payload["optimizer"],t.optimizer.state_dict(),t.optimizer,optimizer_steps)
        cpu=payload.get("cpu_rng");cuda=payload.get("cuda_rng")
        def rng_domain(v,reference):
            return isinstance(v,torch.Tensor) and v.device.type=="cpu" and v.dtype==torch.uint8 and v.shape==reference.shape
        if not rng_domain(cpu,torch.get_rng_state()) or type(cuda) is not list or len(cuda)!=self._identity["cuda_devices"]:
            raise ValueError("FACTORY_RESUME_RNG_DOMAIN")
        # Validate RNG byte payload using isolated generators first.
        torch.Generator(device="cpu").set_state(cpu)
        for i,v in enumerate(cuda):
            if not rng_domain(v,torch.cuda.get_rng_state(i)):
                raise ValueError("FACTORY_RESUME_RNG_DOMAIN")
            torch.Generator(device=f"cuda:{i}").set_state(v)
        try:
            t.model.load_state_dict(state,strict=True)
            t.optimizer.load_state_dict(payload["optimizer"])
            t.model.zero_grad(set_to_none=True)
            torch.set_rng_state(cpu)
            if cuda:torch.cuda.set_rng_state_all(cuda)
            t.global_step=optimizer_steps;self._cursor=cursor
        except Exception:
            self._failed=True
            raise
        return cursor
