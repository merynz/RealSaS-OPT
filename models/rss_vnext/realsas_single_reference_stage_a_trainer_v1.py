from __future__ import annotations

"""Reference-shaped Stage A pilot adapter; actual source-qualified updates.

No legacy paired-SDXL artifact may satisfy this profile. Exact published
curriculum LR is preserved; unpublished step counts and optimizer/dropout
parameters are explicit review inputs. Native GPU execution remains gated.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
from types import MappingProxyType
import json, math, os, tempfile
import torch

from .realsas_single_reference_stage_a_v1 import (
    STAGE, NativeSingleReferenceCanonicalizerV1, SingleReferenceSourceBatchV1,NATIVE_ALPHA_POLICY,
    curriculum_lr_v1, qualified_stage_a_update_v1, scheduler_identity_v1,
)
from .realsas_stageab_source_court_v2 import digest_stageab_registry_v2

SCHEMA="BUSTED.NativeSingleReferenceStageAOptimizer.v1"
TASK_SCHEMA="BUSTED.NativeSingleReferenceStageATaskWeights.v1"
RGBA_TASK_SCHEMA="BUSTED.NativeSingleReferenceStageARGBATaskWeights.v2"

def _digest(x):
    return sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def _file_sha(path):
    h=sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
    return h.hexdigest()

@dataclass(frozen=True)
class NativeStageACurriculumV1:
    # Stage durations are deliberately REQUIRED, not fabricated reference facts.
    steps_at_resolution: tuple[int,int,int]
    image_dropout_probability: float
    adam_betas: tuple[float,float]
    weight_decay: float
    adam_epsilon: float
    seed: int
    amp_dtype: str
    training_recipe_review_sha256: str

    def validate(self):
        if (type(self.steps_at_resolution) is not tuple or len(self.steps_at_resolution)!=3
            or any(type(n) is not int or not 1<=n<=10_000_000 for n in self.steps_at_resolution)
            or type(self.image_dropout_probability) not in (float,int)
            or not 0<=self.image_dropout_probability<1
            or type(self.adam_betas) is not tuple or len(self.adam_betas)!=2
            or any(type(x) not in (float,int) or not 0<=x<1 for x in self.adam_betas)
            or type(self.weight_decay) not in (float,int) or not 0<=self.weight_decay<=1
            or type(self.adam_epsilon) not in (float,int) or not 0<self.adam_epsilon<=1e-2
            or type(self.seed) is not int or not 0<=self.seed<2**63
            or self.amp_dtype not in ("BF16","FP32")
            or not _sha(self.training_recipe_review_sha256)):
            raise ValueError("NATIVE_A_CURRICULUM_POLICY")

    @property
    def total_steps(self):
        self.validate()
        return sum(self.steps_at_resolution)

    @property
    def digest(self):
        self.validate()
        return _digest({"schema":SCHEMA,**asdict(self),"resolution_order":[512,768,1024],
                        "learning_rates":[5e-5,1e-5,1e-5],"optimizer":"AdamW",
                        "reference_noise":"CLEAN","warmup_steps":0})

    def resolution_at(self,step):
        if type(step) is not int or not 0<=step<self.total_steps:
            raise ValueError("NATIVE_A_CURRICULUM_FINISHED")
        for resolution,n in zip((512,768,1024),self.steps_at_resolution):
            if step<n:return resolution
            step-=n
        raise AssertionError("unreachable")

def _atomic_torch_save(payload,path):
    path=Path(path)
    if path.is_symlink():raise ValueError("NATIVE_A_CHECKPOINT_SYMLINK")
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix="native-a-",suffix=".pt",delete=False) as f:
        tmp=Path(f.name)
    try:
        torch.save(payload,tmp)
        os.replace(tmp,path)
    finally:tmp.unlink(missing_ok=True)
    return _file_sha(path)

def _trainable(model):
    return {n:p for n,p in model.named_parameters() if p.requires_grad}

def _tensor_snapshot(model):
    # Both UNets include the native unused frozen projection, because it
    # was initialized independently when the base graph was expanded.
    return {prefix+"."+k:v.detach().cpu().contiguous()
            for prefix,module in model.task_modules()
            for k,v in module.state_dict().items()}

def _validate_task_tensors(model,tensors):
    expected={prefix+"."+k:v for prefix,module in
              model.task_modules()
              for k,v in module.state_dict().items()}
    if type(tensors) is not dict or set(tensors)!=set(expected):
        raise ValueError("NATIVE_A_TASK_TENSOR_KEYS")
    for k,v in tensors.items():
        if (not isinstance(v,torch.Tensor) or v.shape!=expected[k].shape
            or v.dtype!=expected[k].dtype or not bool(torch.isfinite(v).all())):
            raise ValueError("NATIVE_A_TASK_TENSOR_DOMAIN:"+k)

def _load_task_tensors(model,tensors):
    _validate_task_tensors(model,tensors)
    for prefix,module in model.task_modules():
        module.load_state_dict({k[len(prefix)+1:]:v for k,v in tensors.items()
                               if k.startswith(prefix+".")},strict=True)

@dataclass(frozen=True)
class NativeStageAStepV1:
    total_loss: torch.Tensor
    gradient_norms: dict
    step: int
    resolution: int
    learning_rate: float

class NativeStageAOptimizerV1:
    stage=STAGE

    def __init__(self,*,model,training_scheduler,source_manifest_sha256,trusted_source_registry,curriculum):
        if type(model) is not NativeSingleReferenceCanonicalizerV1 or type(curriculum) is not NativeStageACurriculumV1:
            raise ValueError("NATIVE_A_TRAINER_TYPE")
        curriculum.validate()
        ancestor=getattr(model,"_verified_native_stage_a_ancestor_sha256",None)
        schedule=scheduler_identity_v1(training_scheduler)
        if (not _sha(ancestor) or not _sha(source_manifest_sha256)
            or getattr(model,"_verified_native_training_scheduler_sha256",None)!=schedule):
            raise ValueError("NATIVE_A_TRAINER_ANCESTOR")
        self.model=model
        self.scheduler=training_scheduler
        self.curriculum=curriculum
        self.dataset_manifest_sha256=source_manifest_sha256
        # Deep snapshot, so nested external receipt mutation cannot drift the trainer.
        rows=json.loads(json.dumps(trusted_source_registry,allow_nan=False))
        self.trusted_source_registry=MappingProxyType({k:MappingProxyType(v) for k,v in rows.items()})
        self.source_registry_sha256=digest_stageab_registry_v2(rows)
        from .reference_pose_policy_v8 import reference_registry_policy_v8
        self.reference_pose_policy=reference_registry_policy_v8(rows,stage=STAGE,manifest=source_manifest_sha256)
        from .reference_framing_policy_v8 import stage_b_registry_framing_v8,reference_framing_fields_v8
        self.canonical_input_policy=stage_b_registry_framing_v8(rows,manifest=source_manifest_sha256,stage=STAGE)
        if not any(v.get("stage")==STAGE and v.get("pose_policy")==self.reference_pose_policy
                   and v.get("split")=="TRAIN"
                   and v.get("dataset_manifest_sha256")==source_manifest_sha256
                   and v.get("source_to_canonical_pose_relation")=="NONIDENTITY_POSE_TRANSFER"
                   for v in rows.values()):
            raise ValueError("NATIVE_A_NO_NONIDENTITY_POSE_TRAINING_SOURCE")
        self.pretrained_source_sha256=ancestor
        self.training_noise_schedule_sha256=schedule
        self.device=next(model.parameters()).device
        self.amp_dtype=curriculum.amp_dtype
        if self.amp_dtype=="BF16" and (self.device.type!="cuda" or not torch.cuda.is_bf16_supported()):
            raise ValueError("NATIVE_A_BF16_DEVICE")
        named=_trainable(model)
        prefixes=tuple(n+"." for n,_ in model.task_modules())
        if (not named or any(not n.startswith(prefixes) for n in named)
            or any(p.dtype!=torch.float32 or p.device!=self.device for p in named.values())):
            raise ValueError("NATIVE_A_TRAINABLE_OWNERSHIP")
        self.optimizer_binding=_digest([(n,list(p.shape),str(p.dtype)) for n,p in named.items()])
        self.optimizer=torch.optim.AdamW(list(named.values()),lr=curriculum_lr_v1(512),
            betas=curriculum.adam_betas,eps=curriculum.adam_epsilon,weight_decay=curriculum.weight_decay)
        self.generator=torch.Generator(device=self.device).manual_seed(curriculum.seed)
        self.step=0
        self.nonidentity_pose_steps={512:0,768:0,1024:0}
        self._identity={"schema":SCHEMA,"stage":STAGE,"manifest_sha256":source_manifest_sha256,
            "source_registry_sha256":self.source_registry_sha256,"ancestor_sha256":ancestor,
            "training_noise_schedule_sha256":schedule,"optimizer_binding":self.optimizer_binding,
            "curriculum_sha256":curriculum.digest,"amp_dtype":self.amp_dtype,
            "device_type":self.device.type,"reference_pose_policy":self.reference_pose_policy,
            **reference_framing_fields_v8(self.canonical_input_policy)}
        if model.alpha_head is not None:
            sampling=getattr(model,"_verified_native_sampling_scheduler_sha256",None)
            if not _sha(sampling):
                raise ValueError("NATIVE_A_ALPHA_SAMPLER_ANCESTRY")
            self._identity.update(alpha_policy=model.alpha_training_policy,sampling_scheduler_sha256=sampling)
        self.objective_policy_sha256=_digest(self._identity)

    def assert_pilot_batch_source_asset_v1(self,batch,expected_source_asset_sha256):
        row=self.trusted_source_registry.get(batch.source_render_qualification_key)
        if (not _sha(expected_source_asset_sha256) or row is None
            or row.get("source_asset_sha256")!=expected_source_asset_sha256
            or row.get("dataset_manifest_sha256")!=self.dataset_manifest_sha256
            or row.get("stage")!=STAGE or row.get("split")!="TRAIN"):
            raise ValueError("NATIVE_A_PILOT_ASSET_DRIFT")

    def train_step(self,batch):
        if self.model.alpha_head is not None and self.model.alpha_training_policy!=self._identity["alpha_policy"]:
            raise ValueError("NATIVE_A_ALPHA_OBJECTIVE_POLICY_DRIFT")
        if type(batch) is not SingleReferenceSourceBatchV1:
            raise TypeError("NATIVE_A_BATCH_TYPE")
        batch.validate()
        resolution=self.curriculum.resolution_at(self.step)
        if (max(batch.source_rgba.shape[-2:])!=resolution
            or max(batch.target_canonical_rgba.shape[-2:])!=resolution
            or batch.source_rgba.device!=self.device):
            raise ValueError("NATIVE_A_CURRICULUM_RESOLUTION_DRIFT")
        from .realsas_stageab_source_court_v2 import qualify_stageab_training_source_v2
        qualify_stageab_training_source_v2(stage=STAGE,batch=batch,
            dataset_manifest_sha256=self.dataset_manifest_sha256,
            trusted_source_registry=self.trusted_source_registry)
        # Shape/dtype from frozen actual target VAE, not a guessed pixel ratio.
        z=self.model.latent(batch.target_canonical_rgba)
        t=torch.randint(self.scheduler.config.num_train_timesteps,(1,),device=self.device,
                        generator=self.generator)
        noise=torch.randn(z.shape,device=self.device,dtype=z.dtype,generator=self.generator)
        drop=torch.rand((1,),device=self.device,generator=self.generator)<self.curriculum.image_dropout_probability
        lr=curriculum_lr_v1(resolution)
        for g in self.optimizer.param_groups:g["lr"]=lr
        loss,audit=qualified_stage_a_update_v1(model=self.model,batch=batch,optimizer=self.optimizer,
            scheduler=self.scheduler,timesteps=t,noise=noise,
            manifest_sha256=self.dataset_manifest_sha256,registry=self.trusted_source_registry,
            drop_image=drop,amp_dtype=torch.bfloat16 if self.amp_dtype=="BF16" else None,
            return_gradient_audit=True)
        self.step+=1
        if self.trusted_source_registry[batch.source_render_qualification_key]["source_to_canonical_pose_relation"]=="NONIDENTITY_POSE_TRANSFER":
            self.nonidentity_pose_steps[resolution]+=1
        return NativeStageAStepV1(loss,audit,self.step,resolution,lr)

    def save_resume_checkpoint(self,path):
        if not 1<=self.step<=self.curriculum.total_steps:
            raise ValueError("NATIVE_A_RESUME_PROGRESS")
        return _atomic_torch_save({"identity":self._identity,"step":self.step,
            "nonidentity_pose_steps":self.nonidentity_pose_steps,
            "tensors":_tensor_snapshot(self.model),"optimizer":self.optimizer.state_dict(),
            "rng":self.generator.get_state(),"cpu_rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state_all() if self.device.type=="cuda" else []},path)

    def load_resume_checkpoint(self,path,*,expected_sha256):
        if self.step or self.optimizer.state or not _sha(expected_sha256) or _file_sha(path)!=expected_sha256:
            raise ValueError("NATIVE_A_RESUME_FILE_OR_DESTINATION")
        data=torch.load(path,map_location="cpu",weights_only=True)
        step=data.get("step")
        if (data.get("identity")!=self._identity or type(step) is not int
            or not 1<=step<=self.curriculum.total_steps
            or len(data.get("cuda_rng",[]))!=(torch.cuda.device_count() if self.device.type=="cuda" else 0)):
            raise ValueError("NATIVE_A_RESUME_IDENTITY")
        _validate_task_tensors(self.model,data["tensors"])
        # Preflight optimizer groups and tensor state shape before changing model.
        opt=data["optimizer"]; current=self.optimizer.state_dict()
        if len(opt["param_groups"])!=len(current["param_groups"]):
            raise ValueError("NATIVE_A_RESUME_OPTIMIZER_GROUPS")
        for a,b in zip(opt["param_groups"],current["param_groups"]):
            if a["params"]!=b["params"] or any(a.get(k)!=b.get(k) for k in ("betas","eps","weight_decay")):
                raise ValueError("NATIVE_A_RESUME_OPTIMIZER_GROUPS")
        by_id=dict(zip(current["param_groups"][0]["params"],_trainable(self.model).values()))
        if set(opt["state"]) - set(by_id):
            raise ValueError("NATIVE_A_RESUME_OPTIMIZER_STATE")
        for k,row in opt["state"].items():
            for n in ("exp_avg","exp_avg_sq"):
                v=row.get(n)
                if not isinstance(v,torch.Tensor) or v.shape!=by_id[k].shape or not bool(torch.isfinite(v).all()):
                    raise ValueError("NATIVE_A_RESUME_OPTIMIZER_TENSOR")
        coverage=data.get("nonidentity_pose_steps")
        # A completed optimizer step can attest pose transfer at its own
        # curriculum resolution only, never at a later resolution.
        remaining=step
        consumed={}
        for resolution,duration in zip((512,768,1024),self.curriculum.steps_at_resolution):
            consumed[resolution]=min(remaining,duration)
            remaining-=consumed[resolution]
        if (type(coverage) is not dict or set(coverage)!={512,768,1024}
            or any(type(v) is not int or not 0<=v<=consumed[k] for k,v in coverage.items())):
            raise ValueError("NATIVE_A_RESUME_POSE_COVERAGE_DRIFT")
        _load_task_tensors(self.model,data["tensors"])
        self.optimizer.load_state_dict(opt)
        self.generator.set_state(data["rng"])
        torch.set_rng_state(data["cpu_rng"])
        if self.device.type=="cuda":torch.cuda.set_rng_state_all(data["cuda_rng"])
        self.step=step
        self.nonidentity_pose_steps=dict(coverage)

    def export_trained_task_weights(self,path):
        if self.step!=self.curriculum.total_steps:
            raise ValueError("NATIVE_A_INCOMPLETE_CURRICULUM_EXPORT")
        if not all(self.nonidentity_pose_steps.values()):
            raise ValueError("NATIVE_A_POSE_TRANSFER_CURRICULUM_COVERAGE_MISSING")
        rgba=self.model.alpha_head is not None
        if rgba and self.model.alpha_training_policy!=self._identity["alpha_policy"]:
            raise ValueError("NATIVE_A_ALPHA_OBJECTIVE_POLICY_DRIFT")
        alpha_fields=({"alpha_policy":self._identity["alpha_policy"],
            "sampling_scheduler_sha256":self._identity["sampling_scheduler_sha256"]} if rgba else {})
        from .reference_framing_policy_v8 import reference_framing_fields_v8
        return _atomic_torch_save({"schema":RGBA_TASK_SCHEMA if rgba else TASK_SCHEMA,"stage":STAGE,
            **alpha_fields,**reference_framing_fields_v8(self.canonical_input_policy),
            "ancestor_sha256":self.pretrained_source_sha256,
            "curriculum_sha256":self.curriculum.digest,
            "qualified_corpus_sha256":self.dataset_manifest_sha256,
            "objective_policy_sha256":self.objective_policy_sha256,
            "reference_pose_policy":self.reference_pose_policy,
            "trained_steps":self.step,"nonidentity_pose_steps":self.nonidentity_pose_steps,
            "tensors":_tensor_snapshot(self.model),
            "product_release_qualified":False},path)

def load_native_stage_a_task_v1(*,model,path,expected_sha256,expected_curriculum_sha256,
                              expected_corpus_sha256,expected_reference_pose_policy=None,expected_canonical_input_policy=None):
    if (type(model) is not NativeSingleReferenceCanonicalizerV1
        or not all(_sha(x) for x in (expected_sha256,expected_curriculum_sha256,expected_corpus_sha256))
        or _file_sha(path)!=expected_sha256):
        raise ValueError("NATIVE_A_TASK_FILE")
    d=torch.load(path,map_location="cpu",weights_only=True)
    from .reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY,require_checkpoint_reference_policy_v8
    pose_policy=require_checkpoint_reference_policy_v8(d,LEGACY_REFERENCE_POLICY if expected_reference_pose_policy is None else expected_reference_pose_policy)
    from .reference_framing_policy_v8 import LEGACY_INPUT_POLICY,require_checkpoint_framing_v8
    framing=require_checkpoint_framing_v8(d,LEGACY_INPUT_POLICY if expected_canonical_input_policy is None else expected_canonical_input_policy)
    rgba=model.alpha_head is not None
    if (d.get("schema")!=(RGBA_TASK_SCHEMA if rgba else TASK_SCHEMA) or d.get("stage")!=STAGE
        or (rgba and (d.get("alpha_policy")!=model.alpha_training_policy
            or not _sha(d.get("sampling_scheduler_sha256"))
            or d["sampling_scheduler_sha256"]!=getattr(model,"_verified_native_sampling_scheduler_sha256",None)))
        or not _sha(getattr(model,"_verified_native_stage_a_ancestor_sha256",None))
        or d.get("ancestor_sha256")!=model._verified_native_stage_a_ancestor_sha256
        or d.get("curriculum_sha256")!=expected_curriculum_sha256
        or d.get("qualified_corpus_sha256")!=expected_corpus_sha256
        or not _sha(d.get("objective_policy_sha256"))
        or type(d.get("trained_steps")) is not int or d["trained_steps"]<3
        or type(d.get("nonidentity_pose_steps")) is not dict
        or set(d["nonidentity_pose_steps"])!={512,768,1024}
        or any(type(v) is not int or v<1 for v in d["nonidentity_pose_steps"].values())
        or sum(d["nonidentity_pose_steps"].values())>d["trained_steps"]
        or d.get("product_release_qualified") is not False):
        raise ValueError("NATIVE_A_TASK_IDENTITY")
    _load_task_tensors(model,d["tensors"])
    model.eval()
    model._verified_native_stage_a_task_sha256=expected_sha256
    model._verified_reference_pose_policy=pose_policy
    model._verified_stage_a_canonical_input_policy=framing
    model._verified_native_alpha_policy=model.alpha_training_policy if rgba else None
    return {"stage":STAGE,"task_sha256":expected_sha256,"trained_steps":d["trained_steps"],
            "product_release_qualified":False,**({"alpha_policy":model.alpha_training_policy} if rgba else {})}

