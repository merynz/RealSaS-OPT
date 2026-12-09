from __future__ import annotations

"""Native Stage B semantic diffusion fine-tuning, candidate training policy.

Uses the actual StdGEN image-conditioning method and rowwise UNet. Published
StdGEN++ LR and resolutions; unpublished training details use documented Era3D
ancestry. Never accepts generated completions as training truth.
"""
from dataclasses import dataclass,asdict
from pathlib import Path
import copy
import os
import torch
from torch import Tensor
import torch.nn.functional as F

from .realsas_native_stage_b_reference_v1 import (
    NativeStageBReferenceV1, pack_reference, qualify_native_stage_b_bank_v1,
    STAGE, _sha, _file_sha, digest_json, stage_b_reference_hw_v1, CANONICAL_INPUT_POLICY,
)

from .reference_framing_policy_v8 import (
    SQUARE_INPUT_POLICY,stage_b_registry_framing_v8,required_stage_b_levels_v8,
    require_reference_framing_v8,
)
from .realsas_stageab_source_court_v2 import AUTHORITY

SCHEMA="BUSTED.NativeStageBOptimizer.v1"
TASK_SCHEMA="BUSTED.NativeStageBTask.v1"
POLICY="ERA3D_ANCESTOR_TARGET_AWARE_MIN_SNR5_WHOLE_ACTOR_CFG_SHARED_TIMESTEP_REFERENCE_CROP_V3"


@dataclass(frozen=True)
class NativeStageBBatchV1:
    key:str
    canonical_front_rgb:Tensor
    canonical_rgb:Tensor
    rgb:Tensor
    normal_encoded_rgb:Tensor
    alpha:Tensor
    valid:Tensor
    target_cameras:Tensor


@dataclass(frozen=True)
class NativeStageBPlanV1:
    steps:tuple[int,int,int]
    actors_per_update:int
    seed:int=42
    def validate(self):
        if (type(self.steps) is not tuple or len(self.steps)!=3
            or any(type(n) is not int or n<1 for n in self.steps)
            or type(self.actors_per_update) is not int or self.actors_per_update<1):
            raise ValueError("NATIVE_B_PLAN")
        return self
    def resolution(self,step):
        if not 0<=step<sum(self.steps):
            raise ValueError("NATIVE_B_CURRICULUM_COMPLETE")
        return 512 if step<self.steps[0] else 768 if step<sum(self.steps[:2]) else 1024


def stage_b_cfg_masks_v1(p,drop_rate=.05):
    # Same actor-wide dropout for all six cameras and both modalities.
    if p.ndim!=1 or not bool(((p>=0)&(p<1)).all()):
        raise ValueError("NATIVE_B_CFG_PROBABILITY")
    image=~((p>=drop_rate)&(p<3*drop_rate))
    clip=~(p<2*drop_rate)
    return tuple(torch.cat((m.repeat_interleave(6),m.repeat_interleave(6))) for m in (image,clip))


def stage_b_min_snr_loss_v1(pred,target,timesteps,alphas,*,prediction_type):
    if (pred.shape!=target.shape or pred.ndim<2 or len(pred)<1
        or timesteps.shape!=(len(pred),) or timesteps.dtype!=torch.long
        or alphas.ndim!=1 or len(alphas)<1
        or bool(((timesteps<0)|(timesteps>=len(alphas))).any())):
        raise ValueError("NATIVE_B_DENOISING_SHAPE")
    a=alphas.to(device=pred.device,dtype=torch.float32)[timesteps.to(pred.device)]
    if not bool((torch.isfinite(a)&(a>=0)&(a<=1)).all()):
        raise ValueError("NATIVE_B_ALPHA_DOMAIN")
    # min(SNR,5)/SNR for epsilon, min(SNR,5)/(SNR+1) for velocity.
    # Evaluate algebraically in alpha space, including zero-terminal SNR.
    # epsilon weight tends to one at SNR=0, velocity to zero.
    capped=torch.minimum(a,5*(1-a))
    if prediction_type=="epsilon":
        weight=torch.where(a<=5*(1-a),torch.ones_like(a),capped/a.clamp_min(1e-12))
    elif prediction_type=="v_prediction":
        weight=capped
    else:
        raise ValueError("NATIVE_B_PREDICTION_TYPE")
    return ((pred.float()-target.float()).square().flatten(1).mean(1)*weight).mean()


def native_stage_b_objective_v1(model,batch,*,scheduler,level,generator):
    if type(level) is not int or level not in (0,1,2):
        raise ValueError("NATIVE_B_LEVEL")
    pipe=model.pipeline
    dev=next(pipe.unet.parameters()).device
    images,prompts=pack_reference(batch.canonical_rgb,*model.prompts)
    images=images.to(dev,dtype=pipe.vae.dtype)
    prompts=prompts.to(dev,dtype=pipe.vae.dtype)
    with torch.no_grad():
        target_class=F.one_hot(torch.tensor([level],device=dev),4).repeat_interleave(256,dim=1).to(images.dtype)
        embeddings,source=pipe._encode_image(images,dev,1,False,
                          noise_level=0,class_targets=[target_class],generator=generator)
        labels=embeddings[0]
        target=torch.cat((batch.normal_encoded_rgb.flatten(0,1),batch.rgb.flatten(0,1)))
        latent=pipe.vae.encode(target.to(images)*2-1).latent_dist.sample(generator=generator)*pipe.vae.config.scaling_factor
        if labels.shape!=(12,2048) or source.shape!=latent.shape:
            raise ValueError("NATIVE_B_CONDITIONING_GRAPH")
        noise=torch.randn(latent.shape,device=dev,dtype=latent.dtype,generator=generator)
        t=torch.randint(scheduler.config.num_train_timesteps,(1,),device=dev,generator=generator).expand(12).clone()
        noisy=scheduler.add_noise(latent,noise,t)
        im,cl=stage_b_cfg_masks_v1(torch.rand((1,),device=dev,generator=generator))
        source=source*im[:,None,None,None]
        labels=labels*cl[:,None]
        x=torch.cat((noisy,source),1)
        if scheduler.config.prediction_type=="epsilon":
            target=noise
        elif scheduler.config.prediction_type=="v_prediction":
            target=scheduler.get_velocity(latent,noise,t)
        else:
            raise ValueError("NATIVE_B_PREDICTION_TYPE")
    pred=pipe.unet(x,t,encoder_hidden_states=prompts,class_labels=labels,return_dict=False)[0]
    return stage_b_min_snr_loss_v1(pred,target,t,scheduler.alphas_cumprod,
                                    prediction_type=scheduler.config.prediction_type)


class NativeStageBOptimizerV1:
    stage=STAGE
    amp_dtype="FP16"

    def __init__(self,model,plan,*,registry,manifest_sha256):
        from diffusers import DDPMScheduler
        from diffusers.training_utils import EMAModel
        if type(model) is not NativeStageBReferenceV1 or not _sha(manifest_sha256):
            raise ValueError("NATIVE_B_TRAINER_IDENTITY")
        self.plan=plan.validate()
        self.model=model
        self.registry=copy.deepcopy(dict(registry))
        self.manifest=manifest_sha256
        self.dataset_manifest_sha256=manifest_sha256
        self.source_registry_sha256=digest_json(self.registry)
        from .reference_pose_policy_v8 import reference_registry_policy_v8
        self.reference_pose_policy=reference_registry_policy_v8(self.registry,stage=STAGE,manifest=manifest_sha256)
        self.canonical_input_policy=stage_b_registry_framing_v8(self.registry,manifest=manifest_sha256,stage=STAGE)
        self.required_levels=required_stage_b_levels_v8(self.registry,manifest=manifest_sha256,
            stage=STAGE,authority=AUTHORITY,policy=self.canonical_input_policy)
        self.pretrained_source_sha256=model.ancestor_sha256
        self.gradient_accumulation_steps=plan.actors_per_update
        if not 1<=self.gradient_accumulation_steps<=32:
            raise ValueError("NATIVE_B_ACCUMULATION_POLICY")
        pipe=model.pipeline
        self.device=next(pipe.unet.parameters()).device
        if self.device.type!="cuda" or getattr(pipe.unet.config,"regress_elevation",False) or getattr(pipe.unet.config,"regress_focal_length",False):
            raise ValueError("NATIVE_B_ORTHOGRAPHIC_ANCESTOR_REQUIRED")
        # No invented pose targets. Candidate fixed orthographic graph only.
        for m in (pipe.vae,pipe.image_encoder,pipe.text_encoder,pipe.image_normalizer):
            m.eval().requires_grad_(False)
        pipe.unet.float().requires_grad_(True).train()
        pipe.unet.enable_gradient_checkpointing()
        self.scheduler=DDPMScheduler.from_config(pipe.scheduler.config)
        s=self.scheduler.config
        if (s.num_train_timesteps!=1000 or s.beta_schedule!="linear"
            or abs(s.beta_start-.00085)>1e-9 or abs(s.beta_end-.012)>1e-9
            or s.prediction_type not in ("epsilon","v_prediction")):
            raise ValueError("NATIVE_B_ANCESTOR_SCHEDULE_DRIFT")
        self.params=dict(pipe.unet.named_parameters())
        self.optimizer_binding=digest_json([(n,list(p.shape),str(p.dtype)) for n,p in self.params.items()])
        self.training_noise_schedule_sha256=digest_json(dict(s))
        self.optimizer=torch.optim.AdamW(self.params.values(),lr=5e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
        self.ema=EMAModel(self.params.values())
        self.ema.to(self.device)
        self.scaler=torch.cuda.amp.GradScaler()
        self.generator=torch.Generator(device=self.device).manual_seed(plan.seed)
        self.step=0
        self.identity=dict(schema=SCHEMA,stage=STAGE,policy=POLICY,plan=asdict(plan),
              registry_sha256=digest_json(self.registry),manifest_sha256=self.manifest,
              ancestor_sha256=model.ancestor_sha256,scheduler=dict(s),
              optimizer="ADAMW_FP16_EMA",lr=5e-5,optimizer_binding=self.optimizer_binding,
              canonical_input_policy=self.canonical_input_policy,reference_pose_policy=self.reference_pose_policy)
        if self.canonical_input_policy==SQUARE_INPUT_POLICY:
            self.identity["required_levels"]=list(self.required_levels)
        self.objective_policy_sha256=digest_json(self.identity)
        self.level_steps=[0,0,0]

    def assert_pilot_batch_source_asset_v1(self,batch,expected_source_asset_sha256):
        row=self.registry.get(batch.key,{})
        if (not _sha(expected_source_asset_sha256) or row.get("source_asset_sha256")!=expected_source_asset_sha256
            or row.get("dataset_manifest_sha256")!=self.manifest or row.get("stage")!=STAGE
            or row.get("split")!="TRAIN"):
            raise ValueError("NATIVE_B_PILOT_ASSET_DRIFT")

    def train_step(self,batch):
        return self.train_update([batch])

    def train_accumulated_step_v1(self,batches,*,observe):
        return self.train_update(list(batches),observe=observe)

    def train_update(self,batches,*,observe=None):
        if len(batches)!=self.plan.actors_per_update:
            raise ValueError("NATIVE_B_ACCUMULATION")
        res=self.plan.resolution(self.step)
        levels=[]
        for b in batches:
            if type(b) is not NativeStageBBatchV1 or tuple(b.canonical_rgb.shape[-2:])!=stage_b_reference_hw_v1(res,policy=self.canonical_input_policy):
                raise ValueError("NATIVE_B_CURRICULUM_RESOLUTION")
            qualify_native_stage_b_bank_v1(registry=self.registry,key=b.key,
                **{k:getattr(b,k) for k in ("canonical_front_rgb","canonical_rgb","rgb","normal_encoded_rgb","alpha","valid","target_cameras")})
            row=self.registry[b.key]
            if row.get("dataset_manifest_sha256")!=self.manifest or row.get("split")!="TRAIN":
                raise ValueError("NATIVE_B_SOURCE_SPLIT")
            levels.append(row["semantic_level"])
        self.optimizer.zero_grad(set_to_none=True)
        losses=[]
        for b,level in zip(batches,levels):
            with torch.autocast("cuda",dtype=torch.float16):
                loss=native_stage_b_objective_v1(self.model,b,scheduler=self.scheduler,
                                                 level=level,generator=self.generator)
            if not bool(torch.isfinite(loss)):
                raise RuntimeError("NATIVE_B_NONFINITE_LOSS")
            self.scaler.scale(loss/len(batches)).backward()
            losses.append(loss.detach().float())
        self.scaler.unscale_(self.optimizer)
        if not any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum()>0) for p in self.params.values()):
            raise RuntimeError("NATIVE_B_NO_GRADIENT")
        if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in self.params.values()):
            raise RuntimeError("NATIVE_B_GRADIENT_HOLD")
        norm=float(torch.nn.utils.clip_grad_norm_(self.params.values(),1.,error_if_nonfinite=True))
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.ema.step(self.params.values())
        self.step+=1
        for level in levels:self.level_steps[level]+=1
        if observe is not None:
            return [observe(dict(loss=value,step=self.step,resolution=res),i+1) for i,value in enumerate(losses)],norm
        return dict(loss=torch.stack(losses).mean(),step=self.step,resolution=res)

    def _save(self,path,data):
        p=Path(path)
        tmp=p.with_name(p.name+".tmp")
        torch.save(data,tmp)
        os.replace(tmp,p)
        return _file_sha(p)

    def save(self,path,*,cursor):
        return self._save(path,dict(identity=self.identity,step=self.step,cursor=cursor,level_steps=self.level_steps,
           unet=self.model.pipeline.unet.state_dict(),optimizer=self.optimizer.state_dict(),
           ema=self.ema.state_dict(),scaler=self.scaler.state_dict(),rng=self.generator.get_state(),
           cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))

    def resume(self,path,*,expected_sha256):
        if self.step or _file_sha(Path(path))!=expected_sha256:
            raise ValueError("NATIVE_B_RESUME_FILE")
        d=torch.load(path,map_location="cpu",weights_only=True)
        if d.get("identity")!=self.identity or not 0<=d["step"]<=sum(self.plan.steps):
            raise ValueError("NATIVE_B_RESUME_IDENTITY")
        coverage=d.get("level_steps")
        if (type(coverage) is not list or len(coverage)!=3 or any(type(v) is not int or v<0 for v in coverage)
            or sum(coverage)!=d["step"]*self.plan.actors_per_update):
            raise ValueError("NATIVE_B_RESUME_LEVEL_COVERAGE")
        self.model.pipeline.unet.load_state_dict(d["unet"],strict=True)
        self.optimizer.load_state_dict(d["optimizer"])
        self.ema.load_state_dict(d["ema"]);self.ema.to(self.device)
        self.scaler.load_state_dict(d["scaler"])
        self.generator.set_state(d["rng"])
        torch.set_rng_state(d["cpu_rng"]);torch.cuda.set_rng_state_all(d["cuda_rng"])
        self.step=d["step"]
        self.level_steps=list(coverage)
        return d["cursor"]

    def save_resume_checkpoint(self,path):
        return self.save(path,cursor=None)

    def load_resume_checkpoint(self,path,*,expected_sha256):
        return self.resume(path,expected_sha256=expected_sha256)

    def export_trained_task_weights(self,path):
        return self.export(path)

    def export(self,path):
        if self.step!=sum(self.plan.steps):
            raise ValueError("NATIVE_B_INCOMPLETE_CURRICULUM")
        if any(self.level_steps[i]<1 for i in self.required_levels):
            raise ValueError("NATIVE_B_REFERENCE_LEVEL_COVERAGE_MISSING")
        self.ema.store(self.params.values())
        try:
            self.ema.copy_to(self.params.values())
            return self._save(path,dict(schema=TASK_SCHEMA,identity=self.identity,
                trained_steps=self.step,level_steps=self.level_steps,unet=self.model.pipeline.unet.state_dict(),
                product_release_qualified=False))
        finally:
            self.ema.restore(self.params.values())


def load_native_stage_b_task_v1(model,path,*,expected_sha256,manifest_sha256,expected_reference_pose_policy=None,
        expected_canonical_input_policy=CANONICAL_INPUT_POLICY):
    if not _sha(expected_sha256) or _file_sha(Path(path))!=expected_sha256:
        raise ValueError("NATIVE_B_TASK_FILE")
    d=torch.load(path,map_location="cpu",weights_only=True)
    identity=d.get("identity",{})
    from .reference_pose_policy_v8 import LEGACY_REFERENCE_POLICY,require_checkpoint_reference_policy_v8
    pose_policy=require_checkpoint_reference_policy_v8(identity,LEGACY_REFERENCE_POLICY if expected_reference_pose_policy is None else expected_reference_pose_policy)
    input_policy=require_reference_framing_v8(expected_canonical_input_policy)
    required=identity.get("required_levels",[0,1,2])
    if (type(required) is not list or not required or required[0]!=0
            or any(type(i) is not int or not 0<=i<3 for i in required)
            or required!=sorted(set(required))
            or (input_policy==CANONICAL_INPUT_POLICY and required!=[0,1,2])
            or (input_policy==SQUARE_INPUT_POLICY and "required_levels" not in identity)):
        raise ValueError("NATIVE_B_TASK_LEVEL_POLICY")
    if (d.get("schema")!=TASK_SCHEMA or identity.get("schema")!=SCHEMA
        or identity.get("ancestor_sha256")!=model.ancestor_sha256
        or identity.get("manifest_sha256")!=manifest_sha256 or identity.get("policy")!=POLICY
        or identity.get("canonical_input_policy")!=input_policy
        or type(d.get("trained_steps")) is not int or d["trained_steps"]<3
        or d["trained_steps"]!=sum(identity["plan"]["steps"])
        or type(d.get("level_steps")) is not list or len(d["level_steps"])!=3
        or any(type(v) is not int or v<0 for v in d["level_steps"])
        or any(d["level_steps"][i]<1 for i in required)
        or any(d["level_steps"][i]!=0 for i in range(3) if i not in required)
        or sum(d["level_steps"])!=d["trained_steps"]*identity["plan"]["actors_per_update"]
        or d.get("product_release_qualified") is not False):
        raise ValueError("NATIVE_B_TASK_IDENTITY")
    model.pipeline.unet.load_state_dict(d["unet"],strict=True)
    model.pipeline.unet.to(dtype=torch.float16).eval()
    model._verified_native_stage_b_task_sha256=expected_sha256
    model._verified_reference_pose_policy=pose_policy
    model._verified_stage_b_canonical_input_policy=input_policy
    model._verified_stage_b_trained_levels=tuple(i for i,n in enumerate(d["level_steps"]) if n>0)
    return expected_sha256
