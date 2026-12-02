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
    STAGE, _sha, _file_sha, digest_json,
)

SCHEMA="BUSTED.NativeStageBOptimizer.v1"
TASK_SCHEMA="BUSTED.NativeStageBTask.v1"
POLICY="ERA3D_ANCESTOR_MIN_SNR5_WHOLE_ACTOR_CFG_DROPOUT_MULTICLASS_V1"


@dataclass(frozen=True)
class NativeStageBBatchV1:
    key:str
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


def stage_b_min_snr_loss_v1(pred,target,timesteps,alphas):
    if pred.shape!=target.shape or timesteps.shape!=(len(pred),):
        raise ValueError("NATIVE_B_DENOISING_SHAPE")
    a=alphas.to(device=pred.device,dtype=torch.float32)[timesteps]
    snr=a/(1-a).clamp_min(1e-12)
    weight=torch.minimum(snr,torch.full_like(snr,5.))/snr.clamp_min(1e-12)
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
        t=torch.randint(scheduler.config.num_train_timesteps,(2,),device=dev,generator=generator).repeat_interleave(6)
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
    return stage_b_min_snr_loss_v1(pred,target,t,scheduler.alphas_cumprod)


class NativeStageBOptimizerV1:
    def __init__(self,model,plan,*,registry,manifest_sha256):
        from diffusers import DDPMScheduler
        from diffusers.training_utils import EMAModel
        if type(model) is not NativeStageBReferenceV1 or not _sha(manifest_sha256):
            raise ValueError("NATIVE_B_TRAINER_IDENTITY")
        self.plan=plan.validate()
        self.model=model
        self.registry=copy.deepcopy(dict(registry))
        self.manifest=manifest_sha256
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
            or abs(s.beta_start-.00085)>1e-9 or abs(s.beta_end-.012)>1e-9):
            raise ValueError("NATIVE_B_ANCESTOR_SCHEDULE_DRIFT")
        self.params=dict(pipe.unet.named_parameters())
        self.optimizer=torch.optim.AdamW(self.params.values(),lr=5e-5,betas=(.9,.999),eps=1e-8,weight_decay=.01)
        self.ema=EMAModel(self.params.values())
        self.ema.to(self.device)
        self.scaler=torch.cuda.amp.GradScaler()
        self.generator=torch.Generator(device=self.device).manual_seed(plan.seed)
        self.step=0
        self.identity=dict(schema=SCHEMA,stage=STAGE,policy=POLICY,plan=asdict(plan),
              registry_sha256=digest_json(self.registry),manifest_sha256=self.manifest,
              ancestor_sha256=model.ancestor_sha256,scheduler=dict(s),
              optimizer="ADAMW_FP16_EMA",lr=5e-5)

    def train_update(self,batches):
        if len(batches)!=self.plan.actors_per_update:
            raise ValueError("NATIVE_B_ACCUMULATION")
        res=self.plan.resolution(self.step)
        levels=[]
        for b in batches:
            if type(b) is not NativeStageBBatchV1 or max(b.canonical_rgb.shape[-2:])!=res:
                raise ValueError("NATIVE_B_CURRICULUM_RESOLUTION")
            qualify_native_stage_b_bank_v1(registry=self.registry,key=b.key,
                **{k:getattr(b,k) for k in ("canonical_rgb","rgb","normal_encoded_rgb","alpha","valid","target_cameras")})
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
            losses.append(float(loss.detach()))
        self.scaler.unscale_(self.optimizer)
        if not any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum()>0) for p in self.params.values()):
            raise RuntimeError("NATIVE_B_NO_GRADIENT")
        if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in self.params.values()):
            raise RuntimeError("NATIVE_B_GRADIENT_HOLD")
        torch.nn.utils.clip_grad_norm_(self.params.values(),1.,error_if_nonfinite=True)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.ema.step(self.params.values())
        self.step+=1
        return dict(loss=sum(losses)/len(losses),step=self.step,resolution=res)

    def _save(self,path,data):
        p=Path(path)
        tmp=p.with_name(p.name+".tmp")
        torch.save(data,tmp)
        os.replace(tmp,p)
        return _file_sha(p)

    def save(self,path,*,cursor):
        return self._save(path,dict(identity=self.identity,step=self.step,cursor=cursor,
           unet=self.model.pipeline.unet.state_dict(),optimizer=self.optimizer.state_dict(),
           ema=self.ema.state_dict(),scaler=self.scaler.state_dict(),rng=self.generator.get_state(),
           cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))

    def resume(self,path,*,expected_sha256):
        if self.step or _file_sha(Path(path))!=expected_sha256:
            raise ValueError("NATIVE_B_RESUME_FILE")
        d=torch.load(path,map_location="cpu",weights_only=True)
        if d.get("identity")!=self.identity or not 0<=d["step"]<=sum(self.plan.steps):
            raise ValueError("NATIVE_B_RESUME_IDENTITY")
        self.model.pipeline.unet.load_state_dict(d["unet"],strict=True)
        self.optimizer.load_state_dict(d["optimizer"])
        self.ema.load_state_dict(d["ema"]);self.ema.to(self.device)
        self.scaler.load_state_dict(d["scaler"])
        self.generator.set_state(d["rng"])
        torch.set_rng_state(d["cpu_rng"]);torch.cuda.set_rng_state_all(d["cuda_rng"])
        self.step=d["step"]
        return d["cursor"]

    def export(self,path):
        if self.step!=sum(self.plan.steps):
            raise ValueError("NATIVE_B_INCOMPLETE_CURRICULUM")
        self.ema.store(self.params.values())
        try:
            self.ema.copy_to(self.params.values())
            return self._save(path,dict(schema=TASK_SCHEMA,identity=self.identity,
                trained_steps=self.step,unet=self.model.pipeline.unet.state_dict(),
                product_release_qualified=False))
        finally:
            self.ema.restore(self.params.values())


def load_native_stage_b_task_v1(model,path,*,expected_sha256,manifest_sha256):
    if not _sha(expected_sha256) or _file_sha(Path(path))!=expected_sha256:
        raise ValueError("NATIVE_B_TASK_FILE")
    d=torch.load(path,map_location="cpu",weights_only=True)
    identity=d.get("identity",{})
    if (d.get("schema")!=TASK_SCHEMA or identity.get("schema")!=SCHEMA
        or identity.get("ancestor_sha256")!=model.ancestor_sha256
        or identity.get("manifest_sha256")!=manifest_sha256 or identity.get("policy")!=POLICY
        or type(d.get("trained_steps")) is not int or d["trained_steps"]<3
        or d["trained_steps"]!=sum(identity["plan"]["steps"])
        or d.get("product_release_qualified") is not False):
        raise ValueError("NATIVE_B_TASK_IDENTITY")
    model.pipeline.unet.load_state_dict(d["unet"],strict=True)
    model.pipeline.unet.to(dtype=torch.float16).eval()
    return expected_sha256
