from __future__ import annotations

"""Native reference Stage1/2 training. No legacy source memory or metric SDF GT.
The published objective is retained; unpublished optimizer and phase2 freeze
choices are explicit candidate policies, not claimed upstream equivalence.
"""
from dataclasses import dataclass, asdict
from hashlib import sha256
from pathlib import Path
from typing import Mapping
import copy
import json
import os

import torch
from torch import nn, Tensor
import torch.nn.functional as F
from .reference_slrm_representation_v1 import (
    NativeSLRMRepresentationV1, PAPER_STAGE1,
    qualify_reference_slrm_conditioning_v1, file_sha256,
)
from .reference_slrm_field_v1 import ReferenceNeRFFieldV1, render_reference_rays_v1, ROLE_ORDER
from .factory_reference_layer_bank_v1 import verify_factory_layer_row_v1, digest_json
from .realsas_stageab_source_court_v2 import source_tensor_bytes_sha256_v2, AUTHORITY

SCHEMA="BUSTED.NativeSLRMNeRFTraining.v1"
RENDER_SCHEMA="BUSTED.ReferenceSLRMSourceRender.v1"
CLASS_WEIGHTS=(1.255,1.758,.913,.650)
KEEP=(ROLE_ORDER,("face","body","cloth"),("face","body"))
PHASE2_CONTINUE="CANDIDATE_STAGE2_CONTINUE_LORA_SEMANTIC"
PHASE2_UNFREEZE="EXPERIMENT_STAGE2_UNFREEZE_RGB_DENSITY"
SEMANTIC_POLICY="COMPOSITED_CLASS_MASS_NLL_VIEW_SUM_V1"
OPTIMIZER_POLICY="CANDIDATE_ADAMW_FIXED_LR_V1"


def _sha(x):
    return isinstance(x,str) and len(x)==64 and all(c in "0123456789abcdef" for c in x)


def native_render_tensor_sha256_v1(t):
    """Preserve typed labels and masks; never coerce semantic IDs to floats."""
    if not isinstance(t,Tensor):
        raise ValueError("REFERENCE_NERF_TENSOR_REQUIRED")
    if torch.is_floating_point(t):
        return source_tensor_bytes_sha256_v2(t)
    if t.dtype not in (torch.long,torch.bool):
        raise ValueError("REFERENCE_NERF_TENSOR_DTYPE")
    raw=t.detach().contiguous().cpu()
    head=json.dumps({"shape":list(raw.shape),"dtype":str(raw.dtype)},
                    sort_keys=True,separators=(",",":")).encode()
    return sha256(head+b"\0"+raw.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def reference_camera_rays_v1(c2w, intrinsics, size):
    """Pixel-center normalized intrinsics, Blender c2w, OpenCV lift convention."""
    if (c2w.ndim!=3 or c2w.shape[-2:]!=(4,4)
        or intrinsics.shape!=(len(c2w),3,3) or c2w.dtype!=torch.float32
        or intrinsics.dtype!=torch.float32 or c2w.device!=intrinsics.device
        or not bool(torch.isfinite(c2w).all() and torch.isfinite(intrinsics).all())
        or not bool((intrinsics[:,0,0]>0).all() and (intrinsics[:,1,1]>0).all())
        or type(size) is not int or size<2):
        raise ValueError("REFERENCE_NERF_RENDER_CAMERA")
    rotation=c2w[:,:3,:3]
    eye=torch.eye(3,device=c2w.device).expand_as(rotation)
    if (not torch.allclose(rotation.transpose(-1,-2)@rotation,eye,atol=1e-4,rtol=1e-4)
        or not torch.allclose(torch.linalg.det(rotation),torch.ones(len(rotation),device=c2w.device),atol=1e-4)
        or not torch.allclose(c2w[:,3],c2w.new_tensor([0,0,0,1]).expand(len(c2w),4))
        or not torch.allclose(intrinsics[:,2],intrinsics.new_tensor([0,0,1]).expand(len(c2w),3))
        or not bool((intrinsics[:,1,0]==0).all())):
        raise ValueError("REFERENCE_NERF_CAMERA_NOT_RIGID")
    a=(torch.arange(size,device=c2w.device,dtype=c2w.dtype)+.5)/size
    y,x=torch.meshgrid(a,a,indexing="ij")
    x,y=x.flatten()[None],y.flatten()[None]
    fy,fx=intrinsics[:,1,1,None],intrinsics[:,0,0,None]
    cy,cx=intrinsics[:,1,2,None],intrinsics[:,0,2,None]
    yy=(y-cy)/fy
    xx=(x-cx-intrinsics[:,0,1,None]*yy)/fx
    local=torch.stack((xx,-yy,-torch.ones_like(xx)),dim=-1)
    dirs=F.normalize(local@rotation.transpose(-1,-2),dim=-1)
    origins=c2w[:,:3,3,None].transpose(1,2).expand_as(dirs)
    return origins,dirs


@dataclass(frozen=True)
class NativeNeRFConfigV1:
    phase: int
    phase2_trainability: str
    ray_chunk: int=1024
    learning_rate: float=4e-5
    adam_betas: tuple[float,float]=(.9,.999)
    adam_eps: float=1e-8
    weight_decay: float=.01
    def validate(self):
        import math
        if (self.phase not in (1,2) or self.phase2_trainability not in (PHASE2_CONTINUE,PHASE2_UNFREEZE)
            or not 1<=self.ray_chunk<=8192 or self.learning_rate!=4e-5
            or len(self.adam_betas)!=2 or any(not 0<=v<1 for v in self.adam_betas)
            or not math.isfinite(self.adam_eps) or self.adam_eps<=0
            or not math.isfinite(self.weight_decay) or self.weight_decay<0):
            raise ValueError("REFERENCE_NERF_CONFIG")
        return self
    @property
    def size(self):
        return 192 if self.phase==1 else 144


@dataclass(frozen=True)
class NativeNeRFBatchV1:
    conditioning_rgb: Tensor             # [1,6,3,320,320]
    conditioning_camera16: Tensor        # [1,6,16]
    conditioning_key: str
    generating_checkpoint_sha256: str
    source_render_key: str
    level: int
    target_c2w: Tensor                   # [V,4,4], Blender camera-to-world
    target_intrinsics: Tensor            # [V,3,3], normalized pixel coordinates
    target_rgb: Tensor                   # [V,H,W,3], white composite
    target_alpha: Tensor                 # [V,H,W,1]
    target_semantic: Tensor              # [V,H,W], -1 background
    target_valid: Tensor                 # [V,H,W] bool, full valid baseline


class NativeNeRFModelV1(nn.Module):
    def __init__(self, representation:NativeSLRMRepresentationV1, field:ReferenceNeRFFieldV1):
        super().__init__()
        if representation.trainability_policy!=PAPER_STAGE1:
            raise ValueError("REFERENCE_NERF_REPRESENTATION_POLICY")
        self.representation=representation
        self.field=field
    def forward(self,rgb,cameras):
        return self.representation(rgb,cameras)


def load_native_nerf_model_v1(*, representation, ancestor_checkpoint):
    if file_sha256(ancestor_checkpoint)!=representation.ancestor_sha256:
        raise ValueError("REFERENCE_NERF_ANCESTOR_HASH")
    field=ReferenceNeRFFieldV1()
    checkpoint=torch.load(ancestor_checkpoint,map_location="cpu",weights_only=True)
    field.restore_ancestor(checkpoint)
    return NativeNeRFModelV1(representation,field.to(next(representation.parameters()).device))


def reference_nerf_losses_v1(pred, batch, *, lpips, branch):
    rgb,alpha,semantic=pred["rgb"],pred["alpha"],pred["semantic"]
    if (rgb.shape!=batch.target_rgb.shape or alpha.shape!=batch.target_alpha.shape
        or semantic.shape!=(*batch.target_semantic.shape,4)):
        raise ValueError("REFERENCE_NERF_PREDICTION_SHAPE")
    # Paper sums CE per view; composited class mass is a sub-probability.
    # NLL on the selected mass is an explicit interpretation of published CE.
    sem=rgb.sum()*0.
    for p,y in zip(semantic,batch.target_semantic):
        use=y>=0
        if bool(use.any()):
            sem=sem+F.nll_loss(p[use].float().clamp_min(1e-8).log(),y[use],
                               weight=p.new_tensor(CLASS_WEIGHTS,dtype=torch.float32))
    p=rgb.permute(0,3,1,2).float()*2-1
    t=batch.target_rgb.permute(0,3,1,2).float()*2-1
    parts=dict(rgb_mse=F.mse_loss(rgb.float(),batch.target_rgb.float()),
               mask_mse=F.mse_loss(alpha.float(),batch.target_alpha.float()),
               semantic_ce=sem,lpips=lpips(p,t).mean())
    parts["total"]=parts["rgb_mse"]+2*parts["lpips"]+parts["semantic_ce"]+(10 if branch=="HEAD" else 1)*parts["mask_mse"]
    return parts


def qualify_vgg_lpips_v1(lpips, expected_sha256):
    """Pin the actual VGG LPIPS weights; no MSE surrogate in the trainer."""
    if (type(lpips).__module__!="lpips.lpips" or type(lpips).__name__!="LPIPS"
        or getattr(lpips,"pnet_type",None)!="vgg" or getattr(lpips,"lpips",False) is not True):
        raise ValueError("REFERENCE_NERF_REAL_VGG_LPIPS_REQUIRED")
    actual=digest_json({k:source_tensor_bytes_sha256_v2(v)
                        for k,v in sorted(lpips.state_dict().items())})
    if actual!=expected_sha256:
        raise ValueError("REFERENCE_NERF_LPIPS_WEIGHT_DRIFT")


class NativeNeRFTrainerV1:
    def __init__(self, model, config, *, conditioning_registry, source_registry,
                 dataset_manifest_sha256, lpips, lpips_identity_sha256,
                 seed=42, previous_phase_checkpoint=None):
        self.model=model
        self.cfg=config.validate()
        if (not _sha(dataset_manifest_sha256) or not _sha(lpips_identity_sha256)
            or not isinstance(lpips,nn.Module) or not conditioning_registry or not source_registry):
            raise ValueError("REFERENCE_NERF_TRAINER_AUTHORITY")
        self.conditioning=copy.deepcopy(dict(conditioning_registry))
        self.sources=copy.deepcopy(dict(source_registry))
        self.manifest=dataset_manifest_sha256
        qualify_vgg_lpips_v1(lpips,lpips_identity_sha256)
        self.lpips=lpips.eval().requires_grad_(False)
        self.device=next(model.parameters()).device
        self.lpips.to(self.device)
        self.branch=model.representation.branch
        self.identity=dict(schema=SCHEMA,config=asdict(config),representation=model.representation.branch_identity(),
            manifest=self.manifest,conditioning=digest_json(self.conditioning),sources=digest_json(self.sources),
            lpips=lpips_identity_sha256,semantic_policy=SEMANTIC_POLICY,optimizer_policy=OPTIMIZER_POLICY)
        self.identity_sha256=digest_json(self.identity)
        self.model.train()
        self.step=0
        self.generator=torch.Generator(device=self.device).manual_seed(seed)
        if self.cfg.phase==2:
            if previous_phase_checkpoint is None:
                raise ValueError("REFERENCE_NERF_STAGE1_HANDOFF_REQUIRED")
            prior=torch.load(previous_phase_checkpoint,map_location=self.device,weights_only=True)
            identity=prior.get("identity",{})
            if (identity.get("schema")!=SCHEMA or identity.get("config",{}).get("phase")!=1
                or identity.get("representation")!=self.identity["representation"]
                or identity.get("manifest")!=self.manifest
                or type(prior.get("step")) is not int or prior["step"]<1):
                raise ValueError("REFERENCE_NERF_STAGE1_HANDOFF_DRIFT")
            model.load_state_dict(prior["model"],strict=True)
            self.identity["stage1_checkpoint_sha256"]=file_sha256(previous_phase_checkpoint)
            self.identity_sha256=digest_json(self.identity)
        elif previous_phase_checkpoint is not None:
            raise ValueError("REFERENCE_NERF_STAGE1_UNEXPECTED_HANDOFF")
        # Stage 1 paper trains only LoRA + newly introduced semantic MLP.
        for name,p in model.named_parameters():
            p.requires_grad_(("_lora_" in name and name.startswith("representation.transformer."))
                 or name.startswith("field.semantic_net.")
                 or (config.phase==2 and config.phase2_trainability==PHASE2_UNFREEZE and name.startswith("field.net.")))
        self.params={n:p for n,p in model.named_parameters() if p.requires_grad}
        if not any("_lora_" in n for n in self.params) or not any(n.startswith("field.semantic_net.") for n in self.params):
            raise ValueError("REFERENCE_NERF_TRAINABLE_OWNER")
        self.optimizer=torch.optim.AdamW(self.params.values(),lr=config.learning_rate,
             betas=config.adam_betas,eps=config.adam_eps,weight_decay=config.weight_decay)

    def qualify(self,b):
        qualify_reference_slrm_conditioning_v1(rgb=b.conditioning_rgb,cameras=b.conditioning_camera16,
            branch=self.branch,key=b.conditioning_key,registry=self.conditioning,
            generating_checkpoint_sha256=b.generating_checkpoint_sha256)
        source=self.sources.get(b.source_render_key,{})
        conditioning=self.conditioning[b.conditioning_key]
        keep=verify_factory_layer_row_v1(source)
        size=self.cfg.size
        v=len(b.target_c2w)
        if (type(b.level) is not int or b.level not in (0,1,2)
            or (self.cfg.phase==1 and b.level!=0) or v<1
            or tuple(source["factory_semantic_policy"]["roles"])!=ROLE_ORDER or keep!=KEEP[b.level]):
            raise ValueError("REFERENCE_NERF_PHASE_OR_ROLE_POLICY")
        if (b.target_rgb.shape!=(v,size,size,3) or b.target_alpha.shape!=(v,size,size,1)
            or b.target_semantic.shape!=(v,size,size) or b.target_semantic.dtype!=torch.long
            or b.target_valid.shape!=(v,size,size) or b.target_valid.dtype!=torch.bool
            or not bool(b.target_valid.all())):
            raise ValueError("REFERENCE_NERF_FULL_RASTER_REQUIRED")
        tensors=dict(target_rgb=b.target_rgb,target_alpha=b.target_alpha,target_semantic=b.target_semantic,
                     target_valid=b.target_valid,target_c2w=b.target_c2w,target_intrinsics=b.target_intrinsics)
        if any(t.device!=self.device for t in (*tensors.values(),b.conditioning_rgb,b.conditioning_camera16)):
            raise ValueError("REFERENCE_NERF_DEVICE")
        if any(t.dtype!=torch.float32 or not bool(torch.isfinite(t).all()) or not bool(((t>=0)&(t<=1)).all())
               for t in (b.target_rgb,b.target_alpha)):
            raise ValueError("REFERENCE_NERF_RGB_ALPHA")
        y=b.target_semantic
        visible=b.target_alpha[...,0]>0
        if (bool(((y< -1)|(y>3)).any()) or bool(((y>=0)&~visible).any())
            or bool(((y<0)&visible).any()) or not bool((y>=0).any())
            or any(bool((y==i).any()) for i,r in enumerate(ROLE_ORDER) if r not in keep)):
            raise ValueError("REFERENCE_NERF_SEMANTIC_LABEL")
        required=dict(schema=RENDER_SCHEMA,admission_status=AUTHORITY,source_render_qualification_key=b.source_render_key,
                      branch=self.branch,training_phase=self.cfg.phase,semantic_level=b.level,
                      render_size=size,source_3d_renders_independently_audited=True,
                      reference_camera_convention="BLENDER_C2W_NORMALIZED_INTRINSICS",
                      dataset_manifest_sha256=self.manifest,
                      split="TRAIN",conditioning_key=b.conditioning_key)
        for k in ("source_asset_sha256","canonical_state_sha256","factory_actor_truth_sha256"):
            required[k]=conditioning[k]
        required.update({k+"_sha256":native_render_tensor_sha256_v1(t) for k,t in tensors.items()})
        if self.branch=="HEAD":
            required["head_normalization_sha256"]=conditioning["head_normalization_sha256"]
        if (conditioning.get("dataset_manifest_sha256")!=self.manifest
            or any(source.get(k)!=v for k,v in required.items())
            or any(not _sha(source.get(k)) for k in ("reference_frame_sha256","source_layer_render_recipe_sha256"))
            or "UNKNOWN" in source["factory_role_presence"].values()):
            raise ValueError("REFERENCE_NERF_SOURCE_RECEIPT_DRIFT")
        return reference_camera_rays_v1(b.target_c2w,b.target_intrinsics,size)

    def objective(self,b,origins,directions):
        planes=self.model(b.conditioning_rgb,b.conditioning_camera16)
        size=self.cfg.size
        views=[]
        for o,d in zip(origins,directions):
            parts=[]
            for start in range(0,len(o),self.cfg.ray_chunk):
                stop=start+self.cfg.ray_chunk
                # Recompute field activations on backward, preserving random samples.
                # Explicit local generator state is restored within recompute.
                from torch.utils.checkpoint import checkpoint
                seed=int(torch.randint(0,2**63-1,(),device=self.device,generator=self.generator).item())
                def query(p,oo,dd,seed_value=seed):
                    g=torch.Generator(device=p.device).manual_seed(seed_value)
                    out=render_reference_rays_v1(self.model.field,p,oo,dd,level=b.level,generator=g)
                    return out["rgb"],out["alpha"],out["semantic"]
                out=checkpoint(query,planes,o[None,start:stop],d[None,start:stop],use_reentrant=False)
                parts.append(out)
            views.append(tuple(torch.cat([p[i] for p in parts],1)[0].reshape(size,size,-1)
                               for i in range(3)))
        pred={k:torch.stack([v[i] for v in views]) for i,k in enumerate(("rgb","alpha","semantic"))}
        return reference_nerf_losses_v1(pred,b,lpips=self.lpips,branch=self.branch)

    def train_step(self,b):
        self.model.train()
        origins,directions=self.qualify(b)
        self.optimizer.zero_grad(set_to_none=True)
        parts=self.objective(b,origins,directions)
        if not all(bool(torch.isfinite(v)) for v in parts.values()):
            raise RuntimeError("REFERENCE_NERF_NONFINITE_LOSS")
        parts["total"].backward()
        self.model.representation.register_base_weights_after_backward()
        current={n:p for n,p in self.model.named_parameters() if p.requires_grad}
        if set(current)!=set(self.params) or any(current[n] is not p for n,p in self.params.items()):
            raise RuntimeError("REFERENCE_NERF_OPTIMIZER_OWNER_DRIFT")
        if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in current.values()):
            raise RuntimeError("REFERENCE_NERF_GRADIENT_MISSING_OR_NONFINITE")
        if not any(bool(p.grad.abs().sum()>0) for n,p in current.items() if "_lora_B" in n):
            raise RuntimeError("REFERENCE_NERF_NO_LORA_GRADIENT")
        if not any(bool(p.grad.abs().sum()>0) for n,p in current.items() if n.startswith("field.semantic_net.")):
            raise RuntimeError("REFERENCE_NERF_NO_SEMANTIC_GRADIENT")
        self.optimizer.step()
        self.step+=1
        return {k:float(v.detach()) for k,v in parts.items()}

    def save(self,path,*,sampler_cursor):
        if type(sampler_cursor) is not int or sampler_cursor<0:
            raise ValueError("REFERENCE_NERF_SAMPLER_CURSOR")
        path=Path(path)
        tmp=path.with_name(path.name+".tmp")
        torch.save(dict(identity=self.identity,identity_sha256=self.identity_sha256,step=self.step,
                        sampler_cursor=sampler_cursor,model=self.model.state_dict(),
                        optimizer=self.optimizer.state_dict(),rng=self.generator.get_state()),tmp)
        os.replace(tmp,path)

    def resume(self,path):
        state=torch.load(path,map_location=self.device,weights_only=True)
        if state.get("identity_sha256")!=self.identity_sha256 or state.get("identity")!=self.identity:
            raise ValueError("REFERENCE_NERF_RESUME_IDENTITY_DRIFT")
        self.model.train()
        self.model.load_state_dict(state["model"],strict=True)
        self.optimizer.load_state_dict(state["optimizer"])
        self.generator.set_state(state["rng"].cpu())
        self.step=state["step"]
        return state["sampler_cursor"]
