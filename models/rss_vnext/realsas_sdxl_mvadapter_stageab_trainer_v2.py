from __future__ import annotations

"""Real SDXL/MV-Adapter A/B optimizer lifecycle and source-graph audit.

A: pretrained SDXL UNet with PEFT LoRA + BOTH-source pose conditioner + alpha.
B: actual pretrained MV-Adapter trainable '_mv'/'_ref', T2IAdapter camera
encoder, and NEW normal-modality/alpha heads, matching upstream's adapter
freeze policy. AdamW and 2000-step linear warmup for B follow official code.

This is executable PyTorch, not a synthetic-only 'plan'. The caller must
provide qualified real source tensors + pinned local pretrained checkpoints.
No data split is selected/modified and no training starts on import.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping
from types import MappingProxyType
import json
import math
import os
import tempfile

import torch
from torch import Tensor, nn

from .paired_sdxl_lora_prior_v1 import RSSvNextTwoImageConditionerV1
from .realsas_sdxl_stage_a_source_training_v2 import (
    SDXLCanonicalAlphaHeadV2,SDXLSourceStageABatchV2,
    source_sdxl_canonical_stage_a_loss_v2,
)
from .realsas_mvadapter_dual_reference_v2 import (
    MVAdapterRGBNormalTaskHeadsV2,
    official_mv_adapter_trainable_parameters_v2,
)
from .realsas_mvadapter_source_training_v2 import (
    MVAdapterSourceStageBBatchV2,mv_adapter_stage_b_loss_v2,
)
from .realsas_mvadapter_guidance_policy_v1 import (
    OfficialMVAdapterGuidancePolicyV1,
)

SCHEMA="RealSaS.RSSvNext.PairedSDXLMVAdapterTrainingState.v2"


def _sha(v:object)->bool:
    return type(v) is str and len(v)==64 and all(
        c in "0123456789abcdef" for c in v
    )


def _param_grad_audit(groups:dict[str,tuple[nn.Parameter,...]])->dict[str,float]:
    """Every intended live component must receive finite differentiable data."""
    results={}
    for name,group in groups.items():
        if not group:
            raise RuntimeError("RSS_VNEXT_STAGE_AB_EMPTY_TRAINABLE_GROUP:"+name)
        live=[p.grad for p in group if p.grad is not None]
        if not live:
            raise RuntimeError("RSS_VNEXT_STAGE_AB_MISSING_TRAINABLE_GRADIENT:"+name)
        if any(
            grad.is_sparse or not bool(torch.isfinite(grad).all())
            for grad in live
        ):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_NONFINITE_GRADIENT:"+name)
        results[name]=float(torch.sqrt(sum(
            grad.float().square().sum() for grad in live
        )).item())
    return results


def _optimizer_binding(
    groups:dict[str,tuple[nn.Parameter,...]],
    named_parameters:dict[int,str],
)->str:
    # Exact stage ABI, not just tensor *counts*: AdamW moment state follows
    # the registered parameter ORDER and tensor shape. Equal-size aliases
    # or a reordered LoRA adapter must never silently load old moments.
    ordered={}
    for group,params in groups.items():
        ordered[group]=[]
        for p in params:
            name=named_parameters.get(id(p))
            if not name:
                raise RuntimeError("RSS_VNEXT_STAGE_AB_UNNAMED_OPTIMIZER_PARAMETER")
            ordered[group].append({
                "parameter":name,
                "shape":list(p.shape),
                "dtype":str(p.dtype),
                "requires_grad":bool(p.requires_grad),
            })
    return sha256(json.dumps(ordered,sort_keys=True,
                              separators=(",",":")).encode()).hexdigest()


@dataclass
class StageABStepV2:
    total_loss:Tensor
    rgb_epsilon_loss:Tensor
    normal_epsilon_loss:Tensor|None
    alpha_loss:Tensor
    gradient_norms:dict[str,float]
    step:int
    learning_rate:float


class SourceSDXLStageABOptimizerV2:
    """One live stage: distinct model states, no illegal simultaneous A/B fit."""

    def __init__(
        self,*,stage:str,unet:nn.Module,vae:nn.Module,
        noise_scheduler:Any,
        source_manifest_sha256:str,
        pretrained_source_sha256:str,
        source_vae_sha256:str,
        trusted_source_registry:Mapping[str,Mapping[str,Any]],
        pretrained_mv_adapter_sha256:str|None=None,
        conditioner:RSSvNextTwoImageConditionerV1|None=None,
        task_a_alpha:SDXLCanonicalAlphaHeadV2|None=None,
        mv_pipeline:Any=None,
        task_b_heads:MVAdapterRGBNormalTaskHeadsV2|None=None,
        lr:float=5e-5,warmup_steps:int=2000,
        amp_dtype:str="BF16",
    )->None:
        if (
            stage not in ("A_CANONICAL_SDXL","B_PAIRED_RGB_NORMAL_MVADAPTER")
            or not _sha(source_manifest_sha256)
            or not _sha(pretrained_source_sha256)
            or not _sha(source_vae_sha256)
            or getattr(vae,"_rss_vnext_vae_ancestor_sha256",None)
                !=source_vae_sha256
            or (stage=="B_PAIRED_RGB_NORMAL_MVADAPTER"
                and not _sha(pretrained_mv_adapter_sha256))
            or (stage=="A_CANONICAL_SDXL"
                and pretrained_mv_adapter_sha256 is not None)
            or type(lr) not in (int,float) or not math.isfinite(lr)
            or not 1e-8<=lr<=1e-2
            or type(warmup_steps) is not int or not 0<=warmup_steps<=100000
            or amp_dtype not in ("BF16","FP16")
            or not isinstance(unet,nn.Module)
            or not isinstance(vae,nn.Module)
        ):
            raise ValueError("RSS_VNEXT_STAGE_AB_OPTIMIZER_CONTRACT_INVALID")
        # A strong checkpoint is not proven by a SHA-shaped constructor
        # argument. It must be a loaded, verified in-memory ancestor.
        if (
            getattr(unet,"_rss_vnext_pretrained_sdxl_unet_sha256",None)
                !=pretrained_source_sha256
            or (
                stage=="B_PAIRED_RGB_NORMAL_MVADAPTER"
                and (
                    getattr(mv_pipeline,
                        "_rss_vnext_pretrained_sdxl_unet_sha256",None)
                        !=pretrained_source_sha256
                    or getattr(mv_pipeline,
                        "_rss_vnext_pretrained_mv_adapter_sha256",None)
                        !=pretrained_mv_adapter_sha256
                )
            )
        ):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_VERIFIED_PRETRAINED_ANCESTRY_REQUIRED")
        from .realsas_stageab_source_court_v2 import (
            digest_stageab_registry_v2,
        )
        self.trusted_source_registry=MappingProxyType({
            str(k):MappingProxyType(dict(v))
            for k,v in trusted_source_registry.items()
        })
        from .realsas_sdxl_mvadapter_pretrain_v1 import PRODUCT_BASE_REPO,PRODUCT_BASE_REVISION
        self.product_appearance_backbone = getattr(unet,'_rss_vnext_pretrained_base_repo',None)==PRODUCT_BASE_REPO
        if self.product_appearance_backbone:
            if getattr(unet,'_rss_vnext_pretrained_base_revision',None)!=PRODUCT_BASE_REVISION:
                raise ValueError('RSS_VNEXT_STAGE_AB_PRODUCT_BACKBONE_REVISION')
            from .realsas_stageab_source_court_v2 import require_same_appearance_domain_v1
            for row in self.trusted_source_registry.values():
                require_same_appearance_domain_v1(row)
        self.source_registry_sha256=digest_stageab_registry_v2(
            trusted_source_registry
        )
        self.stage=stage
        self.unet=unet
        self.vae=vae
        self.noise_scheduler=noise_scheduler
        self.training_noise_schedule_sha256=None
        self.guidance_policy=(
            OfficialMVAdapterGuidancePolicyV1()
            if stage=="B_PAIRED_RGB_NORMAL_MVADAPTER" else None
        )
        self.guidance_policy_sha256=(
            self.guidance_policy.digest
            if self.guidance_policy is not None else None
        )
        if stage=="B_PAIRED_RGB_NORMAL_MVADAPTER":
            from .realsas_mvadapter_shift_snr_training_v2 import (
                require_pinned_official_mvadapter_schedule_v2,
            )
            self.training_noise_schedule_sha256=(
                require_pinned_official_mvadapter_schedule_v2(noise_scheduler)
            )
        self.source_manifest_sha256=source_manifest_sha256
        # Common pilot loader checks this exact name for cohort ownership;
        # without it A/B silently bypass the shared TRAIN-only manifest gate.
        self.dataset_manifest_sha256=source_manifest_sha256
        self.pretrained_source_sha256=pretrained_source_sha256
        self.source_vae_sha256=source_vae_sha256
        self.pretrained_mv_adapter_sha256=pretrained_mv_adapter_sha256
        self.conditioner=conditioner
        self.alpha=task_a_alpha
        self.pipeline=mv_pipeline
        self.heads=task_b_heads
        self.amp_dtype=amp_dtype
        # LambdaLR closures are not restored by scheduler.state_dict().
        # A different warmup duration would silently change the learning
        # trajectory even if model, AdamW state and parameter ABI agree.
        self.base_learning_rate=float(lr)
        self.warmup_steps=warmup_steps
        self.step=0
        self.vae.requires_grad_(False)
        self.vae.eval()
        if stage=="A_CANONICAL_SDXL":
            if (
                type(conditioner) is not RSSvNextTwoImageConditionerV1
                or type(task_a_alpha) is not SDXLCanonicalAlphaHeadV2
                or mv_pipeline is not None or task_b_heads is not None
            ):
                raise ValueError("RSS_VNEXT_STAGE_AB_A_MODULE_DOMAIN")
            for name,p in self.unet.named_parameters():
                p.requires_grad_("lora_" in name.lower())
                p.grad=None
            self.conditioner.requires_grad_(True)
            self.alpha.requires_grad_(True)
            self.groups={
                "sdxl_lora":tuple(p for n,p in self.unet.named_parameters()
                                   if p.requires_grad),
                "paired_conditioner":tuple(self.conditioner.parameters()),
                "canonical_alpha":tuple(self.alpha.parameters()),
            }
        else:
            if (
                mv_pipeline is None or mv_pipeline.unet is not unet
                or mv_pipeline.vae is not vae
                or type(task_b_heads) is not MVAdapterRGBNormalTaskHeadsV2
                or conditioner is not None or task_a_alpha is not None
            ):
                raise ValueError("RSS_VNEXT_STAGE_AB_B_MODULE_DOMAIN")
            official_mv_adapter_trainable_parameters_v2(mv_pipeline)
            self.heads.requires_grad_(True)
            self.groups={
                "mv_adapter_row":tuple(p for n,p in self.unet.named_parameters()
                                       if "_mv" in n and p.requires_grad),
                "mv_adapter_reference":tuple(
                    p for n,p in self.unet.named_parameters()
                    if "_ref" in n and p.requires_grad),
                "native_camera_encoder":tuple(
                    self.pipeline.cond_encoder.parameters()),
                "rgb_normal_task_heads":tuple(self.heads.parameters()),
            }
        if any(not ps or any(not p.requires_grad for p in ps)
               for ps in self.groups.values()):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_OPTIMIZER_OWNER_MISSING")
        all_params=[p for group in self.groups.values() for p in group]
        if len({id(p) for p in all_params})!=len(all_params):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_OWNER_PARAMETER_DUPLICATE")
        self.optimizer=torch.optim.AdamW(
            all_params,lr=lr,betas=(.9,.999),weight_decay=.01,
        )
        self.lr_scheduler=torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=lambda tick:min(
                1.,(tick+1)/warmup_steps
            ) if warmup_steps else 1.,
        )
        prefixes=[("unet.",self.unet)]
        if self.stage=="A_CANONICAL_SDXL":
            prefixes.extend((
                ("paired_conditioner.",self.conditioner),
                ("canonical_alpha.",self.alpha),
            ))
        else:
            prefixes.extend((
                ("native_camera_encoder.",self.pipeline.cond_encoder),
                ("rgb_normal_heads.",self.heads),
            ))
        exact_names={
            id(p):prefix+name
            for prefix,module in prefixes
            for name,p in module.named_parameters()
        }
        self.optimizer_binding=_optimizer_binding(self.groups,exact_names)
        self.device=next(self.unet.parameters()).device
        # The real SDXL native MV attention at 768px and six row-wise
        # coupled views is activation-heavy. Train the FULL pretrained
        # adapter, never a tiny replacement, with checkpoint/recompute.
        if self.device.type=="cuda":
            checkpoint=getattr(self.unet,"enable_gradient_checkpointing",None)
            if not callable(checkpoint):
                raise RuntimeError(
                    "RSS_VNEXT_STAGE_AB_SDXL_ACTIVATION_CHECKPOINT_REQUIRED"
                )
            checkpoint()
        self.autocast_dtype=(torch.bfloat16 if amp_dtype=="BF16"
                             else torch.float16)
        self.scaler=torch.amp.GradScaler(
            "cuda",enabled=amp_dtype=="FP16" and self.device.type=="cuda",
        )

    def assert_pilot_batch_source_asset_v1(
        self,batch:SDXLSourceStageABatchV2|MVAdapterSourceStageBBatchV2,
        expected_source_asset_sha256:str,
    )->None:
        """Resolve batch's frozen source-render receipt to actual TRAIN asset."""
        key=getattr(batch,"source_render_qualification_key",None)
        receipt=self.trusted_source_registry.get(key)
        if (
            not _sha(expected_source_asset_sha256)
            or not isinstance(receipt,Mapping)
            or receipt.get("source_asset_sha256")!=expected_source_asset_sha256
            or receipt.get("dataset_manifest_sha256")!=self.dataset_manifest_sha256
            or receipt.get("stage")!=self.stage
        ):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_PILOT_BATCH_ASSET_IDENTITY_DRIFT")

    def train_step(
        self,batch:SDXLSourceStageABatchV2|MVAdapterSourceStageBBatchV2,
    )->StageABStepV2:
        if self.stage=="A_CANONICAL_SDXL":
            if type(batch) is not SDXLSourceStageABatchV2:
                raise TypeError("RSS_VNEXT_STAGE_AB_WRONG_A_BATCH")
            batch.validate(self.conditioner)
        else:
            if type(batch) is not MVAdapterSourceStageBBatchV2:
                raise TypeError("RSS_VNEXT_STAGE_AB_WRONG_B_BATCH")
            batch.validate()
        from .realsas_stageab_source_court_v2 import (
            qualify_stageab_training_source_v2,
        )
        qualify_stageab_training_source_v2(
            stage=self.stage,batch=batch,
            dataset_manifest_sha256=self.source_manifest_sha256,
            trusted_source_registry=self.trusted_source_registry,
        )
        if self.product_appearance_backbone:
            from .realsas_stageab_source_court_v2 import qualify_product_stageab_conditioning_v1
            qualify_product_stageab_conditioning_v1(stage=self.stage,batch=batch,
                receipt=self.trusted_source_registry[batch.source_render_qualification_key])
        self.unet.train()
        if self.conditioner is not None:self.conditioner.train()
        if self.alpha is not None:self.alpha.train()
        if self.pipeline is not None:self.pipeline.cond_encoder.train()
        if self.heads is not None:self.heads.train()
        self.optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=self.device.type,dtype=self.autocast_dtype,
            enabled=self.device.type=="cuda",
        ):
            if self.stage=="A_CANONICAL_SDXL":
                output=source_sdxl_canonical_stage_a_loss_v2(
                    unet=self.unet,vae=self.vae,
                    noise_scheduler=self.noise_scheduler,
                    conditioner=self.conditioner,alpha_head=self.alpha,
                    batch=batch,
                )
                normal=None
            else:
                output=mv_adapter_stage_b_loss_v2(
                    pipe=self.pipeline,task_heads=self.heads,
                    source=batch,noise_scheduler=self.noise_scheduler,
                    guidance_policy=self.guidance_policy,
                )
                normal=output.normal_epsilon_loss
        if not bool(torch.isfinite(output.total_loss).all()):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_NONFINITE_TOTAL_LOSS")
        self.scaler.scale(output.total_loss).backward()
        self.scaler.unscale_(self.optimizer)
        audit=_param_grad_audit(self.groups)
        gradient_norm=torch.nn.utils.clip_grad_norm_(
            [p for group in self.groups.values() for p in group],
            1.,error_if_nonfinite=True,
        )
        if not bool(torch.isfinite(gradient_norm)):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_NONFINITE_GLOBAL_GRADIENT")
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.lr_scheduler.step()
        self.step+=1
        return StageABStepV2(
            total_loss=output.total_loss.detach(),
            rgb_epsilon_loss=output.rgb_epsilon_loss.detach(),
            normal_epsilon_loss=None if normal is None else normal.detach(),
            alpha_loss=output.alpha_loss.detach(),
            gradient_norms=audit,step=self.step,
            learning_rate=float(self.optimizer.param_groups[0]["lr"]),
        )

    def export_trained_task_weights(self,path:str|Path):
        """Only after real optimizer steps; export exact v2 task ABI."""
        if self.step < 1:
            raise RuntimeError("RSS_VNEXT_STAGE_AB_NO_TRAINED_STEP_TO_EXPORT")
        if self.stage=="A_CANONICAL_SDXL":
            from .realsas_sdxl_stage_a_sampler_v2 import (
                write_stage_a_task_weights_v2,
            )
            return write_stage_a_task_weights_v2(
                path,unet=self.unet,conditioner=self.conditioner,
                alpha_head=self.alpha,trained_steps=self.step,
                pretrained_unet_sha256=self.pretrained_source_sha256,
                vae_checkpoint_sha256=self.source_vae_sha256,
                qualified_corpus_sha256=self.source_manifest_sha256,
            )
        from .realsas_mvadapter_stage_b_sampler_v2 import (
            write_stage_b_task_weights_v2,
        )
        return write_stage_b_task_weights_v2(
            path,pipe=self.pipeline,task_heads=self.heads,
            trained_steps=self.step,
            pretrained_base_unet_sha256=self.pretrained_source_sha256,
            pretrained_mv_adapter_sha256=self.pretrained_mv_adapter_sha256,
            training_noise_schedule_sha256=self.training_noise_schedule_sha256,
            guidance_policy_sha256=self.guidance_policy_sha256,
            vae_checkpoint_sha256=self.source_vae_sha256,
            qualified_corpus_sha256=self.source_manifest_sha256,
        )

    def save_resume_checkpoint(self,path:str|Path)->None:
        """Full optimizer+RNG resume; NOT task-weight release."""
        if self.step<1:
            raise RuntimeError("RSS_VNEXT_STAGE_AB_NO_TRAINED_STEP_TO_RESUME")
        payload={
            "schema":SCHEMA,"stage":self.stage,"step":self.step,
            "source_manifest_sha256":self.source_manifest_sha256,
            "pretrained_source_sha256":self.pretrained_source_sha256,
            "pretrained_mv_adapter_sha256":self.pretrained_mv_adapter_sha256,
            "source_vae_sha256":self.source_vae_sha256,
            "source_registry_sha256":self.source_registry_sha256,
            "training_noise_schedule_sha256":self.training_noise_schedule_sha256,
            "guidance_policy_sha256":self.guidance_policy_sha256,
            "optimizer_binding":self.optimizer_binding,
            "base_learning_rate":self.base_learning_rate,
            "warmup_steps":self.warmup_steps,
            "amp_dtype":self.amp_dtype,
            "unet_trainable":{n:p.detach().cpu().contiguous()
                               for n,p in self.unet.named_parameters()
                               if p.requires_grad},
            "conditioning":(
                None if self.conditioner is None
                else self.conditioner.state_dict()
            ),
            "alpha":None if self.alpha is None else self.alpha.state_dict(),
            "camera":(
                None if self.pipeline is None
                else self.pipeline.cond_encoder.state_dict()
            ),
            "modality_heads":(
                None if self.heads is None else self.heads.state_dict()
            ),
            "optimizer":self.optimizer.state_dict(),
            "lr_scheduler":self.lr_scheduler.state_dict(),
            "scaler":self.scaler.state_dict(),
            "cpu_rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else [],
        }
        dest=Path(path)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(
            dir=dest.parent,prefix="rss-ab-resume-",
            suffix=".pt",delete=False,
        ) as file:
            tmp=Path(file.name)
        try:
            torch.save(payload,tmp)
            os.replace(tmp,dest)
        finally:tmp.unlink(missing_ok=True)

    def load_resume_checkpoint(self,path:str|Path)->None:
        data=torch.load(path,map_location="cpu",weights_only=True)
        if (
            type(data) is not dict or data.get("schema")!=SCHEMA
            or data.get("stage")!=self.stage
            or data.get("source_manifest_sha256")
                !=self.source_manifest_sha256
            or data.get("pretrained_source_sha256")
                !=self.pretrained_source_sha256
            or data.get("pretrained_mv_adapter_sha256")
                !=self.pretrained_mv_adapter_sha256
            or data.get("source_vae_sha256")!=self.source_vae_sha256
            or data.get("source_registry_sha256")!=self.source_registry_sha256
            or data.get("training_noise_schedule_sha256")
                !=self.training_noise_schedule_sha256
            or data.get("guidance_policy_sha256")
                !=self.guidance_policy_sha256
            or data.get("optimizer_binding")!=self.optimizer_binding
            or data.get("base_learning_rate")!=self.base_learning_rate
            or data.get("warmup_steps")!=self.warmup_steps
            or data.get("amp_dtype")!=self.amp_dtype
            or type(data.get("step")) is not int
            or data["step"]<1
        ):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_RESUME_IDENTITY_DRIFT")
        current={n:p for n,p in self.unet.named_parameters()
                 if p.requires_grad}
        tensors=data.get("unet_trainable")
        if type(tensors) is not dict or set(current)!=set(tensors):
            raise RuntimeError("RSS_VNEXT_STAGE_AB_RESUME_TRAINABLE_KEY_DRIFT")
        for name,p in current.items():
            if not isinstance(tensors[name],Tensor) or tensors[name].shape!=p.shape:
                raise RuntimeError("RSS_VNEXT_STAGE_AB_RESUME_TENSOR_DRIFT")
        self.unet.load_state_dict(tensors,strict=False)
        if self.stage=="A_CANONICAL_SDXL":
            self.conditioner.load_state_dict(data["conditioning"],strict=True)
            self.alpha.load_state_dict(data["alpha"],strict=True)
        else:
            self.pipeline.cond_encoder.load_state_dict(
                data["camera"],strict=True,
            )
            self.heads.load_state_dict(data["modality_heads"],strict=True)
        self.optimizer.load_state_dict(data["optimizer"])
        self.lr_scheduler.load_state_dict(data["lr_scheduler"])
        self.scaler.load_state_dict(data["scaler"])
        self.step=data["step"]
        torch.set_rng_state(data["cpu_rng"])
        if torch.cuda.is_available() and data["cuda_rng"]:
            if len(data["cuda_rng"])!=torch.cuda.device_count():
                raise RuntimeError("RSS_VNEXT_STAGE_AB_RESUME_CUDA_DEVICE_DRIFT")
            torch.cuda.set_rng_state_all(data["cuda_rng"])


__all__=[
    "SCHEMA","StageABStepV2","SourceSDXLStageABOptimizerV2",
]
