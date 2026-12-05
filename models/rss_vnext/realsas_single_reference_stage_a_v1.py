from __future__ import annotations

"""Single-image reference canonicalization, using the pinned native graph.

The paired SDXL implementation remains a distinct historical experiment.
This module owns source pixels, conditioning, objective and sampling; it does
not claim unpublished training settings or release-quality inference.
"""
from dataclasses import dataclass
from hashlib import sha1, sha256
import importlib
from importlib.metadata import version
import json
from pathlib import Path
from typing import Mapping
import torch
from torch import Tensor, nn
import torch.nn.functional as F

STAGE = "A_SINGLE_REFERENCE_CANONICALIZATION_V1"
UPSTREAM_COMMIT = "f1b0c822689dc2539c774bb73090a67c66e2e766"
PROMPT = "high quality, best quality"
NATIVE_ALPHA_POLICY = "NATIVE_SD21_CLEAN_TARGET_LATENT_ALPHA_V1"
NATIVE_PREDICTED_ALPHA_POLICY = "NATIVE_SD21_DETACHED_PREDICTED_X0_ALPHA_V1"
NATIVE_ALPHA_TRAINING_POLICIES = (NATIVE_ALPHA_POLICY,NATIVE_PREDICTED_ALPHA_POLICY)


def native_alpha_training_latent_v1(*,policy,clean,noisy,pred,timesteps,scheduler):
    """Select alpha input without a gradient to the diffusion prediction.

    The research profile uses the exact training noise schedule. At epsilon
    prediction with zero cumulative alpha, x0 is not identifiable from
    x_t/epsilon; retain the explicitly defined clean-target baseline only at
    this singular timestep. v-prediction is well-defined at zero SNR.
    """
    if policy==NATIVE_ALPHA_POLICY:
        return clean.detach().float()
    if policy!=NATIVE_PREDICTED_ALPHA_POLICY:
        raise ValueError("STAGE_A_NATIVE_ALPHA_POLICY")
    if (clean.shape!=noisy.shape or clean.shape!=pred.shape
            or timesteps.shape!=(len(clean),)):
        raise ValueError("STAGE_A_NATIVE_ALPHA_LATENT_DOMAIN")
    with torch.no_grad():
        a=scheduler.alphas_cumprod.to(device=clean.device,dtype=torch.float32)[timesteps]
        if not bool(torch.isfinite(a).all() and ((a>=0)&(a<=1)).all()):
            raise ValueError("STAGE_A_NATIVE_ALPHA_SCHEDULE")
        a=a.reshape(-1,*([1]*(clean.ndim-1)))
        x=noisy.detach().float();p=pred.detach().float()
        kind=scheduler.config.prediction_type
        if kind=="epsilon":
            nonzero=a>0
            x0=(x-(1-a).sqrt()*p)/torch.where(nonzero,a.sqrt(),torch.ones_like(a))
            x0=torch.where(nonzero,x0,clean.detach().float())
        elif kind=="v_prediction":
            x0=a.sqrt()*x-(1-a).sqrt()*p
        else:
            raise ValueError("STAGE_A_NATIVE_PREDICTION_TYPE")
        if not bool(torch.isfinite(x0).all()):
            raise ValueError("STAGE_A_NATIVE_ALPHA_LATENT_NONFINITE")
        return x0


def native_alpha_straight_rgba_v1(rgb, alpha):
    """Invert white composite with learned alpha, not color-key segmentation."""
    if (rgb.ndim!=4 or rgb.shape[1]!=3 or alpha.shape!=(len(rgb),1,*rgb.shape[-2:])
            or rgb.device!=alpha.device or not rgb.is_floating_point() or not alpha.is_floating_point()
            or not bool(torch.isfinite(rgb).all() and torch.isfinite(alpha).all())
            or not bool(((rgb>=0)&(rgb<=1)).all() and ((alpha>=0)&(alpha<=1)).all())):
        raise ValueError("STAGE_A_NATIVE_ALPHA_COMPOSITE_DOMAIN")
    a=alpha.float();c=rgb.float()
    straight=torch.where(a>1e-6,(c-(1-a))/a.clamp_min(1e-6),torch.zeros_like(c))
    return torch.cat((straight.clamp(0,1),a),dim=1)
CODE_BLOBS = {
    "canonicalize/__init__.py": "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391",
    "canonicalize/models/attention.py": "e4be16c609d63b2d2f9541e124c03cb572dfc736",
    "canonicalize/models/imageproj.py": "63e20527154594ef7a207b81c6520af2b07b8e50",
    "canonicalize/models/refunet.py": "361bf0fe75be622d08cc1c45e005054056ed1f9b",
    "canonicalize/models/resnet.py": "dece4326514c4da95868ae4838bc48383f2bbb7b",
    "canonicalize/models/transformer_mv2d.py": "56eaf39375c83d7e686de4dc1b9baf301bf77550",
    "canonicalize/models/unet.py": "594482d4e666d6ac937b3e7d3fe65784b37f708e",
    "canonicalize/models/unet_blocks.py": "ac9b78d42fbd35261c23775e54cfa88f6507925d",
    "canonicalize/models/unet_mv2d_blocks.py": "114ee2649231e73e1137f37c474a0e73dc000a55",
    "canonicalize/models/unet_mv2d_condition.py": "ce21ab09a76b04c681063bfda02a65d50ed0d9aa",
    "canonicalize/models/unet_mv2d_ref.py": "c94c09ed1f1d11c22f68b0a760dbeb9cfd0b9e4f",
    "canonicalize/pipeline_canonicalize.py": "1c0351d5977693300aa371c1f82fbe52e79c5a88",
    "canonicalize/util.py": "3c4daa393169f319084632b4a1f172d8ba981bfc"
}

def _sha(x):
    return type(x) is str and len(x)==64 and all(c in "0123456789abcdef" for c in x)

def verify_native_code_v1(root):
    root=Path(root).resolve(strict=True)
    files={p.relative_to(root).as_posix() for p in (root/"canonicalize").rglob("*.py")}
    if files!=set(CODE_BLOBS):
        raise ValueError("STAGE_A_NATIVE_CODE_INVENTORY")
    for name,expected in CODE_BLOBS.items():
        p=root/name
        if p.is_symlink() or not p.resolve().is_relative_to(root):
            raise ValueError("STAGE_A_NATIVE_CODE_PATH")
        raw=p.read_bytes()
        if sha1(("blob "+str(len(raw))+"\0").encode()+raw).hexdigest()!=expected:
            raise ValueError("STAGE_A_NATIVE_CODE_DRIFT:"+name)
    for pkg,want in (("diffusers","0.27.2"),("transformers","4.42.4"),("huggingface_hub","0.25.0")):
        if version(pkg)!=want:
            raise ValueError("STAGE_A_NATIVE_DEPENDENCY:"+pkg)
    return root

def native_classes_v1(root):
    root=verify_native_code_v1(root)
    import sys
    def verify_origins():
        for name,m in tuple(sys.modules.items()):
            if name=="canonicalize" or name.startswith("canonicalize."):
                file=getattr(m,"__file__",None)
                if file is not None and not Path(file).resolve().is_relative_to(root/"canonicalize"):
                    raise ValueError("STAGE_A_NATIVE_IMPORT_DRIFT")
    # Reject cached shadow modules BEFORE executing any native imports.
    verify_origins()
    classes=[]
    sys.path.insert(0,str(root))
    try:
        for name,cls in (
            ("canonicalize.models.unet_mv2d_ref","UNetMV2DRefModel"),
            ("canonicalize.models.unet_mv2d_condition","UNetMV2DConditionModel"),
        ):
            m=importlib.import_module(name)
            if Path(m.__file__).resolve()!=root/(name.replace(".","/")+".py"):
                raise ValueError("STAGE_A_NATIVE_IMPORT_DRIFT")
            classes.append(getattr(m,cls))
        verify_origins()
    finally:
        sys.path.remove(str(root))
    return tuple(classes)

@dataclass(frozen=True)
class SingleReferenceSourceBatchV1:
    source_rgba: Tensor             # [1,4,H,W] straight display RGB
    target_canonical_rgba: Tensor   # independently rendered, same actor
    source_valid: Tensor            # [1,1,H,W] explicit all-valid float mask
    target_valid: Tensor
    source_render_qualification_key: str

    def validate(self):
        for im,mask in ((self.source_rgba,self.source_valid),(self.target_canonical_rgba,self.target_valid)):
            if (not isinstance(im,Tensor) or im.ndim!=4 or im.shape[:2]!=(1,4)
                or any(n<8 or n%8 for n in im.shape[-2:])
                or not im.is_floating_point() or not bool(torch.isfinite(im).all())
                or bool(((im<0)|(im>1)).any()) or mask.shape!=(1,1,*im.shape[-2:])
                or mask.device!=im.device or not mask.is_floating_point() or not bool((mask==1).all())):
                raise ValueError("STAGE_A_NATIVE_RGBA_OR_VALIDITY")
        if (self.source_rgba.device!=self.target_canonical_rgba.device
            or self.source_rgba.dtype!=self.target_canonical_rgba.dtype
            or not isinstance(self.source_render_qualification_key,str)
            or not self.source_render_qualification_key):
            raise ValueError("STAGE_A_NATIVE_PAIR_IDENTITY")

def composite_white(rgba):
    return rgba[:,:3]*rgba[:,3:4]+(1-rgba[:,3:4])

def curriculum_lr_v1(resolution):
    if type(resolution) is not int or resolution not in (512,768,1024):
        raise ValueError("STAGE_A_REFERENCE_CURRICULUM")
    return 5e-5 if resolution==512 else 1e-5

def _frozen(m):
    return not m.training and not any(p.requires_grad for p in m.parameters())

class NativeSingleReferenceCanonicalizerV1(nn.Module):
    """Native five-dimensional frame=1 UNets, not a residual reference proxy.

    Construct from independently qualified native graph/checkpoint loading.
    Forward fixture tests may instantiate this class, but the trainer requires
    a separate verified in-memory ancestor receipt. No model auto-download.
    """
    def __init__(self,*,reference,denoiser,vae,image_encoder,text_encoder,tokenizer,clip_processor,
                 native_alpha=False,alpha_training_policy=NATIVE_ALPHA_POLICY):
        super().__init__()
        if reference is denoiser:
            raise ValueError("STAGE_A_DISTINCT_REFERENCE")
        self.reference=reference; self.denoiser=denoiser; self.vae=vae
        self.image_encoder=image_encoder; self.text_encoder=text_encoder
        self.tokenizer=tokenizer; self.clip_processor=clip_processor
        if (type(native_alpha) is not bool or alpha_training_policy not in NATIVE_ALPHA_TRAINING_POLICIES
                or (not native_alpha and alpha_training_policy!=NATIVE_ALPHA_POLICY)):
            raise ValueError("STAGE_A_NATIVE_ALPHA_POLICY")
        self.alpha_training_policy=alpha_training_policy
        self.alpha_head=None
        if native_alpha:
            # Same head architecture, NEW native weights; no SDXL task transfer.
            from .realsas_sdxl_stage_a_source_training_v2 import SDXLCanonicalAlphaHeadV2
            self.alpha_head=SDXLCanonicalAlphaHeadV2()
        for m in (vae,image_encoder,text_encoder):
            m.requires_grad_(False);m.eval()
        r={k for k in reference.attn_processors if k.endswith("attn1.processor")}
        d={k for k in denoiser.attn_processors if k.endswith("attn1.processor")}
        if not r or r!=d:
            raise ValueError("STAGE_A_REFERENCE_LAYER_ADDRESS")
        self.expected=frozenset(r)
        self.image_context_dim=denoiser.config.cross_attention_dim
        self.text_context_dim=reference.config.cross_attention_dim
        if any(type(x) is not int or x<1 for x in (self.image_context_dim,self.text_context_dim)):
            raise ValueError("STAGE_A_NATIVE_CONTEXT_CONFIG")

    def task_modules(self):
        modules=(("reference",self.reference),("denoiser",self.denoiser))
        return modules if self.alpha_head is None else (*modules,("alpha_head",self.alpha_head))

    def train(self,mode=True):
        super().train(mode)
        for m in (self.vae,self.image_encoder,self.text_encoder):m.eval()
        return self

    @torch.no_grad()
    def text_context(self,prompts,device):
        t=self.tokenizer(prompts,padding="max_length",max_length=self.tokenizer.model_max_length,
                         truncation=True,return_tensors="pt")
        mask=t.attention_mask.to(device) if getattr(self.text_encoder.config,"use_attention_mask",False) else None
        return self.text_encoder(t.input_ids.to(device),attention_mask=mask)[0]

    @torch.no_grad()
    def encode(self,rgba):
        if not all(_frozen(m) for m in (self.vae,self.image_encoder,self.text_encoder)):
            raise ValueError("STAGE_A_FROZEN_ENCODERS")
        rgb=composite_white(rgba)
        shape=self.clip_processor.crop_size
        resized=F.interpolate(rgb.float(),size=(shape["height"],shape["width"]),
                              mode="bicubic",align_corners=False,antialias=True)
        mean=rgb.new_tensor(self.clip_processor.image_mean,dtype=torch.float32)[None,:,None,None]
        std=rgb.new_tensor(self.clip_processor.image_std,dtype=torch.float32)[None,:,None,None]
        pixels=((resized-mean)/std).to(next(self.image_encoder.parameters()).dtype)
        image=self.image_encoder(pixels).image_embeds.unsqueeze(1)
        if image.shape!=(rgba.shape[0],1,self.image_context_dim):
            raise ValueError("STAGE_A_CLIP_PROJECTED_IMAGE_DOMAIN")
        return self.latent(rgba),image

    @torch.no_grad()
    def latent(self,rgba):
        rgb=composite_white(rgba).to(next(self.vae.parameters()).dtype)
        if abs(float(self.vae.config.scaling_factor)-.18215)>1e-8:
            raise ValueError("STAGE_A_REFERENCE_VAE_SCALE")
        # Frozen VAE must produce identical target latents for noise creation
        # and objective evaluation, independent of denoiser AMP context.
        with torch.autocast(device_type=rgb.device.type,enabled=False):
            z=self.vae.encode(rgb*2-1).latent_dist.mode()*self.vae.config.scaling_factor
        if z.ndim!=4 or z.shape[1]!=4 or not bool(torch.isfinite(z).all()):
            raise ValueError("STAGE_A_NATIVE_LATENT")
        return z.unsqueeze(2)

    def predict(self,*,clean_ref,noisy,timestep,text,image,cfg=False):
        if (clean_ref.ndim!=5 or noisy.ndim!=5 or clean_ref.shape[:3]!=noisy.shape[:3]
            or clean_ref.shape[1:3]!=(4,1) or image.shape!=(noisy.shape[0],1,self.image_context_dim)
            or text.ndim!=3 or text.shape[0]!=noisy.shape[0] or text.shape[-1]!=self.text_context_dim):
            raise ValueError("STAGE_A_NATIVE_FORWARD_ABI")
        # Native graph owns the final reference block simplification, Q/K/V
        # projections, residuals and internal frame flattening. Per-step bank.
        bank={}
        self.reference(clean_ref,timestep,encoder_hidden_states=text,
                       cross_attention_kwargs={"mode":"w","ref_dict":bank})
        if set(bank)!=self.expected:
            raise RuntimeError("STAGE_A_NATIVE_WRITE_COVERAGE")
        out=self.denoiser(noisy,timestep,encoder_hidden_states=image,
                          cross_attention_kwargs={"mode":"r","ref_dict":bank,"is_cfg_guidance":cfg}).sample
        # Native UNet flattens frame into batch and returns (B*F,C,H,W).
        # F=1 is explicit here. Scheduler and objective retain B,C,F,H,W.
        if bank or out.shape!=noisy.squeeze(2).shape or not bool(torch.isfinite(out).all()):
            raise RuntimeError("STAGE_A_NATIVE_READ_COVERAGE_OR_OUTPUT")
        return out.unsqueeze(2)

    def objective(self,batch,*,scheduler,timesteps,noise,drop_image=None):
        batch.validate()
        ref,image=self.encode(batch.source_rgba); target=self.latent(batch.target_canonical_rgba)
        if (noise.shape!=target.shape or noise.dtype!=target.dtype or noise.device!=target.device
            or not bool(torch.isfinite(noise).all()) or timesteps.shape!=(1,)
            or timesteps.dtype!=torch.long or timesteps.device!=target.device
            or bool(((timesteps<0)|(timesteps>=scheduler.config.num_train_timesteps)).any())):
            raise ValueError("STAGE_A_NATIVE_NOISE")
        # Published training dropout probability is not specified. Explicit
        # caller mask selects the empty-text/zero-image branch; clean ref stays.
        if drop_image is not None:
            if drop_image.shape!=(1,) or drop_image.dtype!=torch.bool or drop_image.device!=target.device:
                raise ValueError("STAGE_A_NATIVE_DROPOUT")
            image=torch.where(drop_image[:,None,None],torch.zeros_like(image),image)
        prompt="" if drop_image is not None and bool(drop_image[0]) else PROMPT
        text=self.text_context([prompt],target.device)
        noisy=scheduler.add_noise(target,noise,timesteps)
        pred=self.predict(clean_ref=ref,noisy=noisy,timestep=timesteps,text=text,image=image)
        kind=scheduler.config.prediction_type
        truth=noise if kind=="epsilon" else scheduler.get_velocity(target,noise,timesteps) if kind=="v_prediction" else None
        if truth is None:raise ValueError("STAGE_A_NATIVE_PREDICTION_TYPE")
        diffusion=(pred.float()-truth.float()).square().mean()
        if self.alpha_head is None:
            return diffusion
        # Alpha input choice is an explicit training policy, not an implicit
        # checkpoint migration. Neither path changes diffusion gradients.
        with torch.autocast(device_type=target.device.type,enabled=False):
            alpha_latent=native_alpha_training_latent_v1(policy=self.alpha_training_policy,
                clean=target,noisy=noisy,pred=pred,timesteps=timesteps,scheduler=scheduler)
            logits=self.alpha_head(alpha_latent.squeeze(2),batch.target_canonical_rgba.shape[-2:])
            alpha=F.binary_cross_entropy_with_logits(logits.float(),batch.target_canonical_rgba[:,3:4].float())
        return diffusion+alpha

    @torch.no_grad()
    def _sample_latent(self,source_rgba,*,scheduler,generator,height=1024,width=640,steps=40,guidance=5.):
        if self.training or height%8 or width%8 or steps<1 or guidance<=1:
            raise ValueError("STAGE_A_NATIVE_SAMPLER_PROFILE")
        if (not isinstance(source_rgba,Tensor) or source_rgba.ndim!=4 or source_rgba.shape[:2]!=(1,4)
            or not source_rgba.is_floating_point() or not bool(torch.isfinite(source_rgba).all())
            or bool(((source_rgba<0)|(source_rgba>1)).any()) or any(n<8 or n%8 for n in source_rgba.shape[-2:])):
            raise ValueError("STAGE_A_NATIVE_SOURCE_PIXELS")
        ref,image=self.encode(source_rgba)
        text=self.text_context([""]*len(ref)+[PROMPT]*len(ref),ref.device)
        image=torch.cat((torch.zeros_like(image),image))
        ref=torch.cat((ref,ref))
        z=torch.randn((len(source_rgba),4,1,height//8,width//8),device=ref.device,
                      dtype=ref.dtype,generator=generator)*scheduler.init_noise_sigma
        scheduler.set_timesteps(steps,device=ref.device)
        for t in scheduler.timesteps:
            # The released pipeline keeps the clean reference in BOTH CFG
            # branches, applies scheduler input scaling to both, and uses eta0.
            pred=self.predict(clean_ref=scheduler.scale_model_input(ref,t),
                noisy=scheduler.scale_model_input(torch.cat((z,z)),t),
                timestep=t,text=text,image=image,cfg=True)
            u,c=pred.chunk(2)
            z=scheduler.step(u+guidance*(c-u),t,z,eta=0.,generator=generator).prev_sample
        if not bool(torch.isfinite(z).all()):
            raise ValueError("STAGE_A_NATIVE_SAMPLED_LATENT_NONFINITE")
        return z.squeeze(2)

    @torch.no_grad()
    def sample_rgb(self,source_rgba,**kwargs):
        z=self._sample_latent(source_rgba,**kwargs)
        rgb=(self.vae.decode(z/.18215).sample.float()+1)*.5
        return rgb.clamp(0,1)

    @torch.no_grad()
    def sample_rgba(self,source_rgba,*,scheduler,generator,height=1024,width=640,steps=40,guidance=5.):
        if (self.alpha_head is None or self.alpha_head.training or self.training
                or not _sha(getattr(self,"_verified_native_stage_a_task_sha256",None))
                or getattr(self,"_verified_native_sampling_scheduler_sha256",None)!=scheduler_identity_v1(scheduler)
                or self.alpha_training_policy not in NATIVE_ALPHA_TRAINING_POLICIES
                or getattr(self,"_verified_native_alpha_policy",None)!=self.alpha_training_policy):
            raise ValueError("STAGE_A_NATIVE_TRAINED_ALPHA_TASK_REQUIRED")
        z=self._sample_latent(source_rgba,scheduler=scheduler,generator=generator,
            height=height,width=width,steps=steps,guidance=guidance)
        rgb=(self.vae.decode(z/.18215).sample.float()+1)*.5
        with torch.autocast(device_type=z.device.type,enabled=False):
            alpha=self.alpha_head(z.float(),(height,width)).float().sigmoid()
        if not bool(torch.isfinite(rgb).all() and torch.isfinite(alpha).all()):
            raise ValueError("STAGE_A_NATIVE_RGBA_NONFINITE")
        return native_alpha_straight_rgba_v1(rgb.clamp(0,1),alpha)

def qualified_stage_a_update_v1(*,model,batch,optimizer,scheduler,timesteps,noise,
                                manifest_sha256,registry,drop_image=None,amp_dtype=None,return_gradient_audit=False):
    """Actual optimizer seam. No self-admission, no paired SDXL checkpoint reuse."""
    from .realsas_stageab_source_court_v2 import qualify_stageab_training_source_v2
    batch.validate()
    qualify_stageab_training_source_v2(stage=STAGE,batch=batch,
        dataset_manifest_sha256=manifest_sha256,trusted_source_registry=registry)
    # A loaded native graph/SD2.1 ancestor must be independently bound;
    # fixtures and arbitrary nn.Modules cannot use this update seam.
    pin=getattr(model,"_verified_native_stage_a_ancestor_sha256",None)
    row=registry[batch.source_render_qualification_key]
    if (not _sha(pin) or row.get("stage_a_pretrained_graph_sha256")!=pin
        or getattr(model,"_verified_native_training_scheduler_sha256",None)!=scheduler_identity_v1(scheduler)):
        raise RuntimeError("STAGE_A_NATIVE_ANCESTRY_NOT_QUALIFIED")
    expected={id(p) for _,m in model.task_modules() for p in m.parameters() if p.requires_grad}
    actual=[id(p) for g in optimizer.param_groups for p in g["params"]]
    if not expected or set(actual)!=expected or len(actual)!=len(expected):
        raise ValueError("STAGE_A_NATIVE_OPTIMIZER_OWNERSHIP")
    model.train()
    if any(getattr(m,"is_gradient_checkpointing",False) for m in (model.reference,model.denoiser)):
        raise ValueError("STAGE_A_NATIVE_REFERENCE_RECOMPUTE_UNQUALIFIED")
    optimizer.zero_grad(set_to_none=True)
    if amp_dtype not in (None,torch.bfloat16) or (amp_dtype is not None and batch.source_rgba.device.type!="cuda"):
        raise ValueError("STAGE_A_NATIVE_AMP_POLICY")
    with torch.autocast(device_type=batch.source_rgba.device.type,dtype=amp_dtype or torch.bfloat16,enabled=amp_dtype is not None):
        loss=model.objective(batch,scheduler=scheduler,timesteps=timesteps,noise=noise,drop_image=drop_image)
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("STAGE_A_NATIVE_NONFINITE_LOSS")
    loss.backward()
    audit={}
    for name,m in model.task_modules():
        grads=[p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("STAGE_A_NATIVE_GRADIENT_OWNERSHIP")
        norm=sum(float(g.detach().float().norm())**2 for g in grads)**.5
        import math
        if not math.isfinite(norm) or norm<=0:
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("STAGE_A_NATIVE_GRADIENT_OWNERSHIP")
        audit[name]=norm
    optimizer.step()
    return (loss.detach(),audit) if return_gradient_audit else loss.detach()

# The original Stage A released dependency set is intentionally isolated from
# the SDXL/MVAdapter experiment. Load only local safetensors snapshots.
def scheduler_identity_v1(scheduler):
    config=dict(scheduler.config)
    betas=scheduler.betas.detach().float().cpu().contiguous()
    return sha256(json.dumps(config,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
                  +b"\0"+betas.numpy().tobytes()).hexdigest()

@dataclass(frozen=True)
class NativeStageABootstrapPinV1:
    base_repo: str
    base_revision: str
    base_tree_sha256: str
    clip_projection_tree_sha256: str
    scheduler_tree_sha256: str
    commercial_review_record_sha256: str
    reference_code_commit: str=UPSTREAM_COMMIT

    def validate(self):
        if (self.base_repo not in ("stabilityai/stable-diffusion-2-1","stabilityai/stable-diffusion-2-1-base")
            or type(self.base_revision) is not str or len(self.base_revision)!=40
            or any(c not in "0123456789abcdef" for c in self.base_revision)
            or self.reference_code_commit!=UPSTREAM_COMMIT
            or any(not _sha(x) for x in (self.base_tree_sha256,self.clip_projection_tree_sha256,
                self.scheduler_tree_sha256,self.commercial_review_record_sha256))):
            raise ValueError("STAGE_A_NATIVE_BOOTSTRAP_PIN")

def load_native_stage_a_bootstrap_v1(*,pin,base_root,clip_root,scheduler_root,code_root,device="cpu",
                                      native_alpha=True,alpha_training_policy=NATIVE_ALPHA_POLICY):
    """Load the reference-shaped SD2.1 initialization, not a trained task.

    Pin metadata must come from the independent source/rights review. The
    local snapshot digest authenticates bytes against that decision.
    The actual training schedule is derived from the verified scheduler
    config; exact upstream training noise/dropout remains an open audit row.
    """
    from .realsas_sdxl_mvadapter_pretrain_v1 import pinned_source_tree_sha256_v1
    if type(pin) is not NativeStageABootstrapPinV1:
        raise ValueError("STAGE_A_NATIVE_BOOTSTRAP_PIN")
    pin.validate()
    roots=[Path(x).resolve(strict=True) for x in (base_root,clip_root,scheduler_root)]
    for root,expected in zip(roots,(pin.base_tree_sha256,pin.clip_projection_tree_sha256,pin.scheduler_tree_sha256)):
        # Never fall back to pickle or auto-download from Hub.
        if any(p.is_symlink() or p.suffix.lower() in (".bin",".pt",".pth",".ckpt",".pkl")
               for p in root.rglob("*")):
            raise ValueError("STAGE_A_NATIVE_SNAPSHOT_UNSAFE")
        if pinned_source_tree_sha256_v1(root,suffixes=(".json",".safetensors",".txt",".md",".model"))!=expected:
            raise ValueError("STAGE_A_NATIVE_SNAPSHOT_DRIFT")
    base,clip,schedule=roots
    rclass,dclass=native_classes_v1(code_root)
    from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler
    from transformers import CLIPTextModel, CLIPTokenizer, CLIPVisionModelWithProjection, CLIPImageProcessor
    from safetensors.torch import load_file
    unet_file=base/"unet"/"diffusion_pytorch_model.safetensors"
    if not unet_file.is_file():
        raise ValueError("STAGE_A_NATIVE_UNET_SAFE_WEIGHTS")
    source=load_file(str(unet_file),device="cpu")
    cfg=json.loads((base/"unet"/"config.json").read_text())
    if cfg.get("in_channels")!=4 or cfg.get("out_channels")!=4 or type(cfg.get("cross_attention_dim")) is not int:
        raise ValueError("STAGE_A_NATIVE_BASE_GRAPH")
    common=dict(camera_embedding_type="e_de_da_sincos",num_views=1,sample_size=96,
        zero_init_conv_in=False,zero_init_camera_projection=False,
        projection_class_embeddings_input_dim=10,joint_attention=False,in_channels=4,
        out_channels=4,local_crossattn=True,use_safetensors=True,local_files_only=True,
        output_loading_info=True,low_cpu_mem_usage=False)
    reference,ri=rclass.from_pretrained_2d(str(base),subfolder="unet",**common)
    denoiser,di=dclass.from_pretrained_2d(str(base),subfolder="unet",**common)
    # All live inherited parameters must actually equal the original bytes.
    # Projection class conditioning exists but is unused in reference A;
    # the last reference block deliberately has a reduced parameter set.
    # Do not accept arbitrary missing keys or shape mismatches.
    tail="up_blocks.3.attentions.2."
    for net,info,is_ref in ((reference,ri,True),(denoiser,di,False)):
        if (info.get("mismatched_keys") or info.get("error_msgs")
            or any(not k.startswith("class_embedding.") for k in info.get("missing_keys",()))
            or any(not (is_ref and k.startswith(tail)) for k in info.get("unexpected_keys",()))):
            raise ValueError("STAGE_A_NATIVE_BASE_TRANSFER_REPORT")
        copied=0
        for name,p in net.named_parameters():
            if name.startswith("class_embedding."):
                p.requires_grad_(False)
                continue
            v=source.get(name)
            if v is None or p.shape!=v.shape or not torch.equal(p.detach().cpu(),v.to(p.dtype)):
                raise ValueError("STAGE_A_NATIVE_BASE_TRANSFER:"+name)
            copied+=p.numel()
        if copied==0:raise ValueError("STAGE_A_NATIVE_EMPTY_TRANSFER")
    del source
    vae=AutoencoderKL.from_pretrained(str(base),subfolder="vae",local_files_only=True,use_safetensors=True)
    text=CLIPTextModel.from_pretrained(str(base/"text_encoder"),local_files_only=True,use_safetensors=True)
    tokenizer=CLIPTokenizer.from_pretrained(str(base/"tokenizer"),local_files_only=True)
    image=CLIPVisionModelWithProjection.from_pretrained(str(clip),local_files_only=True,use_safetensors=True)
    processor=CLIPImageProcessor() # released inference uses default processor
    if (text.config.hidden_size!=reference.config.cross_attention_dim
        or image.config.projection_dim!=denoiser.config.cross_attention_dim
        or reference.config.cross_attention_dim!=cfg["cross_attention_dim"]
        or denoiser.config.cross_attention_dim!=cfg["cross_attention_dim"]):
        raise ValueError("STAGE_A_NATIVE_CLIP_ANCESTRY_CONTEXT")
    ddim=DDIMScheduler.from_pretrained(str(schedule),local_files_only=True)
    # Verify zero terminal cumulative SNR from the loaded bytes. Do not
    # silently rescale a different scheduler.
    if not bool(ddim.alphas_cumprod[-1]<=1.e-7):
        raise ValueError("STAGE_A_NATIVE_ZERO_TERMINAL_SNR_REQUIRED")
    train=DDPMScheduler.from_config(ddim.config)
    if not torch.equal(train.betas,ddim.betas):
        raise ValueError("STAGE_A_NATIVE_TRAIN_SAMPLER_BETA_DRIFT")
    model=NativeSingleReferenceCanonicalizerV1(reference=reference,denoiser=denoiser,
        vae=vae,image_encoder=image,text_encoder=text,tokenizer=tokenizer,clip_processor=processor,
        native_alpha=native_alpha,alpha_training_policy=alpha_training_policy).to(device)
    # Keep the training graph in FP32 until a separately qualified AMP
    # policy is selected; paper does not publish the full optimizer recipe.
    from dataclasses import asdict
    ancestry=sha256(json.dumps({"pin":asdict(pin),"native_context_dim":cfg["cross_attention_dim"],
        "training_scheduler":scheduler_identity_v1(train),"sampling_scheduler":scheduler_identity_v1(ddim),
        "initialization":"SD21_NATIVE_REFERENCE_GRAPH_NOT_TRAINED",
        "trainability":"FULL_INHERITED_UNETS_EXCEPT_UNUSED_CLASS_EMBEDDING_CANDIDATE"},
        sort_keys=True,separators=(",",":")).encode()).hexdigest()
    model._verified_native_stage_a_ancestor_sha256=ancestry
    model._verified_native_training_scheduler_sha256=scheduler_identity_v1(train)
    model._verified_native_sampling_scheduler_sha256=scheduler_identity_v1(ddim)
    model.eval()
    return model,train,ddim
