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
    classes=[]
    for name,cls in (
        ("canonicalize.models.unet_mv2d_ref","UNetMV2DRefModel"),
        ("canonicalize.models.unet_mv2d_condition","UNetMV2DConditionModel"),
    ):
        m=importlib.import_module(name)
        if Path(m.__file__).resolve()!=root/(name.replace(".","/")+".py"):
            raise ValueError("STAGE_A_NATIVE_IMPORT_DRIFT")
        classes.append(getattr(m,cls))
    # Also reject a previously imported shadow package dependency.
    import sys
    for name,m in tuple(sys.modules.items()):
        if name=="canonicalize" or name.startswith("canonicalize."):
            file=getattr(m,"__file__",None)
            if file is not None and not Path(file).resolve().is_relative_to(root/"canonicalize"):
                raise ValueError("STAGE_A_NATIVE_IMPORT_DRIFT")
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
    def __init__(self,*,reference,denoiser,vae,image_encoder,text_encoder,tokenizer,clip_processor):
        super().__init__()
        if reference is denoiser:
            raise ValueError("STAGE_A_DISTINCT_REFERENCE")
        self.reference=reference; self.denoiser=denoiser; self.vae=vae
        self.image_encoder=image_encoder; self.text_encoder=text_encoder
        self.tokenizer=tokenizer; self.clip_processor=clip_processor
        for m in (vae,image_encoder,text_encoder):
            m.requires_grad_(False);m.eval()
        r={k for k in reference.attn_processors if k.endswith("attn1.processor")}
        d={k for k in denoiser.attn_processors if k.endswith("attn1.processor")}
        if not r or r!=d:
            raise ValueError("STAGE_A_REFERENCE_LAYER_ADDRESS")
        self.expected=frozenset(r)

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
        if image.shape!=(rgba.shape[0],1,768):
            raise ValueError("STAGE_A_CLIP_PROJECTED_IMAGE_DOMAIN")
        return self.latent(rgba),image

    @torch.no_grad()
    def latent(self,rgba):
        rgb=composite_white(rgba).to(next(self.vae.parameters()).dtype)
        if abs(float(self.vae.config.scaling_factor)-.18215)>1e-8:
            raise ValueError("STAGE_A_REFERENCE_VAE_SCALE")
        z=self.vae.encode(rgb*2-1).latent_dist.mode()*self.vae.config.scaling_factor
        if z.ndim!=4 or z.shape[1]!=4 or not bool(torch.isfinite(z).all()):
            raise ValueError("STAGE_A_NATIVE_LATENT")
        return z.unsqueeze(2)

    def predict(self,*,clean_ref,noisy,timestep,text,image,cfg=False):
        if (clean_ref.ndim!=5 or noisy.ndim!=5 or clean_ref.shape[:3]!=noisy.shape[:3]
            or clean_ref.shape[1:3]!=(4,1) or image.shape!=(noisy.shape[0],1,768)
            or text.ndim!=3 or text.shape[0]!=noisy.shape[0] or text.shape[-1]!=768):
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
        if bank or out.shape!=noisy.shape or not bool(torch.isfinite(out).all()):
            raise RuntimeError("STAGE_A_NATIVE_READ_COVERAGE_OR_OUTPUT")
        return out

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
        return (pred.float()-truth.float()).square().mean()

    @torch.no_grad()
    def sample_rgb(self,source_rgba,*,scheduler,generator,height=1024,width=640,steps=40,guidance=5.):
        if self.training or height%8 or width%8 or steps<1 or guidance<=1:
            raise ValueError("STAGE_A_NATIVE_SAMPLER_PROFILE")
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
        rgb=(self.vae.decode(z.squeeze(2)/.18215).sample.float()+1)*.5
        return rgb.clamp(0,1) # RGB white composite, NOT fabricated RGBA

def qualified_stage_a_update_v1(*,model,batch,optimizer,scheduler,timesteps,noise,
                                manifest_sha256,registry,drop_image=None):
    """Actual optimizer seam. No self-admission, no paired SDXL checkpoint reuse."""
    from .realsas_stageab_source_court_v2 import qualify_stageab_training_source_v2
    batch.validate()
    qualify_stageab_training_source_v2(stage=STAGE,batch=batch,
        dataset_manifest_sha256=manifest_sha256,trusted_source_registry=registry)
    # A loaded native graph/SD2.1 ancestor must be independently bound;
    # fixtures and arbitrary nn.Modules cannot use this update seam.
    pin=getattr(model,"_verified_native_stage_a_ancestor_sha256",None)
    row=registry[batch.source_render_qualification_key]
    if not _sha(pin) or row.get("stage_a_pretrained_graph_sha256")!=pin:
        raise RuntimeError("STAGE_A_NATIVE_ANCESTRY_NOT_QUALIFIED")
    expected={id(p) for m in (model.reference,model.denoiser) for p in m.parameters() if p.requires_grad}
    actual=[id(p) for g in optimizer.param_groups for p in g["params"]]
    if not expected or set(actual)!=expected or len(actual)!=len(expected):
        raise ValueError("STAGE_A_NATIVE_OPTIMIZER_OWNERSHIP")
    model.train()
    if any(getattr(m,"is_gradient_checkpointing",False) for m in (model.reference,model.denoiser)):
        raise ValueError("STAGE_A_NATIVE_REFERENCE_RECOMPUTE_UNQUALIFIED")
    optimizer.zero_grad(set_to_none=True)
    loss=model.objective(batch,scheduler=scheduler,timesteps=timesteps,noise=noise,drop_image=drop_image)
    loss.backward()
    for m in (model.reference,model.denoiser):
        grads=[p.grad for p in m.parameters() if p.requires_grad and p.grad is not None]
        if not grads or not all(bool(torch.isfinite(g).all()) for g in grads) or not any(bool(g.abs().sum()>0) for g in grads):
            optimizer.zero_grad(set_to_none=True)
            raise RuntimeError("STAGE_A_NATIVE_GRADIENT_OWNERSHIP")
    optimizer.step()
    return loss.detach()
