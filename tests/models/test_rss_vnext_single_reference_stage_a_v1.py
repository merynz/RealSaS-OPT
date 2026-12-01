import torch
import pytest
from types import SimpleNamespace as NS
from torch import nn
from models.rss_vnext.realsas_single_reference_stage_a_v1 import (
    NativeSingleReferenceCanonicalizerV1,SingleReferenceSourceBatchV1,curriculum_lr_v1,STAGE)
from models.rss_vnext.realsas_stageab_source_court_v2 import (
    SCHEMA,AUTHORITY,source_stageab_tensor_digests_v2,qualify_stageab_training_source_v2)

class Net(nn.Module):
    def __init__(self,ref):
        super().__init__();self.w=nn.Parameter(torch.tensor(.4));self.ref=ref
        self.attn_processors={"layer.attn1.processor":None};self.calls=[]
        self.config=NS(cross_attention_dim=768)
    def forward(self,x,t,encoder_hidden_states,cross_attention_kwargs):
        self.calls.append((x.detach().clone(),t,encoder_hidden_states.detach().clone()))
        bank=cross_attention_kwargs["ref_dict"]
        if self.ref:
            bank["layer.attn1.processor"]=x.mean()*self.w
            return NS(sample=x)
        return NS(sample=(x*self.w+bank.pop("layer.attn1.processor")+encoder_hidden_states.mean()).squeeze(2))

class VAE(nn.Module):
    def __init__(self):
        super().__init__();self.w=nn.Parameter(torch.tensor(1.));self.config=NS(scaling_factor=.18215)
    def encode(self,x):
        z=torch.cat((x,x[:,:1]),1)
        return NS(latent_dist=NS(mode=lambda:z))
    def decode(self,x):return NS(sample=x[:,:3])
class Image(nn.Module):
    def __init__(self):
        super().__init__();self.w=nn.Parameter(torch.tensor(1.))
    def forward(self,x):return NS(image_embeds=x.mean((1,2,3))[:,None].expand(-1,768))
class Text(nn.Module):
    def __init__(self):
        super().__init__();self.w=nn.Parameter(torch.tensor(1.));self.config=NS(use_attention_mask=False)
    def forward(self,x,attention_mask=None):return (x.float()[...,None].expand(-1,-1,768),)
class Tok:
    model_max_length=2
    def __call__(self,prompts,**kw):
        return NS(input_ids=torch.tensor([[int(bool(p))]*2 for p in prompts]))
class Scheduler:
    config=NS(num_train_timesteps=100,prediction_type="epsilon")
    init_noise_sigma=1.
    def add_noise(self,z,n,t):return z+n
    def set_timesteps(self,steps,device):self.timesteps=torch.arange(steps-1,-1,-1,device=device)
    def scale_model_input(self,z,t):return z
    def step(self,p,t,z,**kw):return NS(prev_sample=z-.1*p)

def fixture():
    m=NativeSingleReferenceCanonicalizerV1(reference=Net(True),denoiser=Net(False),
        vae=VAE(),image_encoder=Image(),text_encoder=Text(),tokenizer=Tok(),
        clip_processor=NS(crop_size={"height":8,"width":8},image_mean=[0]*3,image_std=[1]*3))
    x=torch.full((1,4,8,8),.5);x[:,3]=1
    y=x.clone();y[:,:3]=.7
    mask=torch.ones(1,1,8,8)
    return m,SingleReferenceSourceBatchV1(x,y,mask,mask,"a")

def test_clean_reference_both_gradients_and_fixed_text():
    m,b=fixture();t=torch.tensor([10])
    # Nonzero clean reference so fixture reference parameter has gradient.
    b.source_rgba[:,:3]=.8
    n=torch.randn(1,4,1,8,8)
    loss=m.objective(b,scheduler=Scheduler(),timesteps=t,noise=n)
    loss.backward()
    assert m.reference.w.grad.abs()>0 and m.denoiser.w.grad.abs()>0
    torch.testing.assert_close(m.reference.calls[0][0],m.latent(b.source_rgba))
    assert m.reference.calls[0][1] is t and m.denoiser.calls[0][1] is t
    assert (m.reference.calls[0][2]==1).all()
    assert m.vae.w.grad is None

def test_cfg_keeps_reference_in_both_branches():
    m,b=fixture();m.eval()
    rgb=m.sample_rgb(b.source_rgba,scheduler=Scheduler(),generator=torch.Generator().manual_seed(9),
                     height=64,width=64,steps=2)
    assert rgb.shape==(1,3,8,8)
    for r,d in zip(m.reference.calls,m.denoiser.calls):
        torch.testing.assert_close(r[0][0],r[0][1])
        assert (r[2][0]==0).all() and (r[2][1]==1).all()
        assert (d[2][0]==0).all()
    assert curriculum_lr_v1(512)==5e-5 and curriculum_lr_v1(1024)==1e-5

def test_native_source_court_single_input_and_pixels():
    m,b=fixture()
    r=dict(schema=SCHEMA,admission_status=AUTHORITY,stage=STAGE,dataset_manifest_sha256="a"*64,
        source_render_qualification_key="a",generated_model_prediction_as_teacher=False,
        source_3d_renders_independently_audited=True,original_observed_view_count=1,
        canonical_reference_count=1,source_pose_independently_replayed=True,
        canonical_pose_independently_replayed=True,source_appearance_independently_reviewed=True,
        source_back_used_as_student_input=False,source_missing_geometry_synthesized_as_truth=False,
        **source_stageab_tensor_digests_v2(STAGE,b))
    for k in ("source_pose_state_sha256","canonical_state_sha256","source_render_recipe_sha256",
        "canonical_render_recipe_sha256","stage_a_pretrained_graph_sha256","source_asset_sha256",
        "native_source_receipt_sha256"):r[k]="b"*64
    kw=dict(stage=STAGE,batch=b,dataset_manifest_sha256="a"*64,trusted_source_registry={"a":r})
    assert len(qualify_stageab_training_source_v2(**kw))==64
    r["source_back_used_as_student_input"]=True
    with pytest.raises(ValueError):qualify_stageab_training_source_v2(**kw)
