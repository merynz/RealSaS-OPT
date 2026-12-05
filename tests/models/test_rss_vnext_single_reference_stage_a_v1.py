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
    class Config(dict):
        __getattr__=dict.__getitem__
    config=Config(num_train_timesteps=100,prediction_type="epsilon")
    betas=torch.linspace(.001,.02,100)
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
    r=dict(schema=SCHEMA,admission_status=AUTHORITY,stage=STAGE,split="TRAIN",dataset_manifest_sha256="a"*64,
        source_render_qualification_key="a",generated_model_prediction_as_teacher=False,
        source_3d_renders_independently_audited=True,original_observed_view_count=1,
        canonical_reference_count=1,source_pose_independently_replayed=True,
        canonical_pose_independently_replayed=True,source_appearance_independently_reviewed=True,
        source_back_used_as_student_input=False,source_missing_geometry_synthesized_as_truth=False,
        pose_policy="SOURCE_ARBITRARY_POSE_TO_CANONICAL_A_POSE_V1",canonical_pose_kind="A_POSE",
        same_native_rig_and_actor_independently_verified=True,source_pose_used_as_student_metadata=False,
        source_to_canonical_pose_relation="NONIDENTITY_POSE_TRANSFER",source_to_canonical_pose_relation_independently_verified=True,
        canonical_pose_state_sha256="c"*64,native_rig_binding_sha256="d"*64,canonical_pose_program_sha256="e"*64,
        **source_stageab_tensor_digests_v2(STAGE,b))
    for k in ("source_pose_state_sha256","canonical_state_sha256","source_render_recipe_sha256",
        "canonical_render_recipe_sha256","stage_a_pretrained_graph_sha256","source_asset_sha256",
        "native_source_receipt_sha256"):r[k]="b"*64
    kw=dict(stage=STAGE,batch=b,dataset_manifest_sha256="a"*64,trusted_source_registry={"a":r})
    assert len(qualify_stageab_training_source_v2(**kw))==64
    from dataclasses import replace
    with pytest.raises(ValueError,match="NATIVE_SOURCE_RECEIPT_DRIFT"):
        qualify_stageab_training_source_v2(**{**kw,"batch":replace(b,target_canonical_rgba=b.target_canonical_rgba*.9)})
    with pytest.raises(ValueError,match="SOURCE_TRUTH_NOT_REGISTERED"):
        qualify_stageab_training_source_v2(**{**kw,"trusted_source_registry":{}})
    for split in ("VAL","UNSEEN_TEST",None):
        r["split"]=split
        with pytest.raises(ValueError,match="NATIVE_SOURCE_RECEIPT_DRIFT"):
            qualify_stageab_training_source_v2(**kw)
    r["split"]="TRAIN"
    r["canonical_pose_state_sha256"]=r["source_pose_state_sha256"]
    with pytest.raises(ValueError,match="POSE_RELATION_DRIFT"):qualify_stageab_training_source_v2(**kw)
    r["canonical_pose_state_sha256"]="c"*64
    r["source_back_used_as_student_input"]=True
    with pytest.raises(ValueError):qualify_stageab_training_source_v2(**kw)


def test_native_pilot_optimizer_resume_and_exact_task_export(tmp_path):
    # Controlled tiny fixture, not a real SD2.1/GPU admission.
    from models.rss_vnext.realsas_single_reference_stage_a_v1 import scheduler_identity_v1
    from models.rss_vnext.realsas_single_reference_stage_a_trainer_v1 import (
        NativeStageAOptimizerV1,NativeStageACurriculumV1,load_native_stage_a_task_v1)
    import torch.nn.functional as F
    from dataclasses import replace
    from models.rss_vnext.realsas_stageab_source_court_v2 import source_stageab_tensor_digests_v2

    # Fixture VAE's latent size stays small at production pixel resolution.
    class TinyVAE(VAE):
        def encode(self,x):
            return super().encode(F.adaptive_avg_pool2d(x,(8,8)))
    model,b=fixture()
    model.vae=TinyVAE().requires_grad_(False).eval()
    schedule=Scheduler()
    model._verified_native_stage_a_ancestor_sha256="b"*64
    model._verified_native_training_scheduler_sha256=scheduler_identity_v1(schedule)
    rows={};batches=[]
    for res in (512,768,1024):
        x=F.interpolate(b.source_rgba,size=(res,res),mode="nearest").clone()
        x[:,:3]=.8
        y=F.interpolate(b.target_canonical_rgba,size=(res,res),mode="nearest")
        mask=torch.ones(1,1,res,res)
        batch=replace(b,source_rgba=x,target_canonical_rgba=y,source_valid=mask,
                      target_valid=mask,source_render_qualification_key=str(res))
        row=dict(schema=SCHEMA,admission_status=AUTHORITY,stage=STAGE,split="TRAIN",dataset_manifest_sha256="a"*64,
            source_render_qualification_key=str(res),generated_model_prediction_as_teacher=False,
            source_3d_renders_independently_audited=True,original_observed_view_count=1,
            canonical_reference_count=1,source_pose_independently_replayed=True,
            canonical_pose_independently_replayed=True,source_appearance_independently_reviewed=True,
            source_back_used_as_student_input=False,source_missing_geometry_synthesized_as_truth=False,
        pose_policy="SOURCE_ARBITRARY_POSE_TO_CANONICAL_A_POSE_V1",canonical_pose_kind="A_POSE",
        same_native_rig_and_actor_independently_verified=True,source_pose_used_as_student_metadata=False,
        source_to_canonical_pose_relation="NONIDENTITY_POSE_TRANSFER",source_to_canonical_pose_relation_independently_verified=True,
        canonical_pose_state_sha256="c"*64,native_rig_binding_sha256="d"*64,canonical_pose_program_sha256="e"*64,
            **source_stageab_tensor_digests_v2(STAGE,batch))
        for k in ("source_pose_state_sha256","canonical_state_sha256","source_render_recipe_sha256",
            "canonical_render_recipe_sha256","stage_a_pretrained_graph_sha256","source_asset_sha256",
            "native_source_receipt_sha256"):row[k]="b"*64
        rows[str(res)]=row;batches.append(batch)
    plan=NativeStageACurriculumV1((1,1,1),.1,(.9,.999),.01,1e-8,42,"FP32","c"*64)
    def make(m):
        return NativeStageAOptimizerV1(model=m,training_scheduler=schedule,
            source_manifest_sha256="a"*64,trusted_source_registry=rows,curriculum=plan)
    from copy import deepcopy
    # Direct optimizer entry point must reject evaluation assets, not merely
    # rely on the surrounding pilot iterator to filter them.
    rows["validation"]={**rows["512"],"source_render_qualification_key":"validation","split":"VAL"}
    t=make(model)
    before={n:p.detach().clone() for n,p in model.named_parameters()}
    with pytest.raises(ValueError,match="NATIVE_SOURCE_RECEIPT_DRIFT"):
        t.train_step(replace(batches[0],source_render_qualification_key="validation"))
    assert t.step==0 and not t.optimizer.state
    for n,p in model.named_parameters():
        torch.testing.assert_close(p,before[n],rtol=0,atol=0)
    with pytest.raises(ValueError,match="RESOLUTION_DRIFT"):t.train_step(batches[1])
    first=t.train_step(batches[0])
    assert first.resolution==512 and first.learning_rate==5e-5
    with pytest.raises(ValueError,match="INCOMPLETE"):t.export_trained_task_weights(tmp_path/"early.pt")
    saved=t.save_resume_checkpoint(tmp_path/"resume.pt")
    forged=torch.load(tmp_path/"resume.pt",map_location="cpu",weights_only=True)
    forged["nonidentity_pose_steps"]={512:0,768:1,1024:0}
    wrong=tmp_path/"wrong-coverage.pt"
    torch.save(forged,wrong)
    from hashlib import sha256
    rejected=make(deepcopy(model))
    with pytest.raises(ValueError,match="RESUME_POSE_COVERAGE_DRIFT"):
        rejected.load_resume_checkpoint(wrong,expected_sha256=sha256(wrong.read_bytes()).hexdigest())
    assert rejected.step==0 and not rejected.optimizer.state
    resumed=make(deepcopy(model))
    resumed.load_resume_checkpoint(tmp_path/"resume.pt",expected_sha256=saved)
    assert resumed.step==1
    # Same next noise and dropout from the saved local generator.
    a=t.train_step(batches[1]);z=resumed.train_step(batches[1])
    torch.testing.assert_close(a.total_loss,z.total_loss,rtol=0,atol=0)
    resumed.train_step(batches[2])
    out=tmp_path/"task.pt";h=resumed.export_trained_task_weights(out)
    restored=deepcopy(model)
    receipt=load_native_stage_a_task_v1(model=restored,path=out,expected_sha256=h,
        expected_curriculum_sha256=plan.digest,expected_corpus_sha256="a"*64)
    assert receipt["trained_steps"]==3 and not receipt["product_release_qualified"]


def test_native_import_uses_verified_checkout_and_restores_path(tmp_path,monkeypatch):
    import sys
    from models.rss_vnext import realsas_single_reference_stage_a_v1 as a
    monkeypatch.setattr(a,"verify_native_code_v1",lambda root:tmp_path)
    original=list(sys.path)
    def load(name):
        assert sys.path[0]==str(tmp_path)
        return NS(__file__=str(tmp_path/(name.replace(".","/")+".py")),
            UNetMV2DRefModel=Net,UNetMV2DConditionModel=Net)
    monkeypatch.setattr(a.importlib,"import_module",load)
    assert a.native_classes_v1(tmp_path)==(Net,Net)
    assert sys.path==original
    def fail(name):
        raise ImportError("fixture")
    monkeypatch.setattr(a.importlib,"import_module",fail)
    with pytest.raises(ImportError,match="fixture"):
        a.native_classes_v1(tmp_path)
    assert sys.path==original
    monkeypatch.setitem(sys.modules,"canonicalize",NS(__file__=str(tmp_path.parent/"foreign.py")))
    with pytest.raises(ValueError,match="NATIVE_IMPORT_DRIFT"):
        a.native_classes_v1(tmp_path)
    assert sys.path==original


def test_native_alpha_head_adds_supervision_without_changing_diffusion_gradients():
    from copy import deepcopy
    from models.rss_vnext.realsas_sdxl_stage_a_source_training_v2 import SDXLCanonicalAlphaHeadV2
    from models.rss_vnext.realsas_single_reference_stage_a_trainer_v1 import _tensor_snapshot
    rgb,b=fixture()
    b.source_rgba[:,:3]=.8
    b.target_canonical_rgba[:,3:4,:,:4]=.25
    rgba=deepcopy(rgb)
    rgba.alpha_head=SDXLCanonicalAlphaHeadV2()
    n=torch.randn(1,4,1,8,8,generator=torch.Generator().manual_seed(17))
    kw=dict(scheduler=Scheduler(),timesteps=torch.tensor([10]),noise=n)
    rgb.objective(b,**kw).backward()
    rgba.objective(b,**kw).backward()
    for a,z in ((rgb.reference,rgba.reference),(rgb.denoiser,rgba.denoiser)):
        torch.testing.assert_close(a.w.grad,z.w.grad,atol=0,rtol=0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in rgba.alpha_head.parameters())
    assert sum(float(p.grad.abs().sum()) for p in rgba.alpha_head.parameters())>0
    assert rgba.vae.w.grad is None
    assert any(k.startswith("alpha_head.") for k in _tensor_snapshot(rgba))
    rgba.eval()
    with pytest.raises(ValueError,match="TRAINED_ALPHA_TASK_REQUIRED"):
        rgba.sample_rgba(b.source_rgba,scheduler=Scheduler(),generator=torch.Generator().manual_seed(1),
                         height=64,width=64,steps=1)


@pytest.mark.parametrize("kind",["epsilon","v_prediction"])
def test_detached_predicted_alpha_uses_exact_scheduler_x0(kind):
    from models.rss_vnext.realsas_single_reference_stage_a_v1 import (
        NATIVE_ALPHA_POLICY,NATIVE_PREDICTED_ALPHA_POLICY,native_alpha_training_latent_v1)
    clean=torch.randn(2,4,1,2,2);noise=torch.randn_like(clean)
    a=torch.tensor([.25,0.]).view(2,1,1,1,1)
    noisy=a.sqrt()*clean+(1-a).sqrt()*noise
    pred=(noise if kind=="epsilon" else a.sqrt()*noise-(1-a).sqrt()*clean).clone().requires_grad_()
    scheduler=NS(alphas_cumprod=torch.tensor([.25,0.]),config=NS(prediction_type=kind))
    args=dict(clean=clean,noisy=noisy,pred=pred,timesteps=torch.tensor([0,1]),scheduler=scheduler)
    got=native_alpha_training_latent_v1(policy=NATIVE_PREDICTED_ALPHA_POLICY,**args)
    torch.testing.assert_close(got,clean,atol=1e-6,rtol=1e-6)
    assert not got.requires_grad
    wrong=native_alpha_training_latent_v1(policy=NATIVE_PREDICTED_ALPHA_POLICY,**{**args,"pred":pred+1.})
    assert not torch.allclose(wrong[0],clean[0])
    if kind=="epsilon":
        torch.testing.assert_close(wrong[1],clean[1],rtol=0,atol=0)
    else:
        assert not torch.allclose(wrong[1],clean[1])
    head=nn.Conv2d(4,1,1);head(got.squeeze(2)).mean().backward()
    assert head.weight.grad is not None and pred.grad is None
    assert torch.equal(native_alpha_training_latent_v1(policy=NATIVE_ALPHA_POLICY,**args),clean)
