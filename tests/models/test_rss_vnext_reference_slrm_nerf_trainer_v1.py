import pytest
import torch
from torch import nn
from models.rss_vnext.reference_slrm_nerf_trainer_v1 import (
    reference_camera_rays_v1, reference_nerf_losses_v1, NativeNeRFBatchV1,
    NativeNeRFModelV1, NativeNeRFTrainerV1, NativeNeRFConfigV1,
    PHASE2_CONTINUE, RENDER_SCHEMA, AUTHORITY, native_render_tensor_sha256_v1,
)
from models.rss_vnext.reference_slrm_representation_v1 import (
    NativeSLRMRepresentationV1,PAPER_STAGE1,PROFILE,
)
from models.rss_vnext.reference_slrm_field_v1 import ReferenceNeRFFieldV1
from models.rss_vnext.factory_reference_layer_bank_v1 import (
    SCHEMA, ACTOR_FIELDS, actor_truth_digest, semantic_policy_digest,
)
from models.rss_vnext.realsas_stageab_source_court_v2 import source_tensor_bytes_sha256_v2 as digest


def test_reference_camera_pixel_centers_and_blender_sign():
    c=torch.eye(4)[None]
    c[0,2,3]=2.
    k=torch.tensor([[[1.,0.,.5],[0.,1.,.5],[0.,0.,1.]]])
    o,d=reference_camera_rays_v1(c,k,2)
    torch.testing.assert_close(o,torch.tensor([0.,0.,2.]).expand(1,4,3))
    raw=torch.tensor([[[-.25,.25,-1.],[.25,.25,-1.],
                       [-.25,-.25,-1.],[.25,-.25,-1.]]])
    torch.testing.assert_close(d,torch.nn.functional.normalize(raw,dim=-1))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(1))
    def forward(self,rgb,camera):
        return (rgb.mean((2,3,4))*self.weight).reshape(-1,1,1).expand(-1,401,768)


class Transformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_lora_A=nn.Parameter(torch.ones(1))
        self.q_lora_B=nn.Parameter(torch.zeros(1))
    def forward(self,tokens):
        v=tokens.mean((1,2))+self.q_lora_A*self.q_lora_B
        return v.reshape(-1,1,1,1,1).expand(-1,3,80,64,64)


class FixtureRepresentation(NativeSLRMRepresentationV1):
    def register_base_weights_after_backward(self):
        # Only the fixture has no native LoRA-Torch mutable base parameters.
        pass


class SmallRasterFixtureConfig(NativeNeRFConfigV1):
    @property
    def size(self):
        return 8


class FixturePerceptual(nn.Module):
    def forward(self,a,b):
        # Explicit fixture only: native trainer rejects this in production.
        return (a-b).abs().mean()


def batch_and_registries(phase):
    sha="a"*64
    roles=["hair","face","body","cloth"]
    policy=dict(schema_id="REFERENCE",roles=roles,
                keep_roles=[roles,roles[1:],roles[1:3]])
    common={k:sha for k in ACTOR_FIELDS}
    common["semantic_policy_sha256"]=semantic_policy_digest(policy)
    actor=actor_truth_digest(common)
    rgb=torch.ones(1,6,3,320,320)*.5
    cam=torch.zeros(1,6,16)
    conditioning=dict(schema="BUSTED.ReferenceSLRMConditioning.v1",profile=PROFILE,
        branch="FULL_BODY",source_binding_key="actor",
        conditioning_authority="GENERATED_SIX_VIEW_LEVEL0_NOT_SOURCE_TRUTH",
        generated_model_prediction_as_teacher=False,original_observed_view_count=1,
        semantic_level=0,camera16_independently_qualified=True,generating_checkpoint_sha256=sha,
        rgb_sha256=digest(rgb),camera16_sha256=digest(cam),
        source_asset_sha256=sha,canonical_state_sha256=sha,
        factory_actor_truth_sha256=actor,dataset_manifest_sha256=sha,
        reference_camera_policy_sha256=sha,image_preprocess_sha256=sha)
    level=0 if phase==1 else 2
    c2w=torch.eye(4)[None]
    c2w[0,2,3]=2
    k=torch.tensor([[[2.,0.,.5],[0.,2.,.5],[0.,0.,1.]]])
    tensors=dict(target_rgb=torch.ones(1,8,8,3)*.2,target_alpha=torch.ones(1,8,8,1),
                 target_semantic=torch.full((1,8,8),2,dtype=torch.long),
                 target_valid=torch.ones(1,8,8,dtype=torch.bool),
                 target_c2w=c2w,target_intrinsics=k)
    source=dict(common,schema=RENDER_SCHEMA,factory_render_contract_schema=SCHEMA,
        factory_actor_truth_sha256=actor,factory_semantic_policy=policy,
        factory_keep_roles=policy["keep_roles"][level],
        factory_role_presence={r:"PRESENT_IN_SOURCE" for r in roles},
        source_geometry_inventory_independently_reviewed=True,
        source_face_role_assignment_independently_reviewed=True,
        source_layer_selection_independently_audited=True,
        source_appearance_independently_reviewed=True,
        source_missing_geometry_synthesized_as_truth=False,
        generated_model_prediction_as_teacher=False,source_selected_faces_sha256=sha,
        admission_status=AUTHORITY,source_render_qualification_key="render",
        branch="FULL_BODY",training_phase=phase,semantic_level=level,render_size=8,
        source_3d_renders_independently_audited=True,
        reference_camera_convention="BLENDER_C2W_NORMALIZED_INTRINSICS",
        dataset_manifest_sha256=sha,split="TRAIN",conditioning_key="actor",
        reference_frame_sha256=sha,source_layer_render_recipe_sha256=sha)
    source.update({name+"_sha256":native_render_tensor_sha256_v1(value) for name,value in tensors.items()})
    b=NativeNeRFBatchV1(rgb,cam,"actor",sha,"render",level,**tensors)
    return b,{"actor":conditioning},{"render":source}


def make_model():
    rep=FixtureRepresentation(Encoder(),Transformer(),branch="FULL_BODY",
            ancestor_sha256="a"*64,trainability_policy=PAPER_STAGE1)
    return NativeNeRFModelV1(rep,ReferenceNeRFFieldV1())


def test_native_optimizer_resume_and_phase_handoff(tmp_path,monkeypatch):
    import models.rss_vnext.reference_slrm_nerf_trainer_v1 as module
    # Unit test fixture explicitly bypasses perceptual weight admission only.
    monkeypatch.setattr(module,"qualify_vgg_lpips_v1",lambda *args:None)
    def trainer(phase,prior=None):
        b,cond,src=batch_and_registries(phase)
        t=NativeNeRFTrainerV1(make_model(),
            SmallRasterFixtureConfig(phase,PHASE2_CONTINUE,ray_chunk=32),
            conditioning_registry=cond,source_registry=src,
            dataset_manifest_sha256="a"*64,lpips=FixturePerceptual(),
            lpips_identity_sha256="a"*64,previous_phase_checkpoint=prior)
        return t,b
    torch.manual_seed(14)
    t,b=trainer(1)
    frozen=t.model.field.net[0].weight.detach().clone()
    t.train_step(b)
    assert t.step==1
    torch.testing.assert_close(t.model.field.net[0].weight,frozen)
    checkpoint=tmp_path/"stage1.pt"
    t.save(checkpoint,sampler_cursor=9)
    restored,rb=trainer(1)
    assert restored.resume(checkpoint)==9
    a=t.train_step(b)
    c=restored.train_step(rb)
    assert a==pytest.approx(c,abs=1e-7)
    for n,p in t.params.items():
        torch.testing.assert_close(p,restored.params[n])
    s2,b2=trainer(2,checkpoint)
    assert s2.step==0
    assert s2.identity["stage1_checkpoint_sha256"]
    assert s2.train_step(b2)["total"]>0


def test_mask_weight_head_is_ten_and_source_receipt_rejects_drift():
    b,_,_=batch_and_registries(1)
    rgb=b.target_rgb.clone()
    alpha=torch.zeros_like(b.target_alpha)
    p=torch.full((*b.target_semantic.shape,4),.25)
    pred=dict(rgb=rgb,alpha=alpha,semantic=p)
    base=reference_nerf_losses_v1(pred,b,lpips=FixturePerceptual(),branch="FULL_BODY")
    head=reference_nerf_losses_v1(pred,b,lpips=FixturePerceptual(),branch="HEAD")
    torch.testing.assert_close(head["total"]-base["total"],torch.tensor(9.))
    from models.rss_vnext.reference_slrm_nerf_trainer_v1 import qualify_vgg_lpips_v1
    with pytest.raises(ValueError,match="REAL_VGG"):
        qualify_vgg_lpips_v1(FixturePerceptual(),"a"*64)
