import pytest
import torch
from torch import nn

from models.rss_vnext.reference_slrm_representation_v1 import (
    NativeSLRMRepresentationV1, PAPER_STAGE1, RELEASED_GRAPH,
    qualify_reference_inputs, restore_ancestor_representation,
    prepare_reference_head_rgb_v1, qualify_reference_slrm_conditioning_v1,
    PROFILE,
)
from models.rss_vnext.realsas_stageab_source_court_v2 import source_tensor_bytes_sha256_v2


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(1))
    def forward(self,rgb,cameras):
        return (rgb.mean((2,3,4))+cameras.mean(-1)).reshape(-1,1,1).expand(-1,401,768)


class TinyTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(1))
        self.pos_embed=nn.Parameter(torch.zeros(1))
        self.q_lora_A=nn.Parameter(torch.ones(1))
        self.q_lora_B=nn.Parameter(torch.zeros(1))
    def forward(self,tokens):
        value=tokens.mean((1,2))+self.q_lora_A*self.q_lora_B
        return value.reshape(-1,1,1,1,1).expand(-1,3,80,64,64)


def build(branch="FULL_BODY", policy=PAPER_STAGE1):
    return NativeSLRMRepresentationV1(TinyEncoder(),TinyTransformer(),
              branch=branch,ancestor_sha256="a"*64,trainability_policy=policy)


def test_strict_ancestor_rejects_missing_keys_and_nonzero_new_lora():
    m=build()
    ckpt={"state_dict":{"lrm_generator."+k:torch.full_like(v,2)
                        for k,v in m.state_dict().items() if "_lora_" not in k}}
    inherited,new=restore_ancestor_representation(m,ckpt)
    assert len(inherited)==3 and len(new)==2
    assert m.encoder.weight.item()==2
    assert m.transformer.q_lora_B.item()==0
    with pytest.raises(ValueError,match="KEY_DRIFT"):
        restore_ancestor_representation(m,{"state_dict":{}})
    m.transformer.q_lora_B.data.fill_(1)
    with pytest.raises(ValueError,match="NONZERO_NEW"):
        restore_ancestor_representation(m,ckpt)


def test_reference_representation_shape_and_distinct_branch_gradients():
    m=build()
    h=build("HEAD")
    rgb=torch.ones(1,6,3,320,320)*.5
    cam=torch.zeros(1,6,16)
    out=m(rgb,cam)
    assert out.shape==(1,3,80,64,64)
    out.mean().backward()
    assert m.transformer.q_lora_B.grad.item()>0
    assert h.transformer.q_lora_B.grad is None
    assert not m.encoder.weight.requires_grad
    assert not m.transformer.pos_embed.requires_grad
    assert build(policy=RELEASED_GRAPH).transformer.pos_embed.requires_grad
    with pytest.raises(ValueError,match="CAMERA16"):
        m(rgb,cam[:,:,:13])
    with pytest.raises(ValueError,match="SIX_RGB"):
        m(rgb[:,:,:,:319],cam)


def test_head_crop_preserves_view_identity():
    image=torch.zeros(1,6,3,32,48)
    for v in range(6):
        image[0,v,:,8:24,12:36]=(v+1)/6
    boxes=torch.tensor([12,8,36,24]).repeat(1,6,1)
    crop=prepare_reference_head_rgb_v1(image,boxes)
    assert crop.shape==(1,6,3,320,320)
    torch.testing.assert_close(crop[0,:,0,160,160],torch.arange(1,7)/6)
    boxes[0,0,2]=49
    with pytest.raises(ValueError,match="BOUNDS"):
        prepare_reference_head_rgb_v1(image,boxes)


def test_conditioning_is_not_source_truth():
    rgb=torch.zeros(1,6,3,320,320)
    cam=torch.zeros(1,6,16)
    sha="a"*64
    row=dict(schema="BUSTED.ReferenceSLRMConditioning.v1",profile=PROFILE,
        branch="FULL_BODY",source_binding_key="actor",
        conditioning_authority="GENERATED_SIX_VIEW_LEVEL0_NOT_SOURCE_TRUTH",
        generated_model_prediction_as_teacher=False,
        original_observed_view_count=1,semantic_level=0,
        camera16_independently_qualified=True,
        generating_checkpoint_sha256=sha,rgb_sha256=source_tensor_bytes_sha256_v2(rgb),
        camera16_sha256=source_tensor_bytes_sha256_v2(cam))
    row.update({k:sha for k in ("source_asset_sha256","canonical_state_sha256",
               "factory_actor_truth_sha256","dataset_manifest_sha256",
               "reference_camera_policy_sha256","image_preprocess_sha256")})
    kw=dict(rgb=rgb,cameras=cam,branch="FULL_BODY",key="actor",registry={"actor":row},
            generating_checkpoint_sha256=sha)
    assert len(qualify_reference_slrm_conditioning_v1(**kw))==64
    row["generated_model_prediction_as_teacher"]=True
    with pytest.raises(ValueError,match="RECEIPT_DRIFT"):
        qualify_reference_slrm_conditioning_v1(**kw)
