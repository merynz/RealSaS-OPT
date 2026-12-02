import pytest
import torch
from models.rss_vnext.reference_slrm_body_refinement_v1 import (
    GeneratedRefinementBankV1, refinement_loss_v1, ortho_clip_v1,
    project_visible_vertex_values_v1, qualify_refinement_bank_v1,
    SCHEMA, AUTHORITY,
)


def fixture():
    v=torch.tensor([[-.5,-.5,0.],[.5,-.5,0.],[0.,.5,0.]])
    f=torch.tensor([[0,1,2]])
    rgb=torch.zeros(6,16,16,3)
    rgb[...,0]=1.
    alpha=torch.ones(6,16,16,1)
    normal=torch.zeros_like(rgb);normal[...,2]=1.
    c2w=torch.eye(4).repeat(6,1,1);c2w[:,2,3]=2.
    bank=GeneratedRefinementBankV1(rgb,alpha,normal,torch.ones(6,16,16,dtype=torch.bool),c2w,torch.full((6,),2.))
    return v,f,bank.validate()


def test_body_refinement_authority_before_mechanics():
    _,_,bank=fixture()
    receipt=dict(schema=SCHEMA,authority=AUTHORITY,semantic_level=2,
        guidance_sha256=bank.digest(),input_mesh_sha256="a"*64,
        generated_model_prediction_as_teacher=False,camera_normal_alignment_qualified=True,
        generating_checkpoint_sha256="b"*64,conditioning_sha256="c"*64,camera_policy_sha256="d"*64)
    kw=dict(mesh_digest="a"*64,roles=("face","body"),topology_stage="PRE_RIG_PRE_SKIN_PRE_UV")
    assert len(qualify_refinement_bank_v1(bank,receipt,**kw))==64
    with pytest.raises(ValueError,match="AUTHORITY_OR_STAGE"):
        qualify_refinement_bank_v1(bank,receipt,**dict(kw,roles=("cloth",)))
    with pytest.raises(ValueError,match="AUTHORITY_OR_STAGE"):
        qualify_refinement_bank_v1(bank,receipt,**dict(kw,topology_stage="SKIN_BOUND"))
    with pytest.raises(ValueError,match="AUTHORITY_OR_STAGE"):
        qualify_refinement_bank_v1(bank,dict(receipt,generated_model_prediction_as_teacher=True),**kw)


def test_refinement_loss_mask_and_normal_gradients():
    n=torch.zeros(6,2,2,3,requires_grad=True)
    a=torch.zeros(6,2,2,1,requires_grad=True)
    tn=torch.ones_like(n)
    ta=torch.ones_like(a)
    valid=torch.zeros(6,2,2,dtype=torch.bool);valid[:,0,0]=True
    loss=refinement_loss_v1(n,a,tn,ta,valid)
    torch.testing.assert_close(loss,torch.tensor(10.5))
    loss.backward()
    assert a.grad.abs().sum()>0
    assert n.grad[:,0,0].abs().sum()>0 and not n.grad[:,1,1].any()


def test_visible_projection_and_unseen_fallback():
    v,f,bank=fixture()
    base=torch.full_like(v,.4)
    out,count=project_visible_vertex_values_v1(v,f,bank,bank.rgb,bank.normal_valid,base,
         weights=(2.,0.,0.,0.,0.,0.),cos_power=2,threshold=.2,below="smooth")
    assert (count>.2).all()
    torch.testing.assert_close(out,torch.tensor([1.,0.,0.]).expand_as(v))
    out,count=project_visible_vertex_values_v1(v,f.flip(-1),bank,bank.rgb,bank.normal_valid,base,
         weights=(2.,0.,0.,0.,0.,0.),cos_power=2,threshold=.2,below="smooth")
    assert not count.any()
    torch.testing.assert_close(out,base)
