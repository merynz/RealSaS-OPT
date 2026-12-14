"""The existing causal AXIS owner -> affine bind -> indexed skin replay."""
import pytest
import torch
from types import SimpleNamespace
from models.axis.rig_program_model_v6 import (
    AXISRigProgramConfigV6, AXISRigProgramModelV6, AXISSequenceV6,
    RigProgramEventV6 as E, RigTokenKindV6 as K,
)
from models.rss_vnext.material_bind_relation_v1 import MaterialBindRelationHeadV1
from models.rss_vnext.material_record_pose_v1 import native_reference_trs_terms_v1


def test_native_reference_trs_axis_bind_skin_gradient():
    torch.manual_seed(19)
    cfg=AXISRigProgramConfigV6(scene_dim=8,hidden_dim=8,layers=1,heads=2,
        surface_bank_tokens=1,articulation_input_dim=8,material_joint_readout=True,
        native_local_trs_readout=True,max_pointer_entities=8,max_sequence_length=16,
        allow_deform_forest=True)
    assert AXISRigProgramConfigV6.from_dict(cfg.to_dict())==cfg
    axis=AXISRigProgramModelV6(cfg)
    # Real causal joint readout: prefix feature at position preceding JOINT.
    seq=AXISSequenceV6.from_events([E(K.BOS),E(K.JOINT,pointer_a=-1),
        E(K.JOINT,pointer_a=0),E(K.EOS)],device=torch.device("cpu"))
    mem=torch.randn(1,3,8,requires_grad=True)
    control=axis(mem,seq,material_joint_order=(0,1))
    p=axis.read_native_reference_sequence_v1(seq,control,(-1,0))
    assert p["translation"].shape==(2,3)
    assert p["logscale"].shape==(2,3)
    with pytest.raises(ValueError,match="ADDRESS"):
        axis.read_native_reference_sequence_v1(seq,control,(-1,-1))
    x=torch.tensor([[0.,0.,0.],[.3,.1,.2],[.8,-.1,.3]],requires_grad=True)
    j=torch.tensor([[.1,.1,0.],[.6,0.,.1]],requires_grad=True)
    out=SimpleNamespace(xyz=x[None],surface_h=torch.randn(1,3,8,requires_grad=True),
        articulation_h=torch.randn(1,2,8,requires_grad=True))
    bind_head=MaterialBindRelationHeadV1(8)
    bind=bind_head.decode_native(out,j)
    logits=torch.tensor([[2.,-1.],[.1,.3],[-1.,2.]],requires_grad=True)
    skin=logits.softmax(-1)
    # Deliberately distinct source pose. No target is used by the decode.
    target=dict(translation=torch.tensor([[.1,.2,.1],[.5,.1,.2]],requires_grad=True),
        rotation6d=torch.tensor([[1.,0.,0.,0.,1.,0.],[.8,.6,0.,-.6,.8,0.]],requires_grad=True),
        logscale=torch.tensor([[.15,-.05,.1],[.2,.1,-.15]],requires_grad=True),
        output_origin_offset=torch.tensor([.1,.2,-.1],requires_grad=True),
        reference_xyz=(x.detach()+.2).requires_grad_())
    a=native_reference_trs_terms_v1(bind,p,parents=(-1,0),skin=skin,
        reference_xyz=x,reference_joints=j,target=target,area=torch.ones(3))
    # Alter only independent labels; replay must be exactly identical.
    b=native_reference_trs_terms_v1(bind,p,parents=(-1,0),skin=skin,
        reference_xyz=x,reference_joints=j,target={**target,"reference_xyz":target["reference_xyz"]+1.},
        area=torch.ones(3))
    assert torch.equal(a["xyz"],b["xyz"])
    assert torch.equal(a["matrices"],b["matrices"])
    assert not torch.equal(a["terms"]["reference_source_replay"],b["terms"]["reference_source_replay"])
    sum(a["terms"].values()).backward()
    for g in (axis.native_local_trs_head.weight.grad,axis.native_origin_head.weight.grad,
            axis.kind_embedding.weight.grad,mem.grad,bind_head.joint.weight.grad,
            bind_head.surface.weight.grad,logits.grad,j.grad,x.grad):
        assert g is not None and bool(torch.isfinite(g).all()) and bool(g.abs().sum()>0)
    assert bool((axis.native_local_trs_head.weight.grad.abs().sum(-1)>0).all())
    assert all(v.grad is None for v in target.values())


def test_disabled_native_reference_readout_is_explicit():
    cfg=AXISRigProgramConfigV6(scene_dim=8,hidden_dim=8,layers=1,heads=2)
    axis=AXISRigProgramModelV6(cfg)
    assert axis.native_local_trs_head is None
    assert "native_local_trs_readout" not in cfg.to_dict()
    with pytest.raises(ValueError,match="TRS_DOMAIN"):
        axis.read_native_reference_trs_v1(torch.zeros(1,8),(-1,))
