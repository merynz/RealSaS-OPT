"""CPU regression: V77 actual gradient and opt-in trainer dispatch."""
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from models.rss_vnext.experts.axis.native_readout_learning_v77 import (
    NativeAxisV77AdamW, direct_damped_gradient_v77, native_readout_inputs_v77,
    HEADS, ETA,
)
from models.rss_vnext.material_bind_relation_v1 import MaterialBindRelationHeadV1
from models.rss_vnext.native_material_training_v1 import NativeMaterialTrainerV1,NATIVE_STAGE


def test_v77_augmented_gram_direction_and_residual():
    torch.manual_seed(77)
    m=nn.Linear(8,3)
    x=torch.randn(4,8);x[:,1:]*=.1
    t=torch.randn(4,3)
    a=torch.cat((x.double(),torch.ones(4,1,dtype=torch.float64)),1)
    residual=m(x)-t
    damp=1e-6*torch.linalg.svdvals(a)[0].square()
    expected=a.T@torch.linalg.solve(a@a.T+damp*torch.eye(4,dtype=torch.float64),residual.detach().double())
    w,b,_=direct_damped_gradient_v77(m,x,t)
    torch.testing.assert_close(torch.cat((w.T,b[None]),0).double(),expected,atol=2e-4,rtol=2e-4)
    old=residual.detach().norm()
    with torch.no_grad():
        m.weight.add_(w,alpha=-ETA);m.bias.add_(b,alpha=-ETA)
    assert (m(x)-t).norm()<old


def test_v77_actual_trainer_disjoint_updates_and_fresh_features():
    from models.rss_vnext.experts.axis.rig_program_model_v6 import AXISRigProgramModelV6,AXISRigProgramConfigV6
    # Actual AXIS TRS/origin and actual bind heads; other owners synthetic.
    torch.manual_seed(78)
    model=nn.Module()
    model.axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,
        heads=4,layers=1,max_sequence_length=64,max_pointer_entities=16,
        surface_bank_tokens=2,articulation_input_dim=16,material_joint_readout=True,
        native_local_trs_readout=True))
    model.axis.requires_grad_(False)
    for m in (model.axis.native_local_trs_head,model.axis.native_origin_head):
        m.requires_grad_(True)
    model.tessa=nn.Module();model.tessa.material_domain=nn.Module()
    d=model.tessa.material_domain
    d.record_bind_relation=MaterialBindRelationHeadV1(16)
    d.record_bind_relation.requires_grad_(False)
    d.record_bind_relation.joint.requires_grad_(True)
    d.upstream=nn.Linear(4,16)
    model.mira=nn.Module()
    model.mira.codec=nn.Module()
    for n in ("vertex_encode","joint_encode","latent_head"):
        setattr(model.mira.codec,n,nn.Linear(16,16))
    model.mira.native_dual_relation=nn.Module()
    for n in ("base","extension","dual"):
        setattr(model.mira.native_dual_relation,n,nn.Linear(16,16))
    x=torch.randn(3,4);p=torch.randn(3,3)
    pose_target=dict(translation=torch.randn(3,3),rotation6d=torch.randn(3,6),
        logscale=torch.randn(3,3),output_origin_offset=torch.randn(3))
    bind_target=torch.randn(3,15)
    def objective(**kw):
        h=d.upstream(x)
        pose=model.axis.read_native_reference_trs_v1(h,(-1,0,0))
        out=SimpleNamespace(xyz=p[None],surface_h=h[None],articulation_h=h[None])
        b=d.record_bind_relation.decode_native(out,p)
        m=h
        for owner in (model.mira.codec,model.mira.native_dual_relation):
            for child in owner.children():m=child(m)
        loss=sum(v.square().mean() for v in pose.values())+b.parameters.square().mean()+m.square().mean()
        return dict(loss=loss,terms={"axis":loss},axis_readout_inputs_v77=
            native_readout_inputs_v77(model,h,h,p,pose_target,bind_target))
    for n in ("native_material_objective_v1","material_token_objective_v1","material_flow_objective_v1",
              "material_observation_pose_objective_v1","material_edit_training_objective_v1"):
        setattr(model,n,objective)
    opt=NativeAxisV77AdamW(model,lr=1e-3)
    tr=NativeMaterialTrainerV1(model,opt,NATIVE_STAGE)
    inputs=objective()["axis_readout_inputs_v77"]
    heads=[model.get_submodule(n) for n in HEADS]
    expected=[]
    for head,(h,t) in zip(heads,inputs):
        dw,db,_=direct_damped_gradient_v77(head,h,t)
        expected.extend((head.weight.detach()-ETA*dw,head.bias.detach()-ETA*db))
    ordinary_before=d.upstream.weight.detach().clone()
    r=tr.train_step(max_grad_norm=1.)
    assert r["optimizer_step_receipt"]["clip_scope"]=="ADAMW_ONLY"
    assert not torch.equal(ordinary_before,d.upstream.weight)
    for param,want in zip(opt.param_groups[1]["params"],expected):
        torch.testing.assert_close(param,want)
        assert param not in opt.state
    assert d.upstream.weight in opt.state
    with pytest.raises(ValueError,match="FRESH_DIRECT_GRADIENT"):
        opt.step()
    r2=tr.train_step()
    assert r2["optimizer_step_receipt"]["global_step"]==2
    assert not torch.equal(inputs[0][0],r2["axis_readout_inputs_v77"][0][0])
    with pytest.raises(ValueError,match="RAGGED_CONDITIONING_PENDING"):
        tr.train_ragged_step([],actor_count=2)
