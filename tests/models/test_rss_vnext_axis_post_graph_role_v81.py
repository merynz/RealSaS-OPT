"""Actual graph/role head and optimizer witnesses, synthetic banks only."""
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from models.rss_vnext.experts.axis.native_post_graph_role_v81 import (
    native_post_graph_role_fit_v81,native_post_graph_role_proposals_v81,POLICY_V81,ROLE_HEAD,
)
from models.rss_vnext.experts.axis.native_readout_learning_v77 import (
    NativeAxisV77AdamW,HEADS,ETA,direct_damped_gradient_v77,
)
from models.rss_vnext.experts.axis.rig_program_model_v6 import (
    AXISRigProgramModelV6,AXISRigProgramConfigV6,
)
from models.rss_vnext.material_bind_relation_v1 import MaterialBindRelationHeadV1
from models.rss_vnext.native_material_training_v1 import NativeMaterialTrainerV1,NATIVE_STAGE


def test_positive_only_full_width_target_detaches_graph_and_unknown():
    torch.manual_seed(81)
    head=nn.Linear(5,9)
    h=torch.randn(4,5,requires_grad=True)
    roles=torch.tensor([1,-1,0,-1])
    loss,inputs=native_post_graph_role_fit_v81(head,h,roles,3)
    x,t=inputs
    assert not x.requires_grad and t.shape==(2,9)
    torch.testing.assert_close(t,4*torch.nn.functional.one_hot(torch.tensor([2,1]),9).float())
    loss.backward()
    assert h.grad is None and head.weight.grad is not None
    altered=h.detach().clone();altered[roles<0]+=100.
    other,other_inputs=native_post_graph_role_fit_v81(head,altered,roles,3)
    torch.testing.assert_close(loss,other)
    torch.testing.assert_close(other_inputs[0],x)
    assert native_post_graph_role_fit_v81(head,h,torch.full((4,),-1),3)==(None,None)
    with pytest.raises(ValueError,match="DUPLICATE_REVIEW"):
        native_post_graph_role_fit_v81(head,h,torch.tensor([1,-1,1,-1]),3)


def test_role_proposals_preserve_native_execution_addresses_and_ties():
    head=nn.Linear(2,5)
    with torch.no_grad():
        head.weight.zero_();head.bias.zero_()
    h=torch.randn(4,2)
    order=(3,1,2,0)
    result=native_post_graph_role_proposals_v81(head,h,order,3)
    assert bool(result["native_role_winner_mask"].all()) # no arbitrary winner
    assert not result["role_assignment_qualified"] and not result["semantic_absence_qualified"]
    with torch.no_grad():
        head.weight[1]=torch.tensor([1.,0.])
    h=torch.tensor([[1.,0.],[2.,0.],[3.,0.],[4.,0.]])
    result=native_post_graph_role_proposals_v81(head,h,order,3)
    assert result["native_role_winner_mask"][:,0].tolist()==[False,False,False,True]
    assert result["execution_role_winner_mask"][:,0].tolist()==[True,False,False,False]
    p=torch.tensor([1,3,0,2])
    permuted=native_post_graph_role_proposals_v81(head,h[p],tuple(p.argsort().tolist()),3)
    torch.testing.assert_close(permuted["execution_role_scores"],result["native_role_scores"])


def test_v81_actual_optimizer_role_update_and_no_review_skip():
    torch.manual_seed(82)
    model=nn.Module()
    axis=model.axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,
        heads=4,layers=1,max_sequence_length=64,max_pointer_entities=16,surface_bank_tokens=2,
        articulation_input_dim=16,material_joint_readout=True,native_local_trs_readout=True,
        factorized_native_graph=True))
    axis.eval();axis.requires_grad_(False)
    for head in (axis.native_local_trs_head,axis.native_origin_head,axis.pointer_b_head):
        head.requires_grad_(True)
    model.tessa=nn.Module();model.tessa.material_domain=nn.Module()
    d=model.tessa.material_domain
    d.record_bind_relation=MaterialBindRelationHeadV1(16)
    d.record_bind_relation.requires_grad_(False);d.record_bind_relation.joint.requires_grad_(True)
    d.other=nn.Linear(16,16)
    model.mira=nn.Module();model.mira.codec=nn.Module()
    for n in ("vertex_encode","joint_encode","latent_head"):
        setattr(model.mira.codec,n,nn.Linear(16,16))
    model.mira.native_dual_relation=nn.Module()
    for n in ("base","extension","dual"):
        setattr(model.mira.native_dual_relation,n,nn.Linear(16,16))
    bank=torch.randn(4,16)
    g=axis.factorized_native_graph(bank)
    before={k:v.detach().clone() for k,v in g.items()}
    roles=torch.tensor([0,-1,1,-1])
    heads=[model.get_submodule(n) for n in HEADS]
    designs=tuple((g["hidden"].detach() if i!=1 else g["hidden"].detach().mean(0,keepdim=True),
        torch.randn(4 if i!=1 else 1,h.out_features)) for i,h in enumerate(heads))
    def objective(**kw):
        graph=axis.factorized_native_graph(bank)
        role_loss,role_inputs=native_post_graph_role_fit_v81(axis.pointer_b_head,graph["hidden"],roles,3)
        m=d.other(bank)
        for owner in (model.mira.codec,model.mira.native_dual_relation):
            for child in owner.children():m=child(m)
        loss=sum(h(x).square().mean() for h,(x,_) in zip(heads,designs))+m.square().mean()
        if role_loss is not None:loss=loss+role_loss
        return dict(loss=loss,terms={"axis":loss},axis_readout_inputs_v77=designs,
                    axis_role_inputs_v81=role_inputs)
    for name in ("native_material_objective_v1","material_token_objective_v1","material_flow_objective_v1",
                 "material_observation_pose_objective_v1","material_edit_training_objective_v1"):
        setattr(model,name,objective)
    opt=NativeAxisV77AdamW(model,lr=1e-3,post_graph_role_v81=True)
    tr=NativeMaterialTrainerV1(model,opt,NATIVE_STAGE)
    role=axis.pointer_b_head
    h,t=objective()["axis_role_inputs_v81"]
    dw,db,_=direct_damped_gradient_v77(role,h,t)
    expected=(role.weight.detach()-ETA*dw,role.bias.detach()-ETA*db)
    r=tr.train_step()
    assert r["optimizer_step_receipt"]["post_graph_role_policy"]==POLICY_V81
    assert r["optimizer_step_receipt"]["axis_readout_update"][ROLE_HEAD]["feature_rows"]==2
    torch.testing.assert_close(role.weight,expected[0]);torch.testing.assert_close(role.bias,expected[1])
    assert role.weight not in opt.state and role.bias not in opt.state
    for k,v in axis.factorized_native_graph(bank).items():
        torch.testing.assert_close(v,before[k],rtol=0,atol=0)
    roles.fill_(-1)
    before_role=(role.weight.detach().clone(),role.bias.detach().clone(),role.weight._version)
    r2=tr.train_step()
    assert r2["optimizer_step_receipt"]["axis_readout_update"][ROLE_HEAD]["status"]=="SKIP_NO_REVIEWED_POSITIVE"
    torch.testing.assert_close(role.weight,before_role[0],rtol=0,atol=0)
    torch.testing.assert_close(role.bias,before_role[1],rtol=0,atol=0)
    assert role.weight._version==before_role[2] and role.weight.grad is None
