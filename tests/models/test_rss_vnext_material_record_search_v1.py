import pytest
import torch
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
from models.rss_vnext.material_record_edit_v1 import MaterialEditPlanV1,prepare_material_edit_v1
from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditPolicyV1,MaterialEditOutcomeV1
from models.rss_vnext.material_record_search_v1 import (MaterialEditSearchBudgetV1,MaterialEditContinuationV1,
    search_existing_edits_v1,advance_material_edit_v1,bounded_edit_rollout_v1)


def fixture():
    torch.manual_seed(12)
    p=MaterialShapeProposalV1('a'*64,'b'*40,'c'*64,'d'*64,2,torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[-.5,0.,0.],[0.,-.5,0.]]),
        torch.tensor([[0,1,2],[0,3,4]]),torch.eye(4),torch.eye(4))
    h=torch.randn(5,8,requires_grad=True);m=torch.randn(1,4,8,requires_grad=True)
    policy=MaterialEditPolicyV1(8,2)
    def realize(plan,d,add):
        assert not add
        return prepare_material_edit_v1(p,h,plan,delta_a=d,record_capacity=4,max_vertices=12,max_faces=8)
    d=torch.zeros(5,3); plan=MaterialEditPlanV1()
    state=MaterialEditContinuationV1(plan,d,realize(plan,d,()))
    return policy,state,m,realize


def test_legal_search_and_cumulative_split_delete():
    policy,state,m,realize=fixture();b=MaterialEditSearchBudgetV1(2,0,2,100,2)
    choices=search_existing_edits_v1(policy,state,m,budget=b,max_vertices=12)
    assert {c.kind for c in choices}=={'SPLIT','DELETE','EDIT'}
    split=next(c for c in choices if c.kind=='SPLIT')
    child=advance_material_edit_v1(policy,state,split,m,max_delta=.1,realize=realize)
    assert len(child.surface.bank.xyz)==6
    after=search_existing_edits_v1(policy,child,m,budget=b,max_vertices=12)
    assert all(c.kind!='DELETE' for c in after) # would destroy split or original support
    edit=next(c for c in after if c.kind=='EDIT')
    end=advance_material_edit_v1(policy,child,edit,m,max_delta=.1,realize=realize)
    assert end.plan.splits==split.plan.splits and len(end.actions)==2
    assert torch.equal(end.surface.retained_faces,child.surface.retained_faces)


def test_bounded_tree_runs_mechanics_per_node_and_trains_policy():
    policy,state,m,realize=fixture();calls=[]
    def evaluate(s):
        calls.append(s.retained_faces.clone())
        return MaterialEditOutcomeV1({'q':(s.bank.xyz-.2).square().mean()+.1*len(s.retained_faces)})
    kw=dict(max_vertices=12,max_delta=.1,edit_penalty=.01,realize=realize,add_search=lambda _:(),evaluate=evaluate,cost_weights={'q':1.})
    result=bounded_edit_rollout_v1(policy,state,m,budget=MaterialEditSearchBudgetV1(1,0,2,30,2),**kw)
    assert result.evaluated_nodes==len(calls)>4 and len(result.selected.actions)<=2
    result.loss.backward()
    assert policy.score[-1].weight.grad.abs().sum()>0 and policy.delta[-1].weight.grad.abs().sum()>0
    assert torch.isfinite(m.grad).all()
    with pytest.raises(ValueError,match='NODE_BUDGET'):
        bounded_edit_rollout_v1(policy,state,m,budget=MaterialEditSearchBudgetV1(1,0,2,2,2),**kw)


def test_split_inherits_prior_edit_displacement():
    policy,state,m,realize=fixture();b=MaterialEditSearchBudgetV1(3,0,2,30,4)
    from dataclasses import replace
    d=state.delta.clone();d[0,2]=.1
    state=replace(state,delta=d,surface=realize(state.plan,d,()))
    split=next(c for c in search_existing_edits_v1(policy,state,m,budget=b,max_vertices=12) if c.kind=='SPLIT')
    child=advance_material_edit_v1(policy,state,split,m,max_delta=.1,realize=realize)
    torch.testing.assert_close(child.delta[-1],d[0]);torch.testing.assert_close(child.surface.bank.xyz[-1],state.surface.bank.xyz[0])


def test_add_candidate_rows_preserve_coverage_and_existing_faces():
    from models.rss_vnext.material_record_search_v1 import legal_add_face_rows_v1
    from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1
    from dataclasses import replace
    _,state,_,_=fixture();s=state.surface
    # Synthetic pointer emission fixture: duplicate old face, one legal
    # cross-old/new face and its reversed duplicate, one zero-area face.
    x=torch.cat((s.bank.xyz,s.bank.xyz.new_tensor([[0.,0.,.2],[.2,.1,.2]])))
    h=torch.cat((s.bank.features,torch.zeros(2,8)))
    bank=replace(s.bank,xyz=x,features=h)
    line=torch.cat((s.vertex_lineage,torch.tensor([[2,0,0],[2,0,1]])))
    a=replace(s,bank=bank,vertex_lineage=line)
    f=torch.tensor([[0,1,2],[0,5,6],[0,6,5],[1,1,5]])
    assert legal_add_face_rows_v1(a,f,max_faces=8)==(1,)
    assert legal_add_face_rows_v1(a,f[:1],max_faces=8)==()
    assert legal_add_face_rows_v1(a,f,max_faces=2)==()
