import pytest
import torch
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
from models.rss_vnext.material_record_edit_v1 import MaterialEditPlanV1,MaterialSplitV1,prepare_material_edit_v1
from models.rss_vnext.material_record_edit_policy_v1 import (MaterialEditChoiceV1,MaterialEditOutcomeV1,
    MaterialEditPolicyV1,counterfactual_expected_cost_v1)
from models.rss_vnext.material_record_pose_v1 import bind_to_canonical_v1


def test_exact_expected_cost_gradients():
    l=torch.tensor([-.3,.8,.4],dtype=torch.double,requires_grad=True)
    c=torch.tensor([2.,.2,1.],dtype=torch.double,requires_grad=True)
    p,loss,e=counterfactual_expected_cost_v1(l,c)
    gl,gc=torch.autograd.grad(loss,(l,c))
    torch.testing.assert_close(gl,p*(c-e));torch.testing.assert_close(gc,p)
    torch.testing.assert_close(loss,e)


def fixture():
    torch.manual_seed(11)
    p=MaterialShapeProposalV1('a'*64,'b'*40,'c'*64,'d'*64,2,torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[-.5,0.,0.],[0.,-.5,0.]]),
        torch.tensor([[0,1,2],[0,3,4]]),torch.eye(4),torch.eye(4))
    h=torch.randn(5,8,requires_grad=True);m=torch.randn(1,7,8,requires_grad=True)
    choices=(MaterialEditChoiceV1('KEEP'),MaterialEditChoiceV1('SPLIT',MaterialEditPlanV1(splits=(MaterialSplitV1(0,((1,0),)),))),
        MaterialEditChoiceV1('DELETE',MaterialEditPlanV1(delete_faces=(1,))),MaterialEditChoiceV1('EDIT',edit_vertices=(1,)))
    calls=[]
    def realize(c,d):
        return prepare_material_edit_v1(p,h,c.plan,delta_a=d,record_capacity=4,max_vertices=10,max_faces=10)
    def evaluate(s):
        calls.append(s.retained_faces.clone())
        # Diagnostic mechanical evaluator only: fresh indexed skin readout
        # and actual LBS for each surface, not AXIS/MIRA or source truth.
        x=s.bank.xyz; f=s.retained_faces
        degree=x.new_zeros(len(x)).index_add(0,f.flatten(),x.new_ones(f.numel()))
        w=torch.stack((degree.sigmoid(),1-degree.sigmoid()),1)
        mats=torch.eye(4,dtype=x.dtype).repeat(2,1,1);mats[1,0,3]=.4
        posed=bind_to_canonical_v1(x,w,mats)
        motion=(posed-x).square().mean()
        geometry=(x[1,0]-.3).square()
        return MaterialEditOutcomeV1(dict(motion=motion,geometry=geometry))
    return MaterialEditPolicyV1(8,2),dict(choices=choices,features=h,faces=p.faces,memory=m,realize=realize,max_choices=4,max_delta=.3),evaluate,calls


def test_actual_edit_alternatives_recomputed_and_continuous_gradients():
    net,kw,evaluate,calls=fixture()
    result=net.objective(**kw,evaluate=evaluate,cost_weights=dict(motion=1.,geometry=1.))
    assert len(calls)==4 and len(result.surfaces[1].bank.xyz)==6 and len(calls[2])==1
    assert calls[1][1,0]==5 and calls[0][1,0]==0
    assert result.costs[0]!=result.costs[1] and result.costs[0]!=result.costs[2]
    result.loss.backward()
    assert net.delta[-1].weight.grad.abs().sum()>0 and net.score[-1].weight.grad.abs().sum()>0
    assert kw['memory'].grad.abs().sum()>0
    assert torch.isfinite(kw['features'].grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_unknown_cost_or_missing_keep_is_hold():
    net,kw,evaluate,calls=fixture()
    with pytest.raises(ValueError,match='UNQUALIFIED_HOLD'):
        net.objective(**kw,evaluate=lambda s:MaterialEditOutcomeV1(dict(motion=None)),cost_weights=dict(motion=1.))
    with pytest.raises(ValueError,match='CHOICE_BUDGET'):
        net.alternatives(**{**kw,'choices':kw['choices'][1:]})
    with pytest.raises(ValueError,match='CHOICE_BUDGET'):
        net.alternatives(**{**kw,'max_choices':3})
