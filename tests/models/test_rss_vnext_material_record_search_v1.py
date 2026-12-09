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


def test_teacher_free_selection_matches_training_argmax_path():
    from models.rss_vnext.material_record_search_v1 import select_bounded_edit_path_v1
    policy,state,m,realize=fixture();policy.eval()
    budget=MaterialEditSearchBudgetV1(1,0,2,30,2)
    common=dict(budget=budget,max_vertices=12,max_delta=.1,realize=realize,add_search=lambda _:())
    trained=bounded_edit_rollout_v1(policy,state,m,edit_penalty=.01,
        evaluate=lambda s:MaterialEditOutcomeV1({"q":s.bank.xyz.square().mean()}),
        cost_weights={"q":1.},**common)
    predicted=select_bounded_edit_path_v1(policy,state,m,**common)
    assert predicted.selected.actions==trained.selected.actions
    torch.testing.assert_close(predicted.selected.surface.bank.xyz,trained.selected.surface.bank.xyz)
    assert torch.equal(predicted.selected.surface.retained_faces,trained.selected.surface.retained_faces)
    assert predicted.realized_nodes<=trained.evaluated_nodes
    assert not predicted.selected.surface.bank.xyz.requires_grad or not predicted.selected.actions
    for step in predicted.trace:
        assert step["selected_index"]==max(range(len(step["logits"])),key=step["logits"].__getitem__)
    with pytest.raises(ValueError,match="NODE_BUDGET"):
        select_bounded_edit_path_v1(policy,state,m,**{**common,
            "budget":MaterialEditSearchBudgetV1(1,0,2,1,2)})


def test_teacher_free_selection_does_not_force_keep_on_realization_failure():
    from models.rss_vnext.material_record_search_v1 import select_bounded_edit_path_v1
    policy,state,m,realize=fixture();policy.eval()
    def rejected(*args):
        raise ValueError("TEST_REALIZATION_HOLD")
    with pytest.raises(ValueError,match="TEST_REALIZATION_HOLD"):
        select_bounded_edit_path_v1(policy,state,m,
            budget=MaterialEditSearchBudgetV1(1,0,1,10,2),max_vertices=12,max_delta=.1,
            realize=rejected,add_search=lambda _:())


def test_v8_group_search_preserves_coincident_record_identity_and_budget():
    from models.rss_vnext.material_record_search_v1 import ranked_add_record_groups_v8
    cells=torch.tensor([[0,0,0],[0,0,0],[1,0,0],[100,0,0]])
    counts=torch.tensor([1,1,1,2])
    groups=ranked_add_record_groups_v8(cells,counts,(1,3,0,2),
        available_vertices=3,max_groups=4,max_group_records=4)
    assert groups==((1,),(0,1),(0,1,2),(3,))
    assert all(sum(int(counts[i]) for i in group)<=3 for group in groups)
    assert ranked_add_record_groups_v8(cells,counts,(1,3),available_vertices=3,
        max_groups=2,max_group_records=1)==((1,),(3,))
    with pytest.raises(ValueError,match="ADD_GROUP_DOMAIN"):
        ranked_add_record_groups_v8(cells,counts,(1,1),available_vertices=3,max_groups=3,max_group_records=3)
    with pytest.raises(ValueError,match="SEARCH_BUDGET"):
        MaterialEditSearchBudgetV1(1,3,1,16,4,max_add_group_records=0).validate()


def test_joint_record_opening_can_complete_surface_when_singletons_cannot():
    from dataclasses import replace
    from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditChoiceV1
    from models.rss_vnext.material_record_search_v1 import ranked_add_record_groups_v8,legal_add_face_rows_v1
    # A separate triangle consists of three single-slot decoded records.
    # No single record can cover it. Use synthetic pointer candidate tables
    # (not learned emissions); execute the actual mixed-bank opener.
    policy,state,m,_=fixture()
    p=MaterialShapeProposalV1('a'*64,'b'*40,'c'*64,'d'*64,2,torch.tensor([[0,0,0]]),torch.zeros(1,32),
        state.surface.bank.xyz.detach(),state.surface.retained_faces,torch.eye(4),torch.eye(4))
    h=state.surface.bank.features
    x=torch.tensor([[[.1,.1,.5]],[[.4,.1,.5]],[[.1,.4,.5]]])
    opened=OpenMaterialRecordsV1(torch.zeros(3,1),x,torch.randn(3,1,8),torch.randn(3,8))
    def preview(group):
        return prepare_material_edit_v1(p,h,MaterialEditPlanV1(add_records=group),
            opened=opened,predicted_a_xyz=x[:,0],record_capacity=1,max_vertices=8,max_faces=8)
    cells=torch.tensor([[0,0,0],[0,0,0],[1,0,0]])
    groups=ranked_add_record_groups_v8(cells,torch.ones(3,dtype=torch.long),(0,1,2),
        available_vertices=3,max_groups=3,max_group_records=3)
    assert groups==((0,),(0,1),(0,1,2))
    for group in groups[:-1]:
        s=preview(group)
        assert legal_add_face_rows_v1(s,torch.empty(0,3,dtype=torch.long),max_faces=8)==()
    s=preview(groups[-1])
    assert torch.equal(s.vertex_lineage[-3:],torch.tensor([[2,0,0],[2,1,0],[2,2,0]]))
    assert torch.equal(s.retained_faces,state.surface.retained_faces)
    assert legal_add_face_rows_v1(s,torch.tensor([[5,6,7]]),max_faces=8)==(0,)
    c=MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=groups[-1]),(0,))
    c.validate(len(state.surface.bank.xyz))


def test_v8_add_subset_removes_conflict_without_losing_new_addresses():
    from dataclasses import replace
    from models.rss_vnext.material_record_search_v1 import legal_add_face_rows_v1
    from models.rss_vnext.material_corner_fans_v1 import measure_material_static_carrier_v1
    _,state,_,_=fixture();s=state.surface
    # Existing face 0->1, new face must use 1->0. The first emitted
    # orientation is invalid; the second covers the same new address.
    x=torch.cat((s.bank.xyz,torch.tensor([[.2,.1,.3]])))
    bank=replace(s.bank,xyz=x,features=torch.cat((s.bank.features,torch.zeros(1,8))))
    surface=replace(s,bank=bank,coordinate_space="ANATOMICAL_REFERENCE_V1",
        vertex_lineage=torch.cat((s.vertex_lineage,torch.tensor([[2,0,0]]))))
    candidates=torch.tensor([[0,1,5],[1,0,5]])
    rows=legal_add_face_rows_v1(surface,candidates,max_faces=8,max_subset_trials=16)
    assert rows==(1,)
    combined=torch.cat((surface.retained_faces,candidates[list(rows)]))
    assert measure_material_static_carrier_v1(combined,len(x))["static_topology_eligible"]
    assert legal_add_face_rows_v1(surface,candidates,max_faces=8,max_subset_trials=1)==()
    assert legal_add_face_rows_v1(surface,candidates[:1],max_faces=8,max_subset_trials=16)==()


def test_v8_post_add_edit_has_own_delta_and_preserves_lineage():
    from dataclasses import replace
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditChoiceV1
    policy,state,m,_=fixture()
    s=state.surface
    bank=replace(s.bank,xyz=torch.cat((s.bank.xyz,torch.tensor([[.1,.1,.5]]))),
        features=torch.cat((s.bank.features,torch.ones(1,8))),
        record_features=torch.cat((s.bank.record_features,torch.ones(1,8))),offsets=torch.tensor([0,4,5,6]))
    s=replace(s,bank=bank,coordinate_space="ANATOMICAL_REFERENCE_V1",
        retained_faces=torch.cat((s.retained_faces,torch.tensor([[1,0,5]]))),
        vertex_lineage=torch.cat((s.vertex_lineage,torch.tensor([[2,0,0]]))),
        face_lineage=torch.cat((s.face_lineage,torch.tensor([[1,0]]))),
        original_corner_ids=torch.cat((s.original_corner_ids,torch.full((1,3),-1))))
    plan=MaterialEditPlanV1(add_records=(0,))
    add=MaterialEditChoiceV1("ADD",plan,(0,))
    state=MaterialEditContinuationV1(plan,state.delta,s,(add,))
    choices=search_existing_edits_v1(policy,state,m,budget=MaterialEditSearchBudgetV1(1,2,3,16,4),max_vertices=12)
    assert len(choices)==1 and choices[0].edit_vertices==(5,)
    with torch.no_grad():policy.delta[-1].bias.fill_(.2)
    def no_reemit(*args):raise AssertionError("pointer must not be re-emitted")
    end=advance_material_edit_v1(policy,state,choices[0],m,max_delta=.1,realize=no_reemit)
    assert torch.equal(end.delta,state.delta)
    torch.testing.assert_close(end.surface.bank.xyz,s.bank.xyz+end.post_add_delta)
    assert end.post_add_delta[5].abs().sum()>0 and not bool(end.post_add_delta[:5].any())
    for name in ("vertex_lineage","face_lineage","original_corner_ids","retained_faces"):
        assert torch.equal(getattr(end.surface,name),getattr(s,name))
    end.surface.bank.xyz.square().mean().backward()
    assert policy.delta[-1].bias.grad.abs().sum()>0


def test_v8_real_rollout_trains_action_context_and_region_distribution():
    from models.rss_vnext.material_record_search_v1 import score_edit_addresses_v1
    _,state,m,realize=fixture()
    policy=MaterialEditPolicyV1(8,2,context_layers=2)
    h=state.surface.bank.features
    # Equal means, unequal material distribution; permutation invariant.
    a=torch.stack((torch.ones(8),-torch.ones(8)))
    b=torch.zeros_like(a)
    assert torch.equal(a.mean(0),b.mean(0))
    torch.testing.assert_close(policy.summarize_region(a),policy.summarize_region(a.flip(0)))
    assert not torch.allclose(policy.summarize_region(a),policy.summarize_region(b))
    result=bounded_edit_rollout_v1(policy,state,m,budget=MaterialEditSearchBudgetV1(2,0,1,20,2),
        max_vertices=12,max_delta=.1,edit_penalty=.01,realize=realize,add_search=lambda _:(),
        evaluate=lambda s:MaterialEditOutcomeV1({"q":(s.bank.xyz-.2).square().mean()+.1*len(s.retained_faces)}),
        cost_weights={"q":1.})
    result.loss.backward()
    for block in policy.action_context:
        params=list(block.parameters())
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in params)
        assert any(bool((p.grad!=0).any()) for p in params)
    assert policy.region_shape.weight.grad is not None and bool((policy.region_shape.weight.grad!=0).any())
    assert torch.isfinite(policy.region_shape.weight.grad).all()
    # Chunked search uses the same action-context path.
    policy.eval()
    with torch.no_grad():
        stats=h.new_zeros(len(h),3);gh=policy.summarize_region(h)
        whole=score_edit_addresses_v1(policy,"EDIT",h,gh,m,stats)
        chunks=torch.cat([score_edit_addresses_v1(policy,"EDIT",x,gh,m,y) for x,y in zip(h.split(2),stats.split(2))])
        torch.testing.assert_close(whole,chunks,atol=1e-6,rtol=1e-5)
