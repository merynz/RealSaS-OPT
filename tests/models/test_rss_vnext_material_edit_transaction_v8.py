import pytest
import torch
from models.rss_vnext.material_record_edit_v1 import MaterialEditPlanV1,MaterialSplitV1,prepare_material_edit_v1
from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditChoiceV1
from models.rss_vnext.material_record_codec_v1 import OpenMaterialRecordsV1,MaterialOrientedPointerV1
from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
from models.rss_vnext.material_observation_anatomical_frame_v1 import ObservationAnatomicalFrameV1
from models.rss_vnext.material_edit_transaction_v8 import MaterialEditTransactionStateV8,face_addresses_v8,apply_live_edit_v8


def fixture():
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]),torch.tensor([[0,1,2]]),torch.eye(4),torch.eye(4))
    h=torch.randn(3,8,requires_grad=True)
    s=prepare_material_edit_v1(p,h,MaterialEditPlanV1(),record_capacity=4,max_vertices=20,max_faces=20,
        observation_frame=ObservationAnatomicalFrameV1(torch.zeros(3),torch.tensor(0.)))
    xyz=torch.tensor([[[.2,.1,.3]],[[.4,.1,.3]],[[.1,.4,.3]]])
    opened=OpenMaterialRecordsV1(torch.zeros(3,1),xyz,torch.randn(3,1,8),torch.randn(3,8))
    return MaterialEditTransactionStateV8(s),opened,MaterialOrientedPointerV1(8).eval()


def test_live_add_split_edit_delete_add_stable_addresses(monkeypatch):
    state,opened,pointer=fixture()
    # Synthetic emissions on actual mixed banks. First ADD creates two
    # opposite-edge faces; after SPLIT and DELETE the second ADD is independent.
    def emit(self,bank,**kwargs):
        if len(bank.xyz)==4:return torch.tensor([[1,0,3],[0,2,3]])
        if len(bank.xyz)==7:return torch.tensor([[4,5,6]])
        raise AssertionError(len(bank.xyz))
    monkeypatch.setattr(MaterialOrientedPointerV1,"emit",emit)
    kw=dict(max_vertices=20,max_faces=20,max_delta=.1,max_candidate_faces=20,max_steps_per_owner=4)
    def add(s,ids,faces):
        return apply_live_edit_v8(s,MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=ids),faces),
            opened=opened,pointer=pointer,**kw)
    a=add(state,(0,),(0,1))
    assert face_addresses_v8(a.surface).tolist()==[0,-1,-2]
    split=MaterialEditChoiceV1("SPLIT",MaterialEditPlanV1(splits=(MaterialSplitV1(3,((-1,2),)),)))
    b=apply_live_edit_v8(a,split,**kw)
    assert b.surface.vertex_lineage[-1].tolist()==[1,3,-1]
    delta=torch.tensor([[0.,0.,.04]],requires_grad=True)
    c=apply_live_edit_v8(b,MaterialEditChoiceV1("EDIT",edit_vertices=(4,)),displacement=delta,**kw)
    assert torch.equal(face_addresses_v8(c.surface),face_addresses_v8(b.surface))
    c.surface.bank.xyz.square().sum().backward();assert delta.grad.abs().sum()>0
    # Delete requires every existing supported address to remain supported.
    with pytest.raises(ValueError,match="DELETE_ORPHAN"):
        apply_live_edit_v8(c,MaterialEditChoiceV1("DELETE",MaterialEditPlanV1(delete_faces=(-1,))),**kw)
    # Restore extra support via a face-only ADD before deleting one face.
    # Choose a valid alternate face with an opposite edge to original.
    def emit_more(self,bank,**kwargs):
        if len(bank.xyz)==5:return torch.tensor([[2,1,4]])
        if len(bank.xyz)==7:return torch.tensor([[4,5,6]])
        raise AssertionError(len(bank.xyz))
    monkeypatch.setattr(MaterialOrientedPointerV1,"emit",emit_more)
    monkeypatch.setattr(MaterialOrientedPointerV1,"emit",emit_more)
    d=apply_live_edit_v8(c,MaterialEditChoiceV1("ADD",add_faces=(0,)),pointer=pointer,**kw)
    e=apply_live_edit_v8(d,MaterialEditChoiceV1("DELETE",MaterialEditPlanV1(delete_faces=(-1,))),**kw)
    assert face_addresses_v8(e.surface).tolist()==[0,-2,-3]
    g=add(e,(1,2),(0,))
    assert face_addresses_v8(g.surface).tolist()==[0,-2,-3,-4]
    assert g.next_face_id==4
    assert g.surface.vertex_lineage[-2:].tolist()==[[2,1,0],[2,2,0]]
    with pytest.raises(ValueError,match="ADD_REOPEN"):add(g,(0,),(0,))
    with pytest.raises(ValueError,match="FACE_ADDRESS"):
        apply_live_edit_v8(g,MaterialEditChoiceV1("DELETE",MaterialEditPlanV1(delete_faces=(-1,))),**kw)


def test_v8_rollout_and_inference_continue_after_add(monkeypatch):
    from dataclasses import replace
    from models.rss_vnext.material_record_search_v1 import (
        MaterialEditContinuationV1,MaterialEditSearchBudgetV1,advance_material_edit_v1,
        bounded_edit_rollout_v1,select_bounded_edit_path_v1,search_existing_edits_v1)
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditPolicyV1,MaterialEditOutcomeV1
    state,opened,pointer=fixture()
    def emit(self,bank,**kwargs):
        assert len(bank.xyz)==4
        return torch.tensor([[1,0,3],[0,2,3]])
    monkeypatch.setattr(MaterialOrientedPointerV1,"emit",emit)
    policy=MaterialEditPolicyV1(8,2).eval()
    # Deterministic scores: ADD first, EDIT next. The search still generates
    # all legal alternatives and the same rollout/inference code executes them.
    import models.rss_vnext.material_record_search_v1 as search
    def score(policy,kind,h,global_h,memory,stats):
        return h.new_full((len(h),),{"KEEP":-2.,"ADD":3.,"EDIT":2.,"SPLIT":1.,"DELETE":0.}[kind])
    monkeypatch.setattr(search,"score_edit_addresses_v1",score)
    root=MaterialEditContinuationV1(MaterialEditPlanV1(),torch.zeros(3,3),state.surface,transaction=state)
    memory=torch.randn(1,4,8)
    add=MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=(0,)),(0,1))
    def live_apply(state,choice,packed):
        return apply_live_edit_v8(state,choice,max_vertices=20,max_faces=20,max_delta=.1,
            displacement=packed,opened=opened if choice.kind=="ADD" else None,
            pointer=pointer if choice.kind=="ADD" else None,max_candidate_faces=20,max_steps_per_owner=4)
    def no_legacy(*args):raise AssertionError("legacy executor used")
    def add_search(s):return () if s.actions else (add,)
    common=dict(budget=MaterialEditSearchBudgetV1(1,1,2,30,4),max_vertices=20,max_delta=.1,
        realize=no_legacy,add_search=add_search,live_apply=live_apply)
    infer=select_bounded_edit_path_v1(policy,root,memory,**common)
    train=bounded_edit_rollout_v1(policy,root,memory,evaluate=lambda s:MaterialEditOutcomeV1(
        {"q":s.bank.xyz.square().mean()}),cost_weights={"q":1.},edit_penalty=.01,**common)
    assert [a.kind for a in infer.selected.actions]==["ADD","EDIT"]
    assert infer.selected.actions==train.selected.actions
    assert infer.selected.actions[-1].edit_vertices==(3,)
    assert infer.selected.packed_transaction_delta().shape==(1,3)
    torch.testing.assert_close(infer.selected.surface.bank.xyz,train.selected.surface.bank.xyz)
    assert torch.equal(infer.selected.surface.face_lineage,train.selected.surface.face_lineage)
    assert infer.stop_reason=="DEPTH_LIMIT"


def test_retire_generated_component_then_add_never_reuses_ledger_rows(monkeypatch):
    from dataclasses import replace
    from models.rss_vnext.material_edit_transaction_v8 import project_live_surface_v8
    state,_,pointer=fixture();state=replace(state,allow_retirement=True)
    xyz=torch.tensor([[[.2,.1,.3]],[[.4,.1,.3]],[[.1,.4,.3]],
                      [[.2,.1,.6]],[[.4,.1,.6]],[[.1,.4,.6]]])
    opened=OpenMaterialRecordsV1(torch.zeros(6,1),xyz,torch.randn(6,1,8),torch.randn(6,8))
    calls=[]
    def emit(self,bank,**kwargs):
        calls.append(bank.xyz.clone())
        assert len(bank.xyz)==6
        return torch.tensor([[3,4,5]])
    monkeypatch.setattr(MaterialOrientedPointerV1,"emit",emit)
    kw=dict(max_vertices=20,max_faces=20,max_delta=.1,max_candidate_faces=20,max_steps_per_owner=4)
    def add(s,ids):
        return apply_live_edit_v8(s,MaterialEditChoiceV1("ADD",MaterialEditPlanV1(add_records=ids),(0,)),
            opened=opened,pointer=pointer,**kw)
    a=add(state,(0,1,2))
    b=apply_live_edit_v8(a,MaterialEditChoiceV1("DELETE",MaterialEditPlanV1(delete_faces=(-1,))),**kw)
    compact,ids=project_live_surface_v8(b.surface)
    assert ids.tolist()==[0,1,2] and len(b.surface.bank.xyz)==6
    assert len(compact.bank.xyz)==3 and compact.bank.offsets.tolist()==[0,3]
    with pytest.raises(ValueError,match="EDIT_DOMAIN"):
        apply_live_edit_v8(b,MaterialEditChoiceV1("EDIT",edit_vertices=(3,)),displacement=torch.zeros(1,3),**kw)
    c=add(b,(3,4,5));compact,ids=project_live_surface_v8(c.surface)
    assert ids.tolist()==[0,1,2,6,7,8]
    assert c.surface.retained_faces.tolist()==[[0,1,2],[6,7,8]]
    assert compact.retained_faces.tolist()==[[0,1,2],[3,4,5]]
    assert face_addresses_v8(c.surface).tolist()==[0,-2]
    torch.testing.assert_close(calls[1][3:],xyz[3:,0].to(calls[1]))
    with pytest.raises(ValueError,match="ADD_REOPEN"):add(c,(0,))


def test_component_delete_candidate_has_one_budget_slot():
    from dataclasses import replace
    from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1
    from models.rss_vnext.material_record_search_v1 import MaterialEditContinuationV1,MaterialEditSearchBudgetV1,search_existing_edits_v1
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditPolicyV1
    p=MaterialShapeProposalV1("a"*64,"b"*40,"c"*64,"d"*64,2,torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.],[.1,.1,.5],[.4,.1,.5],[.1,.4,.5],[.4,.4,.5]]),
        torch.tensor([[0,1,2],[3,4,5],[4,6,5]]),torch.eye(4),torch.eye(4))
    s=prepare_material_edit_v1(p,torch.randn(7,8),MaterialEditPlanV1(),record_capacity=4,max_vertices=20,max_faces=20,
        observation_frame=ObservationAnatomicalFrameV1(torch.zeros(3),torch.tensor(0.)))
    tx=MaterialEditTransactionStateV8(s,allow_retirement=True)
    state=MaterialEditContinuationV1(MaterialEditPlanV1(),torch.zeros(7,3),s,transaction=tx)
    choices=search_existing_edits_v1(MaterialEditPolicyV1(8,2),state,torch.randn(1,4,8),
        budget=MaterialEditSearchBudgetV1(1,0,1,16,4),max_vertices=20)
    assert [c.plan.delete_faces for c in choices if c.kind=="DELETE"]==[(1,2)]


def test_rejected_degenerate_sibling_is_not_keep_or_fatal(monkeypatch):
    from models.rss_vnext.material_record_search_v1 import (
        MaterialEditContinuationV1,MaterialEditSearchBudgetV1,bounded_edit_rollout_v1,select_bounded_edit_path_v1)
    from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditPolicyV1,MaterialEditOutcomeV1
    from models.rss_vnext import material_record_search_v1 as search
    state,_,_=fixture()
    root=MaterialEditContinuationV1(MaterialEditPlanV1(),torch.zeros(3,3),state.surface,transaction=state)
    policy=MaterialEditPolicyV1(8,2).eval();memory=torch.randn(1,4,8)
    bad=MaterialEditChoiceV1("EDIT",edit_vertices=(1,))
    good=MaterialEditChoiceV1("EDIT",edit_vertices=(2,))
    monkeypatch.setattr(search,"search_existing_edits_v1",lambda *a,**k:(bad,good))
    def displacement(choice,h,m,max_delta):
        d=h.new_zeros((len(h),3))
        d[1 if choice==bad else 2]=h.new_tensor([-.5,0.,0.] if choice==bad else [0.,0.,.1])
        return d
    monkeypatch.setattr(policy,"_displacement",displacement)
    monkeypatch.setattr(search,"score_edit_addresses_v1",
        lambda p,k,h,*a:h.new_full((len(h),),0. if k=="KEEP" else 1.))
    def apply(state,choice,packed):
        return apply_live_edit_v8(state,choice,max_vertices=20,max_faces=20,max_delta=.6,
            displacement=packed,enforce_static_topology=True)
    kw=dict(budget=MaterialEditSearchBudgetV1(2,0,1,3,4),max_vertices=20,max_delta=.6,
        realize=None,add_search=lambda s:(),live_apply=apply)
    pred=select_bounded_edit_path_v1(policy,root,memory,**kw)
    assert pred.selected.actions==(good,) and pred.realized_nodes==3
    assert pred.trace[0]["rejected_candidates"][0]["reason"]=="MATERIAL_TRANSACTION_DEGENERATE_FACE_HOLD"
    assert len(pred.trace[0]["logits"])==2
    fit=bounded_edit_rollout_v1(policy,root,memory,evaluate=lambda s:MaterialEditOutcomeV1(
        {"q":s.bank.xyz.square().mean()}),cost_weights={"q":1.},edit_penalty=0.,**kw)
    assert fit.selected.actions==(good,) and fit.evaluated_nodes==2 and fit.attempted_nodes==3
    assert dict(fit.rejected_candidate_counts)=={"MATERIAL_TRANSACTION_DEGENERATE_FACE_HOLD":1}
    def malformed(*a):raise ValueError("MATERIAL_TRANSACTION_EDIT_DOMAIN")
    with pytest.raises(ValueError,match="EDIT_DOMAIN"):
        select_bounded_edit_path_v1(policy,root,memory,**dict(kw,live_apply=malformed))
