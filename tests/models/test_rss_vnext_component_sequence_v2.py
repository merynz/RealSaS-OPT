import pytest
import torch
from models.rss_vnext.component_sequence_candidate_v2 import ComponentSequenceCandidateV2, stop_loss, OPEN

def test_recurrent_rollout_beyond_old_limit_and_gradient():
    model=ComponentSequenceCandidateV2(8)
    h=torch.randn(1,4,8,requires_grad=True)
    slots,logits=model.unroll(h,66)
    loss=stop_loss(logits,torch.full((65,),OPEN),complete_inventory=True)
    loss=loss+model.query_leaf(h,slots[:,64],chunk=2).mean()
    loss.backward()
    assert slots.shape==(1,66,8) and torch.isfinite(h.grad).all() and h.grad.abs().sum()>0

def test_budget_exhaustion_never_returns_partial_inventory():
    model=ComponentSequenceCandidateV2(8)
    with torch.no_grad():
        model.kind.weight.zero_()
        model.kind.bias.copy_(torch.tensor([-10.,10.,-10.]))
    with pytest.raises(ValueError,match="BUDGET_EXHAUSTED"):
        model.propose(torch.randn(1,3,8),step_budget=453)

def test_partial_inventory_cannot_supervise_stop():
    with pytest.raises(ValueError,match="COMPLETE_INVENTORY"):
        stop_loss(torch.zeros(1,2,3),torch.tensor([OPEN]),complete_inventory=False)

def test_variable_leaf_objective_qualified_permutation_and_gradients():
    from models.rss_vnext.component_sequence_training_v2 import SourceLeafFieldInventoryV2, matched_leaf_objective, SCHEMA
    from models.rss_vnext.native_face_layer_truth_v1 import tensor_sha256_v1
    n=35
    q=torch.randn(5,3)
    u=torch.rand(n,5)+.1
    teacher=SourceLeafFieldInventoryV2("a"*64,"test","b"*64,q,torch.arange(n),torch.full((n,),OPEN),u,torch.ones_like(u,dtype=torch.bool),torch.zeros_like(u),torch.zeros_like(u,dtype=torch.bool),torch.arange(n)//2)
    row=dict(schema=SCHEMA,source_asset_sha256="a"*64,inventory_sha256="b"*64,independently_complete_inventory=True,source_rights_independently_verified=True,canonical_frame_independently_verified=True,per_leaf_fields_independently_verified=True,geometric_domain_relations_independently_verified=True)
    for key in ("query_xyz","native_leaf_ids","kinds","udf","udf_mask","sdf","sdf_mask","domain_ids"):
        row[key+"_sha256"]=tensor_sha256_v1(getattr(teacher,key))
    m=ComponentSequenceCandidateV2(8)
    h=torch.randn(1,3,8,requires_grad=True)
    ph=torch.randn(1,5,8,requires_grad=True)
    out=matched_leaf_objective(m,h=h,point_h=ph,source_query_xyz=q,teacher=teacher,registry={"test":row},query_chunk=2)
    assert len(set(out["matched_source_rows"]))==n and out["known_relation_pairs"]==n*(n-1)//2
    out["loss"].backward()
    assert h.grad is not None and ph.grad is not None and torch.isfinite(h.grad).all()
    with pytest.raises(ValueError,match="INDEPENDENT_SOURCE"):
        matched_leaf_objective(m,h=h,point_h=ph,source_query_xyz=q,teacher=teacher,registry={})


def test_context_existence_is_not_domain_certainty(monkeypatch):
    model=ComponentSequenceCandidateV2(8,context_only=True)
    scores=iter((torch.tensor([[-10.,2.,2.]]),torch.tensor([[10.,-10.,-10.]])))
    def step(h,state,previous):
        return state,previous,next(scores).to(h)
    monkeypatch.setattr(model,"step",step)
    slots,kinds=model.propose_contexts(torch.randn(1,3,8),step_budget=2)
    assert slots.shape==(1,1,8)
    assert kinds==(-1,)  # known existence, unresolved domain; not OPEN
    with pytest.raises(ValueError,match="EXISTENCE_UNCERTAIN"):
        monkeypatch.setattr(model,"step",lambda h,state,previous:
            (state,previous,torch.tensor([[.69314718,0.,0.]]).to(h)))
        model.propose_contexts(torch.randn(1,3,8),step_budget=1)
