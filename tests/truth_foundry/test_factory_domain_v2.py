import numpy as np
import pytest
import torch
from tools.truth_foundry.component_domain_v2 import Leaf, Domain, validate_inventory, field_batches, signed_mask
from tools.truth_foundry.factory_v2 import validate_recipe, REVIEWABLE
from models.rss_vnext.component_sequence_candidate_v2 import ComponentSequenceCandidateV2, stop_loss, OPEN

def test_variable_inventory_452_without_weld_or_truncation():
    leaves = [Leaf(i,(i,),(i,),"OPEN") for i in range(452)]
    domains = [Domain(0,tuple(range(452)),"a"*64)]
    result = validate_inventory(np.arange(452),leaves,domains)
    assert result["leaves"] == 452 and result["domains"] == 1
    assert not result["teacher_admission"]
    batches = list(field_batches(leaves,query_count=13,pair_budget=5))
    assert sum(s.stop-s.start for _,s in batches) == 452*13

def test_face_loss_and_missing_domain_refuse():
    leaf = Leaf(0,(0,),(0,),"OPEN")
    with pytest.raises(ValueError,match="FACE_PARTITION"):
        validate_inventory(np.arange(2),[leaf],[Domain(0,(0,),"a"*64)])
    with pytest.raises(ValueError,match="LEAF_PARTITION"):
        validate_inventory(np.arange(1),[leaf],[])

def test_signed_candidate_not_admitted():
    leaf = Leaf(0,(0,),(0,),"CLOSED_CANDIDATE")
    with pytest.raises(ValueError,match="SIGN_NOT_INDEPENDENT"):
        signed_mask(leaf,[1.,1.],[-1.,1.],[True,True],trusted_receipts=set())

def test_signed_per_leaf_only():
    leaf = Leaf(0,(0,),(0,),"CLOSED_QUALIFIED","a"*64)
    assert signed_mask(leaf,[1.,1.],[-1.,1.],[True,True],trusted_receipts={"a"*64}).all()
    with pytest.raises(ValueError,match="SIGN_NOT_INDEPENDENT"):
        signed_mask(leaf,[1.,1.],[-1.,1.],[True,True],trusted_receipts=set())

def test_recipe_request_never_admits():
    h="a"*64
    r={k:dict(state="HOLD",reason="missing independent review",evidence_sha256=[h]) for k in REVIEWABLE}
    assert validate_recipe(r,{h})["teacher_admission"] is False
    r["F16"]=r["F00"]
    with pytest.raises(ValueError,match="FIELD_COVERAGE"):
        validate_recipe(r,{h})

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
