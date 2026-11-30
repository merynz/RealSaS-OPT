from __future__ import annotations

import pytest
import torch
from models.rss_vnext.component_conditioned_udf_v1 import (
    RSSvNextComponentConditionedUDFV1,KIND_UNKNOWN,
)
from models.rss_vnext.component_context_sequence_v1 import (
    ComponentContextSequenceV1,context_existence_loss_v1,
    query_component_context_field_v1,
)


def test_variable_geometric_contexts_reuse_same_signed_udf_and_gradients():
    torch.manual_seed(39)
    torch.set_num_threads(1)
    model=ComponentContextSequenceV1(8)
    head=RSSvNextComponentConditionedUDFV1(8,signed_enabled=True)
    h=torch.randn(1,8,8,requires_grad=True)
    point_h=torch.randn(1,5,8,requires_grad=True)
    # More than both current teacher and region-query capacities.
    slots,logits=model.unroll(h,steps=301,step_budget=400)
    assert slots.shape==(1,301,8)
    existence=context_existence_loss_v1(logits,qualified_count=300,complete_inventory=True)
    unsigned=query_component_context_field_v1(head,point_h,slots,index=299)
    signed=query_component_context_field_v1(head,point_h,slots,index=299,signed=True)
    torch.testing.assert_close(unsigned,head.query_slot(point_h,slots[:,299:300],slot_index=0))
    (existence+unsigned.mean()+signed.square().mean()).backward()
    for param in (h,point_h,model.recurrent.weight_hh,head.distance[0].weight,
                  head.signed_distance[0].weight):
        assert param.grad is not None and bool(torch.isfinite(param.grad).all())
        assert param.grad.abs().sum()>0
    with pytest.raises(ValueError,match="RESOURCE_HOLD"):
        model.unroll(h,steps=301,step_budget=300)


def test_partial_inventory_never_supervises_stop():
    logits=torch.zeros(1,3,2,requires_grad=True)
    loss=context_existence_loss_v1(logits,qualified_count=3,complete_inventory=False)
    loss.backward()
    assert (logits.grad[0,:,0]>0).all()
    assert (logits.grad[0,:,1]<0).all()
    with pytest.raises(ValueError,match="EXISTENCE_TARGET"):
        context_existence_loss_v1(logits,qualified_count=3,complete_inventory=True)


def test_context_stop_and_unknown_kind_are_independent(monkeypatch):
    model=ComponentContextSequenceV1(8).eval()
    head=RSSvNextComponentConditionedUDFV1(8).eval()
    h=torch.zeros(1,4,8)
    with torch.no_grad():
        head.kind[-1].weight.zero_()
        head.kind[-1].bias.zero_()
    count=0
    def step(h,state,previous):
        nonlocal count
        count+=1
        logits=h.new_tensor([[-9.,9.] if count<=40 else [9.,-9.]])
        return state,previous,logits
    monkeypatch.setattr(model,"step",step)
    with pytest.raises(ValueError,match="BUDGET_EXHAUSTED"):
        model.propose(h,field_head=head,step_budget=40)
    count=0
    out=model.propose(h,field_head=head,step_budget=41)
    assert out.stopped and out.contexts.shape==(1,40,8)
    assert out.kinds==(KIND_UNKNOWN,)*40
