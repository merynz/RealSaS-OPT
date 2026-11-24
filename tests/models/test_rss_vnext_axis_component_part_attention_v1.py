from __future__ import annotations
import torch
from models.axis.rig_program_model_v6 import (
    AXISRigProgramConfigV6,AXISRigProgramModelV6,AXISSequenceV6,
    RigProgramEventV6,RigTokenKindV6,
)
from models.rss_vnext.axis_component_part_attention_v1 import (
    qualified_axis_component_part_attention_loss_v1 as loss,
)


def test_real_axis_chain_attention_is_causal_differentiable_and_address_equivariant():
    torch.manual_seed(41)
    axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(
        scene_dim=8,hidden_dim=8,layers=1,heads=2,max_sequence_length=32,
    ))
    events=[
        RigProgramEventV6(RigTokenKindV6.BOS),
        RigProgramEventV6(RigTokenKindV6.JOINT),
        RigProgramEventV6(RigTokenKindV6.JOINT,pointer_a=0),
        RigProgramEventV6(RigTokenKindV6.JOINT,pointer_a=0),
        RigProgramEventV6(RigTokenKindV6.CHAINS_START),
        RigProgramEventV6(RigTokenKindV6.CHAIN,pointer_a=0,pointer_b=1,pointer_c=0),
        RigProgramEventV6(RigTokenKindV6.CHAIN,pointer_a=0,pointer_b=2,pointer_c=1),
    ]
    seq=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    memory=torch.randn(1,8,8,requires_grad=True)
    out=axis(memory,seq,return_causal_hidden=True)
    assert "causal_hidden" not in axis(memory,seq)
    ids=torch.tensor([4,4,9,9,12,12])
    src=torch.tensor([4,9])
    target=torch.tensor([[.8,0.,.2],[0.,.8,.2]],requires_grad=True)
    kwargs=dict(axis=axis,causal_hidden=out["causal_hidden"],sequence=seq,
                source_component_ids=src,source_component_part_mass=target)
    a=loss(memory=memory,component_key_ids=ids,**kwargs)
    order=torch.tensor([2,3,0,1,4,5])
    reordered=torch.cat((memory[:,:2],memory[:,2:][:,order]),dim=1)
    b=loss(memory=reordered,component_key_ids=ids[order],**kwargs)
    torch.testing.assert_close(a,b)
    a.backward()
    assert axis.scene_cross_attention.in_proj_weight.grad.abs().sum()>0
    assert axis.scene_projection.weight.grad.abs().sum()>0
    assert axis.kind_embedding.weight.grad.abs().sum()>0
    assert memory.grad[0,2:6].abs().sum()>0
    assert memory.grad[0,6:].abs().sum()==0
    assert target.grad is None
