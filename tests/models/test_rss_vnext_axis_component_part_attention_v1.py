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


def test_free_running_attention_proposal_has_exact_component_addresses():
    from models.rss_vnext.axis_component_part_attention_v1 import (
        propose_axis_component_part_addresses_v1,
    )
    from compiler.rss_vnext.core.rss_vnext_axis_component_part_proposal_v1 import (
        validate_axis_component_part_proposal_v1,
    )
    from dataclasses import asdict
    import pytest
    from compiler.realsas_compiler_core.types import QualificationError
    axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(
        scene_dim=8,hidden_dim=8,layers=1,heads=2,max_sequence_length=32,
    )).eval()
    events=[
        RigProgramEventV6(RigTokenKindV6.BOS),
        RigProgramEventV6(RigTokenKindV6.JOINT),
        RigProgramEventV6(RigTokenKindV6.CHAIN,pointer_a=0,pointer_b=0,pointer_c=0),
    ]
    seq=AXISSequenceV6.from_events(events,device=torch.device("cpu"))
    memory=torch.randn(1,5,8)
    with torch.no_grad():
        out=axis(memory,seq,return_causal_hidden=True)
    ids=torch.tensor([4,4,9,9])
    xyz_ids=torch.tensor([4,9,4])
    def predict(keys):
        return propose_axis_component_part_addresses_v1(
            axis=axis,memory=memory,causal_hidden=out["causal_hidden"],
            sequence=seq,component_key_ids=keys,vertex_component_ids=xyz_ids,
        )
    proposal=predict(ids)
    rows=[{**asdict(ev),"kind":int(ev.kind)} for ev in events]
    validate_axis_component_part_proposal_v1(
        proposal,component_ids=xyz_ids.tolist(),control_events=rows,
    )
    assert proposal["component_ids"]==[4,9]
    assert proposal["part_proposals"][0]["component_total_attention"]>0
    assert not proposal["component_ownership_qualified"]
    empty=predict(ids[:0])
    assert empty["part_proposals"][0]["candidate_component_id"] is None
    assert empty["part_proposals"][0]["component_total_attention"]==0
    with pytest.raises(QualificationError,match="COMPONENT_ADDRESS"):
        validate_axis_component_part_proposal_v1(
            proposal,component_ids=[4,10],control_events=rows,
        )


def test_full_bank_material_objective_is_exact_exported_conditional_mass():
    from models.rss_vnext.axis_component_part_attention_v1 import propose_axis_component_part_addresses_v1
    torch.manual_seed(41)
    axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(
        scene_dim=8,hidden_dim=8,layers=1,heads=2,max_sequence_length=32,
    )).eval()
    K=RigTokenKindV6
    seq=AXISSequenceV6.from_events([RigProgramEventV6(K.BOS),
        RigProgramEventV6(K.JOINT),RigProgramEventV6(K.JOINT,pointer_a=0),
        RigProgramEventV6(K.JOINT,pointer_a=0),RigProgramEventV6(K.CHAINS_START),
        RigProgramEventV6(K.CHAIN,pointer_a=0,pointer_b=1,pointer_c=0),
        RigProgramEventV6(K.CHAIN,pointer_a=0,pointer_b=2,pointer_c=1)],
        device=torch.device("cpu"))
    memory=torch.randn(1,8,8,requires_grad=True)
    out=axis(memory,seq,return_causal_hidden=True)
    ids=torch.tensor([4,4,9,9,12,12])
    known=torch.tensor([4,9])
    target=torch.tensor([[.4,0.,.1],[0.,.3,.2]],requires_grad=True)
    kwargs=dict(axis=axis,causal_hidden=out["causal_hidden"],sequence=seq,component_key_ids=ids)
    a=loss(memory=memory,source_component_ids=known,source_component_part_mass=target,
           full_bank_observable=True,**kwargs)
    proposal=propose_axis_component_part_addresses_v1(memory=memory,
        vertex_component_ids=torch.tensor([4,9,12]),**kwargs)
    rows=torch.tensor([row["component_attention_mass"] for row in proposal["part_proposals"]])[:,:2]
    conditional=rows/rows.sum(-1,keepdim=True)
    expected=-conditional.diagonal().log().mean()
    torch.testing.assert_close(a,expected)
    a.backward()
    assert axis.scene_cross_attention.in_proj_weight.grad.norm()>0
    assert target.grad is None
    assert not proposal["component_ownership_qualified"]


def test_actual_axis_and_semantic_owner_keep_large_component_bank():
    from models.rss_vnext.humanoid_semantic_auxiliary_v1 import (
        HumanoidAuxiliarySemanticFieldV1,humanoid_taxonomy_sha256_v1,
    )
    from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,AXISRigProgramModelV6
    torch.manual_seed(11)
    labels=tuple("aux_%02d"%i for i in range(11)); kinds=("AUXILIARY",)*11
    head=HumanoidAuxiliarySemanticFieldV1(vertex_width=16,hidden_width=16,
        labels=labels,kinds=kinds,taxonomy_sha256=humanoid_taxonomy_sha256_v1(labels,kinds))
    h=torch.randn(1,3012,16,requires_grad=True)
    ids=torch.arange(1506).repeat_interleave(2)
    mass=torch.ones(1,len(ids))
    pred=head(h,vertex_mass=mass)
    bank,component,category=head.component_auxiliary_context_v1(pred,h,ids,vertex_mass=mass)
    assert bank.shape==(1,16566,16)
    assert torch.equal(component,torch.arange(1506).repeat_interleave(11))
    assert torch.equal(category,torch.arange(11).repeat(1506))
    axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(
        scene_dim=16,hidden_dim=16,heads=4,layers=1,max_sequence_length=128))
    q=torch.randn(1,80,16)
    keys=axis.scene_projection(bank)
    out,_=axis.condition_layer_v1(q,0,None,keys)
    with torch.no_grad():
        ref=axis.cross_norm(q+axis.scene_cross_attention(q,keys,keys,need_weights=False)[0])
    torch.testing.assert_close(out,ref,atol=1e-6,rtol=1e-5)
    out[...,0].square().mean().backward()
    assert h.grad is not None and torch.isfinite(h.grad).all() and h.grad.abs().sum()>0
    assert head.classifier[-1].weight.grad.abs().sum()>0
    assert axis.scene_cross_attention.in_proj_weight.grad.abs().sum()>0
