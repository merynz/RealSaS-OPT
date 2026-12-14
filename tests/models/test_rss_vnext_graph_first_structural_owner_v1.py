import pytest
import torch
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,AXISRigProgramModelV6,AXISSequenceV6

def test_graph_first_structural_owner_preserves_edges_and_native_addresses():
    torch.manual_seed(18)
    axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
        max_pointer_entities=32,max_sequence_length=64,coord_bins=16,skin_vocab_size=16)).eval()
    b=axis.enable_native_chain_boundary_v1(4)
    m=axis.enable_native_graph_part_relations_v1(4)
    # Synthetic forced predictions are transport fixtures only.
    with torch.no_grad():
        for q in b.parameters():q.zero_()
        b.readout[-1].bias.fill_(-1.)
        m.membership.weight.zero_();m.membership.bias.fill_(1.)
        m.query.weight.zero_();m.key.weight.zero_();m.bias.fill_(1.)
    p=torch.full((4,5),-10.)
    p[0,2]=1.;p[1,2]=1.;p[2,4]=1.;p[3,0]=1.
    out=dict(coord_logits=torch.randn(4,3,16),parent_logits=p,hidden=torch.randn(4,16))
    z=torch.randn(4,4)
    r=axis.read_graph_first_chain_parts_v1(out,z,skin_tokens_per_joint=1)
    assert isinstance(r["sequence"],AXISSequenceV6)
    assert r["native_order"]==(2,0,1,3)
    assert r["native_parents"]==(2,2,-1,0)
    assert r["typed_part_count"]==r["exclusive_joint_part_count"]==1
    assert r["native_declared_part_ids"].tolist()==[0,0,0,0]
    assert not r["full_program_free"] and not r["executable_authority"]
    p[2,0]=2.
    with pytest.raises(ValueError,match="RAW_GRAPH_HOLD"):
        axis.read_graph_first_chain_parts_v1(out,z,skin_tokens_per_joint=1)
