import torch
import pytest
from models.axis.rig_program_model_v6 import AXISRigProgramConfigV6,AXISRigProgramModelV6
from models.rss_vnext.experts.axis.native_graph_first_candidate_v1 import (
    NativeGraphFirstCandidateV1,NativeFactorizedGraphReadoutV1,
)

def test_factorized_checkpoint_transport_no_duplicate_heads():
    torch.manual_seed(33)
    torch.set_num_threads(1)
    c=NativeGraphFirstCandidateV1(32,16,4).eval()
    p=NativeGraphFirstCandidateV1(32,16,4).eval()
    m=NativeFactorizedGraphReadoutV1(32,16,4).eval()
    m.import_v92_branches(c.state_dict(),p.state_dict())
    x=torch.randn(9,32)
    with torch.no_grad():
        a=m(x)
        torch.testing.assert_close(a["coord_logits"],c(x,contextual=False)["coord_logits"],rtol=0,atol=0)
        torch.testing.assert_close(a["parent_logits"],p(x,contextual=True)["parent_logits"],rtol=0,atol=0)
        torch.testing.assert_close(a["hidden"],p(x,contextual=True)["hidden"],rtol=0,atol=0)
    assert sum(q.numel() for q in m.parameters())<sum(q.numel() for q in c.parameters())+sum(q.numel() for q in p.parameters())

def test_actual_owner_registration_and_native_address_transport():
    c=AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
        max_pointer_entities=32,max_sequence_length=64,coord_bins=16,skin_vocab_size=16,
        material_joint_readout=True,native_local_trs_readout=True,surface_bank_tokens=2,articulation_input_dim=16)
    axis=AXISRigProgramModelV6(c).eval()
    assert not any(k.startswith("factorized_native_graph.") for k in axis.state_dict())
    m=axis.enable_factorized_native_graph_v1()
    assert any(k.startswith("factorized_native_graph.") for k in axis.state_dict())
    memory=torch.randn(1,7,16)
    out=axis.read_factorized_native_graph_v1(memory,joint_count=4)
    assert out["parent_logits"].shape==(4,5)
    # A synthetic graph is only a transport fixture, not a learned prediction.
    z=torch.full((4,5),-10.)
    z[0,2]=1.;z[1,2]=1.;z[2,4]=1.;z[3,0]=1.
    z[:,:4].fill_diagonal_(float("-inf"))
    out["parent_logits"]=z
    graph,trs=axis.read_factorized_native_mechanics_v1(out)
    assert graph["order"]==(2,0,1,3)
    assert graph["causal_parents"]==(-1,0,0,1)
    assert trs["translation"].shape==(4,3)
    z[2,0]=2.
    with pytest.raises(ValueError,match="RAW_GRAPH_HOLD"):
        axis.read_factorized_native_mechanics_v1(out)


def test_configured_native_graph_checkpoint_and_direct_gradient():
    from dataclasses import replace
    c=AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
        max_pointer_entities=32,max_sequence_length=64,coord_bins=16,skin_vocab_size=16,
        material_joint_readout=True,native_local_trs_readout=True,surface_bank_tokens=2,
        articulation_input_dim=16,factorized_native_graph=True)
    axis=AXISRigProgramModelV6(c)
    assert AXISRigProgramConfigV6.from_dict(c.to_dict())==c
    clone=AXISRigProgramModelV6(c)
    clone.load_state_dict(axis.state_dict(),strict=True)
    legacy=AXISRigProgramModelV6(replace(c,factorized_native_graph=False))
    assert "factorized_native_graph" not in legacy.config.to_dict()
    assert not any(k.startswith("factorized_native_graph.") for k in legacy.state_dict())
    with pytest.raises(RuntimeError):legacy.load_state_dict(axis.state_dict(),strict=True)
    memory=torch.randn(1,6,16,requires_grad=True)
    out=axis.read_factorized_native_graph_v1(memory,joint_count=4)
    parents=(-1,0,1,0)
    objective,_=axis.factorized_native_graph.objective(out,torch.zeros((4,3),dtype=torch.long),
        torch.tensor(parents))
    p=axis.read_native_reference_trs_v1(out["hidden"],parents)
    (objective+p["translation"].square().mean()).backward()
    for head in (axis.factorized_native_graph.coord,axis.factorized_native_graph.query,
                 axis.factorized_native_graph.key,axis.native_local_trs_head):
        assert head.weight.grad is not None and float(head.weight.grad.abs().sum())>0
    assert memory.grad is not None and float(memory.grad.abs().sum())>0
    assert axis.coord_head.weight.grad is None and axis.pointer_a_head.weight.grad is None


def test_factorized_raw_graph_nonfinite_holds_without_repair():
    m=NativeFactorizedGraphReadoutV1(16,8,4).eval()
    out=m(torch.randn(3,16))
    out["parent_logits"][0,1]=float("nan")
    with pytest.raises(ValueError,match="LOGIT_DOMAIN"):
        m.serialize_graph(out)
