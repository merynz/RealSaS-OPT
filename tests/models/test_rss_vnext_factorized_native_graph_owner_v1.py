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


def test_v104_configured_structure_and_reviewed_objective_backward():
    from dataclasses import replace
    from types import SimpleNamespace
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8
    from models.rss_vnext.native_semantic_standardization_v8 import NativeJointMorphologyTargetsV8
    from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import HumanoidAuxiliaryJointOwnerHeadV1
    from models.rss_vnext.native_graph_structure_v1 import native_graph_structure_objective_v1
    from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    from dataclasses import asdict
    cfg=make_busted_native_capacity_config_v8(native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
    assert _load_config(asdict(cfg))==cfg
    k=len(LABELS_V8)+1
    c=AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,layers=1,heads=4,
        max_pointer_entities=32,max_sequence_length=128,coord_bins=16,skin_vocab_size=16,
        material_joint_readout=True,native_local_trs_readout=True,surface_bank_tokens=2,
        articulation_input_dim=16,factorized_native_graph=True,native_graph_structure_categories=k)
    axis=AXISRigProgramModelV6(c)
    clone=AXISRigProgramModelV6(c);clone.load_state_dict(axis.state_dict(),strict=True)
    old=AXISRigProgramModelV6(replace(c,native_graph_structure_categories=0))
    assert not any(x.startswith("native_chain_boundary.") or x.startswith("native_graph_part_relations.") for x in old.state_dict())
    with pytest.raises(RuntimeError):old.load_state_dict(axis.state_dict(),strict=True)
    head=HumanoidAuxiliaryJointOwnerHeadV1(joint_width=16,category_width=16,
        auxiliary_category_mask=tuple(i>=11 for i in range(k-1)),function_enabled=True)
    m=SimpleNamespace(axis=axis,cfg=SimpleNamespace(skin_tokens_per_joint=1),humanoid_auxiliary_joint_owner=head)
    memory=torch.randn(1,8,16,requires_grad=True)
    graph=axis.read_factorized_native_graph_v1(memory,joint_count=5)
    # Fix only the cut decision for a deterministic fit fixture. The loss
    # still differentiates through the actual registered boundary owner.
    with torch.no_grad():
        axis.native_chain_boundary.readout[-1].weight.zero_()
        axis.native_chain_boundary.readout[-1].bias.fill_(-1.)
    parents=(-1,0,1,0,3)
    labels=torch.tensor([[0,1,1,11,11]])
    review=dict(candidate_only=True,teacher_admission=False,review_sha256="a"*64,
        morphology_targets=NativeJointMorphologyTargetsV8(labels,torch.ones_like(labels,dtype=torch.bool),"a"*64),
        part_graph=SimpleNamespace(chain_paths=((0,1,2),(0,3,4)),part_by_chain=(-1,0)))
    context=torch.randn(1,k-1,16,requires_grad=True)
    semantic=(SimpleNamespace(category_context=context),None,None)
    proposal,terms,receipt=native_graph_structure_objective_v1(m,graph,semantic,parents,review)
    assert set(terms)=={"native_graph_morphology","native_graph_chain_boundary","native_graph_part_relation"}
    assert receipt["known_boundary"]==2 and receipt["known_part_paths"]==receipt["known_body_paths"]==1
    assert proposal["fit_parent_addresses"] and not proposal["executable_authority"]
    sum(terms.values()).backward()
    for p in (head.joint_query[-1].weight,axis.native_chain_boundary.readout[-1].weight,
              axis.native_graph_part_relations.membership.weight,context,memory):
        assert p.grad is not None and float(p.grad.abs().sum())>0
    # Missing review is masked, not a negative morphology/PART label.
    same,none,receipt=native_graph_structure_objective_v1(m,graph,semantic,parents,None)
    assert not none and not receipt["review_present"]
    assert torch.equal(same["native_joint_group_ids"],proposal["native_joint_group_ids"])


def test_v104_factory_review_relation_and_free_address_transport():
    from types import SimpleNamespace
    from models.rss_vnext.busted_humanoid_taxonomy_v2 import LABELS_V8
    from models.rss_vnext.humanoid_auxiliary_joint_owner_v1 import HumanoidAuxiliaryJointOwnerHeadV1
    from models.rss_vnext.native_graph_structure_v1 import native_graph_structure_objective_v1,native_graph_morphology_v1
    from models.rss_vnext.hierarchical_skin_field_v1 import axis_joint_group_ids_v1
    from tools.truth_foundry.native_factory_objective_v8 import prepare_factory_axis3_review_candidate_v8
    from tests.models.test_rss_vnext_factory_axis3_review_candidate_v8 import fixture
    torch.manual_seed(104)
    k=len(LABELS_V8)+1
    axis=AXISRigProgramModelV6(AXISRigProgramConfigV6(scene_dim=16,hidden_dim=16,
        layers=1,heads=4,max_pointer_entities=32,max_sequence_length=128,coord_bins=16,
        skin_vocab_size=16,material_joint_readout=True,native_local_trs_readout=True,
        surface_bank_tokens=2,articulation_input_dim=16,factorized_native_graph=True,
        native_graph_structure_categories=k,allow_deform_forest=True))
    head=HumanoidAuxiliaryJointOwnerHeadV1(joint_width=16,category_width=16,
        auxiliary_category_mask=tuple(i>=11 for i in range(k-1)),function_enabled=True)
    model=SimpleNamespace(axis=axis,cfg=SimpleNamespace(skin_tokens_per_joint=1),humanoid_auxiliary_joint_owner=head)
    kw=fixture();review=prepare_factory_axis3_review_candidate_v8(**kw)
    parents=kw["bound"]["targets"]["parents"]
    with torch.no_grad():
        axis.native_chain_boundary.readout[-1].weight.zero_()
        axis.native_chain_boundary.readout[-1].bias.fill_(-1.)
    graph=axis.read_factorized_native_graph_v1(torch.randn(1,8,16),joint_count=5)
    context=(SimpleNamespace(category_context=torch.randn(1,k-1,16)),None,None)
    fit,terms,receipt=native_graph_structure_objective_v1(model,graph,context,parents,review)
    assert receipt["known_part_paths"]==2
    terms["native_graph_part_relation"].backward()
    assert axis.native_graph_part_relations.query.weight.grad.abs().sum()>0
    assert axis.native_graph_part_relations.key.weight.grad.abs().sum()>0
    # Raw predicted parent logits forced only for this transport regression.
    axis.eval()
    order=[4,3,2,1,0];back={v:i for i,v in enumerate(order)}
    p=torch.full((5,6),-10.)
    for i,v in enumerate(order):
        par=parents[v];p[i,5 if par<0 else back[par]]=10.
    p[:,:5].fill_diagonal_(float("-inf"))
    g={**graph,"hidden":graph["hidden"][order],"coord_logits":graph["coord_logits"][order],
       "parent_logits":p}
    free=axis.read_graph_first_chain_parts_v1(g,native_graph_morphology_v1(model,g,context)[0],
        skin_tokens_per_joint=1)
    assert not free["fit_parent_addresses"] and not free["executable_authority"]
    assert torch.equal(free["native_joint_group_ids"][list(free["native_order"])],
        axis_joint_group_ids_v1(free["sequence"]))
    single=dict(hidden=g["hidden"][:1],coord_logits=g["coord_logits"][:1],
        parent_logits=torch.tensor([[-float("inf"),0.]]))
    isolated=axis.read_graph_first_chain_parts_v1(single,native_graph_morphology_v1(model,single,context)[0],
        skin_tokens_per_joint=1)
    assert isolated["native_joint_group_ids"].tolist()==[-1] and not isolated["paths"]
