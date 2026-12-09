import torch
from dataclasses import replace,asdict
from models.rss_vnext import RSSvNextConfig,RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
from models.rss_vnext.busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2
from models.rss_vnext.native_material_training_v1 import configure_material_stage_v1,OBSERVATION_POSE_STAGE,EDIT_STAGE
from models.rss_vnext.material_record_edit_policy_v1 import MaterialEditChoiceV1
from models.rss_vnext.inference_checkpoint_v1 import _load_config

def test_contextual_downstream_gradient_ownership():
    c=make_broad_humanoid_config_v2(replace(RSSvNextConfig.tiny_for_test(),
        tessa_surface_requirement="OPTIONAL_RESEARCH",material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24,
        material_pose_context_layers=2,material_edit_context_layers=2))
    assert _load_config(asdict(c))==c
    net=RSSvNextUnifiedCharacterModel(c,vision_encoder=RSSvNextPatchEncoderForTests(c.iris.image_token_dim))
    dom=net.tessa.material_domain
    w=c.iris.local_feature_dim
    mem=torch.randn(1,11,w);h=torch.randn(1,3,w)
    pivots=torch.tensor([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.]])
    configure_material_stage_v1(net,OBSERVATION_POSE_STAGE)
    a=dom.record_pose_bridge.matrices(h,mem,pivots,(-1,0,1))
    b=dom.record_pose_bridge.matrices(h,mem,pivots,(-1,0,0))
    assert not torch.allclose(a,b)
    a[:,:3].square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in dom.record_pose_bridge.pose_context.parameters())
    assert all(p.grad is None for p in dom.record_pose_bridge.fuse.parameters())
    configure_material_stage_v1(net,EDIT_STAGE)
    policy=dom.record_edit_policy
    with torch.no_grad(): policy.delta[-1].weight.normal_(std=.02)
    choice=MaterialEditChoiceV1("EDIT",edit_vertices=(0,2))
    displacement=policy._displacement(choice,h[0],mem,.1)
    assert torch.count_nonzero(displacement[1])==0
    assert displacement.abs().max()<=.1
    displacement.square().sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.delta_context.parameters())
    assert all(p.grad is None for p in dom.record_pose_bridge.pose_context.parameters())


def test_coupled_structure_exact_mixture_and_gradient():
    from models.rss_vnext.material_record_flow_v1 import MaterialRecordFlowV1,MaterialRecordStructureV1
    from models.rss_vnext.material_record_address_v1 import MaterialRecordPolicyV1
    from models.rss_vnext.material_anatomical_cell_distribution_v1 import AnatomicalCellDistributionV1
    from tools.truth_foundry.native_factory_flow_structure_v8 import measure_flow_structure_v8
    flow=MaterialRecordFlowV1(width=32,surface_width=24,articulation_width=11,heads=4,layers=1,
        policy=MaterialRecordPolicyV1((0.,0.,0.),.5,4,"ANATOMICAL_REFERENCE_V1"),
        record_cap=64,joint_cap=32,structure_modes=3,cell_mixture_components=4)
    mem=torch.randn(1,11,32)
    cells=torch.tensor([[0,0,0],[1,0,0],[0,0,0],[-2,3,0]])
    d=MaterialRecordStructureV1(cells,3)
    terms=flow.structure_loss(d,mem)
    flipped=flow.structure_loss(MaterialRecordStructureV1(cells.flip(0),3),mem)
    torch.testing.assert_close(terms["structure_nll"],flipped["structure_nll"])
    rates,params=flow.structure_logits(mem)
    unique,hist=torch.unique(cells,dim=0,return_counts=True)
    counts=rates.new_tensor([3,2])
    log_counts=flow.actor_structure.count_log_prob(rates,counts).sum(-1)
    coeff=torch.lgamma(hist.double().sum()+1)-torch.lgamma(hist.double()+1).sum()
    log_cells=torch.stack([(AnatomicalCellDistributionV1.log_prob(unique,v)*hist).sum()+coeff for v in params[1]])
    expected=-torch.logsumexp(params[0].log_softmax(0)+log_counts+log_cells,0)
    torch.testing.assert_close(expected,terms["structure_nll"])
    terms["structure_nll"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in flow.actor_structure.parameters())
    flow.eval()
    report=measure_flow_structure_v8(flow,mem,d,seed=11,draws=2)
    assert report["learned_cell_probability_conditioned_on_native_counts"]
    assert not report["training_admission"]
    a=flow.sample_structure(mem,generator=torch.Generator().manual_seed(7))
    b=flow.sample_structure(mem,generator=torch.Generator().manual_seed(7))
    assert a.joint_count==b.joint_count and torch.equal(a.cells,b.cells)
