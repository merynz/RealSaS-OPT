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
