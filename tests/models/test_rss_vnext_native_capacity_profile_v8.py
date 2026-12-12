from dataclasses import asdict,replace
import pytest
import torch
from models.rss_vnext import RSSvNextConfig,RSSvNextUnifiedCharacterModel,RSSvNextPatchEncoderForTests
from models.rss_vnext.busted_humanoid_taxonomy_v2 import make_broad_humanoid_config_v2
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.native_material_training_v1 import configure_material_stage_v1,NATIVE_STAGE,FLOW_STAGE
from models.rss_vnext.inference_checkpoint_v1 import _load_config
from models.rss_vnext.material_record_codec_v1 import MaterialRecordCodeV1
from models.rss_vnext.material_record_exchange_v1 import CoupledMaterialRecordLatentsV1
from models.rss_vnext.material_record_flow_v1 import MaterialRecordStructureV1

def test_selected_capacity_profile_has_no_legacy_graph_and_exact_config_roundtrip():
    c=make_busted_native_capacity_config_v8()
    assert c.material_native_only_graph and c.material_flow_hidden_dim==768
    assert c.control_max_seq>=c.control_max_pointer_entities*(2+c.skin_tokens_per_joint)+8
    assert c.skin_max_influences==12 and c.material_record_code_width==256
    assert c.material_native_local_trs_readout and c.axis_config().native_local_trs_readout
    assert c.material_slr_policy=='E2_DIRECT_SUPERVISION'
    assert not RSSvNextConfig().material_native_local_trs_readout
    assert _load_config(asdict(c))==c
    with pytest.raises(ValueError,match="NATIVE_CAPACITY_POLICY"):
        replace(RSSvNextConfig(),material_native_only_graph=True).validate()

def test_native_only_owner_actual_flow_backward_and_shared_memory_abi():
    base=make_broad_humanoid_config_v2(replace(RSSvNextConfig.tiny_for_test(),
        tessa_surface_requirement="OPTIONAL_RESEARCH",material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8",
        material_record_cell_spacing=.5,material_record_max_vertices=4,material_record_code_width=24))
    c=replace(base,material_native_only_graph=True,control_max_seq=8192,
        material_flow_hidden_dim=64,material_flow_layers=2,material_flow_heads=4,
        material_cell_mixture_components=16)
    def build(cfg):
        return RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    net=build(c)
    old=build(base)
    assert not any(k.startswith("tessa.") and not k.startswith("tessa.material_domain.") for k in net.state_dict())
    assert any(k.startswith("tessa.decoder.") for k in old.state_dict())
    dom=net.tessa.material_domain
    assert dom.encode_blocks is None and dom.decode_blocks is None and dom.surface_code is None
    assert dom.flow.width==c.iris.local_feature_dim and dom.flow.velocity_width==64
    assert len(dom.flow.blocks)==2 and dom.flow.cell_distribution.components==16
    configure_material_stage_v1(net,NATIVE_STAGE)
    assert all(not p.requires_grad for p in dom.flow.parameters())
    configure_material_stage_v1(net,FLOW_STAGE)
    mem=torch.randn(1,17,c.iris.local_feature_dim)
    cells=torch.tensor([[0,0,0],[1,0,0],[0,1,0]])
    z=CoupledMaterialRecordLatentsV1(MaterialRecordCodeV1(cells,torch.randn(3,c.material_record_code_width)),
        torch.randn(1,2,c.material_latent_width+3))
    loss=dom.flow.loss(z,mem)["loss"]
    loss.backward()
    assert torch.isfinite(loss) and dom.flow.velocity_memory.weight.grad is not None
    assert all(torch.isfinite(p.grad).all() for p in dom.flow.parameters() if p.grad is not None)
    assert all(p.grad is None for n,p in net.named_parameters() if not n.startswith("tessa.material_domain.flow."))
    dom.flow.eval()
    with torch.no_grad():
        d=MaterialRecordStructureV1(cells,2)
        a=dom.flow._integrate_structure_v1(d,mem,steps=2,chunk=1,generator=torch.Generator().manual_seed(7))
        b=dom.flow._integrate_structure_v1(d,mem,steps=2,chunk=3,generator=torch.Generator().manual_seed(7))
    assert torch.allclose(a.surface.codes,b.surface.codes,atol=2e-5,rtol=2e-5)
    assert torch.allclose(a.articulation,b.articulation,atol=2e-5,rtol=2e-5)
