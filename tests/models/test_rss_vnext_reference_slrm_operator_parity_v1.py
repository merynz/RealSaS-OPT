import torch
from models.rss_vnext.experts.iris.vnext.scene_core_v1 import CrossFirstDecoderLayerV1
from models.rss_vnext.realsas_joint_slrm_render_v1 import semantic_weighted_nll_v1
from models.rss_vnext.realsas_slrm_training_driver_v1 import RealSaSSLRMTrainingLossWeightsV1


def test_reference_order_and_gradients():
    torch.manual_seed(12)
    m=CrossFirstDecoderLayerV1(8,2,dim_feedforward=32,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
    q=torch.randn(2,4,8,requires_grad=True); mem=torch.randn(2,6,8,requires_grad=True)
    x=q+m.multihead_attn(m.norm1(q),mem,mem,need_weights=False)[0]
    y=x+m.self_attn(m.norm2(x),m.norm2(x),m.norm2(x),need_weights=False)[0]
    expected=y+m.linear2(m.activation(m.linear1(m.norm3(y))))
    actual=m(q,mem)
    torch.testing.assert_close(actual,expected,rtol=3e-6,atol=3e-7)
    actual.square().mean().backward()
    assert mem.grad.abs().sum()>0 and q.grad.abs().sum()>0
    for p in (m.self_attn.in_proj_weight,m.multihead_attn.in_proj_weight):
        assert p.grad.abs().sum()>0
    legacy=torch.nn.TransformerDecoderLayer(8,2,dim_feedforward=32,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
    legacy.load_state_dict(m.state_dict())
    assert not torch.allclose(legacy(q,mem),actual)


def test_checkpoint_recompute():
    from torch.utils.checkpoint import checkpoint
    m=CrossFirstDecoderLayerV1(8,2,dim_feedforward=32,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
    q=torch.randn(1,4,8,requires_grad=True); mem=torch.randn(1,6,8,requires_grad=True)
    a=m(q,mem); b=checkpoint(m,q,mem,use_reentrant=False)
    torch.testing.assert_close(a,b,rtol=0,atol=0)
    ga=torch.autograd.grad(a.square().sum(),(q,mem),retain_graph=True)
    gb=torch.autograd.grad(b.square().sum(),(q,mem))
    for x,y in zip(ga,gb): torch.testing.assert_close(x,y)


def test_weighted_semantics_and_published_scalar_coefficients():
    p=torch.tensor([[.4,.3,.2,.1],[.1,.2,.6,.1],[.2,.4,.1,.3]],requires_grad=True)
    y=torch.tensor([1,2,3]); w=torch.tensor([1.255,1.758,.913,.650])
    a=semantic_weighted_nll_v1(p,y,tuple(w.tolist()))
    b=-(w[y]*p[torch.arange(len(y)),y].log()).sum()/w[y].sum()
    torch.testing.assert_close(a,b)
    a.backward(); assert p.grad.abs().sum()>0
    s=RealSaSSLRMTrainingLossWeightsV1()
    assert (s.lpips,s.alpha,s.semantic,s.mesh_depth,s.mesh_normal,s.flexicubes_deformation)==(2.,1.,1.,.5,.2,.5)
    assert s.flexicubes_weight_l2==.1


def test_new_decoder_init_uses_reference_queries_norm_bias_and_independent_blocks():
    from dataclasses import replace
    from models.rss_vnext.experts.iris.vnext.contracts_v1 import IRISVNextConfigV1
    from models.rss_vnext.experts.iris.vnext.scene_core_v1 import SharedSceneTriplaneVNextV1
    cfg=replace(IRISVNextConfigV1(),scene_dim=16,attention_heads=4,plane_size=2,
        plane_channels=4,scene_layers=2,scene_gradient_checkpointing=False)
    m=SharedSceneTriplaneVNextV1(cfg)
    assert m.query_position is None and m.decoder.norm.eps==1e-6
    l0,l1=m.decoder.layers
    assert isinstance(l0,CrossFirstDecoderLayerV1)
    assert l0.self_attn.in_proj_bias is None and l0.multihead_attn.out_proj.bias is None
    assert l0.norm1.bias is not None and l0.linear1.bias is not None
    assert not torch.equal(l0.self_attn.in_proj_weight,l1.self_attn.in_proj_weight)
    assert m(torch.randn(1,6,16)).shape==(1,3,4,4,4)
    old=SharedSceneTriplaneVNextV1(replace(cfg,scene_attention_order="SELF_CROSS_LEGACY_V1"))
    assert old.query_position is not None
    assert not isinstance(old.decoder.layers[0],CrossFirstDecoderLayerV1)
    assert torch.equal(old.decoder.layers[0].self_attn.in_proj_weight,old.decoder.layers[1].self_attn.in_proj_weight)


def test_historical_attention_order_is_preserved_by_exact_config_loader():
    from dataclasses import asdict
    from models.rss_vnext.contracts import RSSvNextConfig
    from models.rss_vnext.inference_checkpoint_v1 import _load_config
    from models.rss_vnext.training_engine import architecture_digest
    from hashlib import sha256
    import json
    cfg=RSSvNextConfig()
    raw=asdict(cfg)
    raw["iris"].pop("scene_attention_order")
    raw.pop("component_context_sequence_enabled")
    old=_load_config(raw)
    assert old.iris.scene_attention_order=="SELF_CROSS_LEGACY_V1"
    expected=sha256(json.dumps(raw,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode("utf8")).hexdigest()
    assert architecture_digest(old)==expected
    assert architecture_digest(cfg)!=expected
