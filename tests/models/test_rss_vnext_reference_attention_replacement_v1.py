from dataclasses import asdict, replace
import hashlib
import json
import pytest
import torch
from models.rss_vnext.experts.iris.vnext.scene_core_v1 import (
    CrossFirstDecoderLayerV1, SharedSceneTriplaneVNextV1,
)
from models.rss_vnext.experts.iris.vnext.contracts_v1 import IRISVNextConfigV1
from models.rss_vnext.contracts import RSSvNextConfig
from models.rss_vnext.inference_checkpoint_v1 import _load_config
from models.rss_vnext.training_engine import architecture_digest
from models.rss_vnext.model_config_archive_v1 import matches_model_config_digest_v1


def test_reference_order_and_gradients():
    torch.manual_seed(12)
    m=CrossFirstDecoderLayerV1(8,2,dim_feedforward=32,dropout=0.,batch_first=True,norm_first=True,activation="gelu")
    q=torch.randn(2,4,8,requires_grad=True)
    mem=torch.randn(2,6,8,requires_grad=True)
    x=q+m.multihead_attn(m.norm1(q),mem,mem,need_weights=False)[0]
    y=x+m.self_attn(m.norm2(x),m.norm2(x),m.norm2(x),need_weights=False)[0]
    expected=y+m.linear2(m.activation(m.linear1(m.norm3(y))))
    actual=m(q,mem)
    torch.testing.assert_close(actual,expected,rtol=3e-6,atol=3e-7)
    actual.square().mean().backward()
    assert mem.grad.abs().sum()>0 and q.grad.abs().sum()>0
    for p in (m.self_attn.in_proj_weight,m.multihead_attn.in_proj_weight):
        assert p.grad.abs().sum()>0


def test_actual_shared_decoder_checkpoint_and_eval_parity():
    cfg=replace(IRISVNextConfigV1(),scene_dim=16,attention_heads=4,plane_size=2,
                plane_channels=4,scene_layers=2,scene_gradient_checkpointing=True)
    m=SharedSceneTriplaneVNextV1(cfg)
    assert not hasattr(m,"query_position") and m.decoder.norm.eps==1e-6
    l0,l1=m.decoder.layers
    assert all(isinstance(l,CrossFirstDecoderLayerV1) for l in (l0,l1))
    assert l0.self_attn.in_proj_bias is None and l0.multihead_attn.out_proj.bias is None
    assert l0.norm1.bias is not None and l0.linear1.bias is not None
    assert not torch.equal(l0.self_attn.in_proj_weight,l1.self_attn.in_proj_weight)
    mem=torch.randn(1,6,16,requires_grad=True)
    m.train()
    a=m(mem)
    ga=torch.autograd.grad(a.square().sum(),mem)[0]
    m.eval()
    b=m(mem)
    gb=torch.autograd.grad(b.square().sum(),mem)[0]
    assert a.shape==(1,3,4,4,4)
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(ga,gb)


def test_retired_attention_checkpoint_cannot_reenter_current_graph():
    cfg=RSSvNextConfig.tiny_for_test()
    raw=asdict(cfg)
    raw["iris"].pop("scene_attention_order")
    digest=hashlib.sha256(json.dumps(raw,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode("utf8")).hexdigest()
    with pytest.raises(RuntimeError,match="RETIRED_ATTENTION_ABI"):
        _load_config(raw)
    assert architecture_digest(cfg)!=digest
    assert not matches_model_config_digest_v1(cfg,digest)
    raw["iris"]["scene_attention_order"]="SELF_CROSS_LEGACY_V1"
    with pytest.raises(RuntimeError,match="RETIRED_ATTENTION_ABI"):
        _load_config(raw)
    with pytest.raises(ValueError,match="SCENE_ATTENTION_ORDER_INVALID"):
        SharedSceneTriplaneVNextV1(replace(cfg.iris,scene_attention_order="SELF_CROSS_LEGACY_V1"))
    assert _load_config(asdict(cfg))==cfg
