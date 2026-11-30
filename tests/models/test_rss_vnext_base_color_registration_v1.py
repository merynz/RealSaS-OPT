"""Unified optional appearance head registration; no real admission issuance."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import pytest
import torch
from models.rss_vnext import RSSvNextConfig, RSSvNextUnifiedCharacterModel, RSSvNextPatchEncoderForTests
from models.rss_vnext.inference_checkpoint_v1 import _load_config
from models.rss_vnext.training_engine import architecture_digest


def make(cfg):
    torch.manual_seed(7)
    return RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))


def test_optional_head_registered_frozen_and_legacy_unchanged():
    cfg=RSSvNextConfig.tiny_for_test()
    old=make(cfg); new=make(replace(cfg,surface_base_color_enabled=True))
    assert old.graphics_base_color is None
    assert new.graphics_base_color is not None
    assert all(not p.requires_grad for p in new.graphics_base_color.parameters())
    old_sd=old.state_dict(); new_sd=new.state_dict()
    assert set(new_sd)-set(old_sd)=={'graphics_base_color.0.weight','graphics_base_color.0.bias','graphics_base_color.1.weight','graphics_base_color.1.bias'}
    assert all(torch.equal(v,new_sd[k]) for k,v in old_sd.items())
    assert architecture_digest(cfg)!=architecture_digest(new.cfg)
    rebuilt=make(new.cfg)
    rebuilt.load_state_dict(new_sd,strict=True)
    with pytest.raises(RuntimeError): old.load_state_dict(new_sd,strict=True)
    assert all(not p.requires_grad for p in rebuilt.graphics_base_color.parameters())


def test_disabled_architecture_digest_and_historical_config():
    cfg=RSSvNextConfig.tiny_for_test()
    previous=asdict(cfg); previous.pop('surface_base_color_enabled')
    legacy=sha256(json.dumps(previous,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode('utf8')).hexdigest()
    assert architecture_digest(cfg)==legacy
    assert _load_config(previous)==cfg
    assert _load_config(asdict(replace(cfg,surface_base_color_enabled=True))).surface_base_color_enabled is True
    with pytest.raises(ValueError,match='BASE_COLOR_POLICY'):
        replace(cfg,surface_base_color_enabled=1).validate()
