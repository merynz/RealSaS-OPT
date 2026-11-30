"""Exact branch-local historical configuration and digest migration."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
import pytest
from models.rss_vnext.contracts import RSSvNextConfig
from models.rss_vnext.inference_checkpoint_v1 import _load_config
from models.rss_vnext.model_config_archive_v1 import (
    SCHEMA, decode_rss_vnext_unified_model_config_v1,
    matches_model_config_digest_v1,
)

def digest(value):
    return sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()

def test_exact_a_b_fork_key_sets_and_no_partial_axis_pair():
    cfg=RSSvNextConfig.tiny_for_test()
    a=asdict(replace(cfg,axis_coordinate_policy="CORE_TAIL_REFINED_V1"))
    del a["surface_base_color_enabled"]
    assert _load_config(a).axis_coordinate_policy=="CORE_TAIL_REFINED_V1"
    assert _load_config(a).surface_base_color_enabled is False
    b=asdict(replace(cfg,surface_base_color_enabled=True))
    del b["axis_coordinate_policy"];del b["axis_root_policy"]
    loaded=_load_config(b)
    assert loaded.surface_base_color_enabled is True and loaded.axis_coordinate_policy=="LINEAR_V6"
    bad=dict(b,axis_coordinate_policy="LINEAR_V6")
    with pytest.raises(RuntimeError,match="CONFIG_KEYS"):_load_config(bad)

def test_historical_b_disabled_appearance_sidecar_hash():
    cfg=RSSvNextConfig.tiny_for_test()
    old=asdict(cfg)
    del old["axis_coordinate_policy"];del old["axis_root_policy"]
    expected=digest({k:v for k,v in old.items() if k!="surface_base_color_enabled"})
    ck="a"*64
    body=dict(schema=SCHEMA,checkpoint_sha256=ck,unified_model_config_sha256=expected,config=old,product_authority=False)
    raw=json.dumps(body,sort_keys=True).encode()
    assert decode_rss_vnext_unified_model_config_v1(raw,expected_checkpoint_sha256=ck,expected_config_sha256=expected)==cfg
    assert matches_model_config_digest_v1(cfg,expected)
    assert not matches_model_config_digest_v1(replace(cfg,surface_base_color_enabled=True),expected)
    body["config"]["surface_base_color_enabled"]=True
    with pytest.raises(RuntimeError,match="CONFIG_DIGEST_DRIFT"):
        decode_rss_vnext_unified_model_config_v1(json.dumps(body).encode(),expected_checkpoint_sha256=ck,expected_config_sha256=expected)
