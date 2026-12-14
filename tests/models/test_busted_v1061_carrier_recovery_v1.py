"""V106.1: isolated frozen carrier receipt is not historical skin parity."""
import json
from copy import deepcopy
import pytest
from tools.truth_foundry.native_mira_r4_court_v106 import (
    read_pins, SOURCE_CKPT, DENSE_STRUCT,
)

def receipt(name):
    _,actor=DENSE_STRUCT[name]
    checks=dict(reference_prediction=3e-7,bind_prediction=6e-7,
                skin_prediction=4e-7,reference_replay=6e-7,reference_joints_prediction=2e-7)
    return dict(actor=actor,source_verified=True,source_replay_rmse=2e-9,
                checkpoint_checks=checks,checkpoint_max_abs=max(checks.values()),
                factor_sha256="a"*64,historical_skin_replay_parity=True)

def manifest():
    m=dict(checkpoint_sha256=SOURCE_CKPT,repository_commit="92d46d39d8bb60fe12fc5a907931172300af3d8a",
           actors={name:receipt(name) for name in DENSE_STRUCT})
    return m

def scoped():
    m=manifest()
    m.update(recovery_policy="V106_1_FROZEN_CARRIER_ONLY",historical_skin_replay_admission=False)
    r=m["actors"]["Hatssut"]
    r["checkpoint_checks"].update(skin_prediction=.080696,reference_replay=.023579)
    r.update(checkpoint_max_abs=.080696,historical_skin_replay_parity=False,
        historical_eval_sha256="a25cebd6380899a771b1a718d9f032ab08289a78863c03c9422d890662170675",
        factor_scope="FROZEN_CARRIER_ONLY_HISTORICAL_SKIN_HOLD",same_mode_repeated=True,
        old_skin_used_as_input=False,source_identity_exact=True,checkpoint_state_unchanged=True,
        carrier_repeat_checks=dict(vertex_context=1e-6,joint_hidden=2e-6))
    return m

def read(tmp_path,m):
    (tmp_path/"DENSE_EXTRACTION.json").write_text(json.dumps(m))
    return read_pins(tmp_path)

def test_v1061_strict_parity(tmp_path):
    assert len(read(tmp_path,manifest())[0])==4

def test_v1061_scoped_is_not_replay_admission(tmp_path):
    m=scoped()
    _,out=read(tmp_path,m)
    assert out["historical_skin_replay_admission"] is False
    assert out["actors"]["Hatssut"]["checkpoint_max_abs"]==.080696

@pytest.mark.parametrize("key,value",[
    ("historical_skin_replay_parity",True),
    ("same_mode_repeated",False),
    ("old_skin_used_as_input",True),
    ("source_identity_exact",False),
    ("checkpoint_state_unchanged",False),
    ("carrier_repeat_checks",dict(vertex_context=.0001,joint_hidden=0.)),
    ("historical_eval_sha256","b"*64),
])
def test_v1061_reject_invalid_carrier_certificate(tmp_path,key,value):
    m=scoped();m["actors"]["Hatssut"][key]=value
    with pytest.raises(ValueError,match="V106_DENSE_FACTOR_PROVENANCE"):
        read(tmp_path,m)

def test_v1061_reject_upstream_geometry_drift(tmp_path):
    m=scoped();m["actors"]["Hatssut"]["checkpoint_checks"]["bind_prediction"]=.01
    with pytest.raises(ValueError,match="V106_DENSE_FACTOR_PROVENANCE"):
        read(tmp_path,m)

def test_v1061_reject_generic_relaxation(tmp_path):
    m=scoped();r=deepcopy(m["actors"]["Hatssut"]);r["actor"]="SK365";m["actors"]["Valkyra"]=r
    with pytest.raises(ValueError,match="V106_DENSE_FACTOR_PROVENANCE"):
        read(tmp_path,m)
