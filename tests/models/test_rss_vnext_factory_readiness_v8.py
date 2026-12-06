import pytest
import torch
from types import SimpleNamespace
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry import native_factory_readiness_v8 as r

MAN="a"*64

def setup(monkeypatch):
    model=torch.nn.Linear(2,2);model.cfg=object()
    monkeypatch.setattr(r,"architecture_digest",lambda cfg:"c"*64)
    def bind(**kw):
        key=kw["candidate"]["identity"]["source_qualification_key"]
        if key=="bad":raise ValueError("FACTORY_ACTOR_EXTERNAL_JOIN_NOT_ADMITTED")
        return {"key":key},dict(native_channels=dict(channel_receipts={"socket":None},expected_terms={}),key=key)
    monkeypatch.setattr(r,"bind_factory_objective_v8",bind)
    monkeypatch.setattr(r,"_capacity",lambda model,kw,**opts:dict(all_listed_bounds_satisfied=kw["key"]!="large"))
    def review(profile,*args):
        if profile["key"]=="review":raise ValueError("FACTORY_OBJECTIVE_EXTERNAL_PROFILE_HOLD")
    monkeypatch.setattr(r,"_require_reviewed_profile_v8",review)
    def inv(key,asset):
        ident=dict(dataset_manifest_sha256=MAN,source_qualification_key=key,source_asset_sha256=asset)
        split=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",dataset_manifest_sha256=MAN,
            source_qualification_key=key,source_asset_sha256=asset,source_family_id="family",
            split="fit",independent_source_family_review=True)
        return dict(source_key=key,asset=asset,family="family",registry={key+":phase_source_split":split},
            candidate=dict(identity=ident,candidate_sha256=digest_json(ident)))
    return model,inv

def test_stage_readiness_distinguishes_absent_review_capacity_and_pass(monkeypatch):
    model,inv=setup(monkeypatch)
    rows=[inv(k,str(i+1)*64) for i,k in enumerate(("ok","bad","large","review","absent"))]
    rows[-1]["candidate"]=None
    opts=dict(model=model,manifest=MAN,max_replay_faces=100,max_steps_per_owner=12)
    got=r.audit_native_factory_stage_v8(stage=r.NATIVE_STAGE,invocations=iter(rows),**opts)
    assert [x["status"] for x in got["rows"]]==["BINDER_AND_CAPACITY_PASS","BINDER_HOLD","RESOURCE_HOLD",
        "OBJECTIVE_REVIEW_HOLD","NOT_SUPPLIED"]
    assert got["rows"][0]["native_optional_receipts"]=={"socket":None}
    assert got["rows"][1]["reason"]=="FACTORY_ACTOR_EXTERNAL_JOIN_NOT_ADMITTED"
    assert not got["training_admission"] and not got["objective_executed"]
    token=r.audit_native_factory_stage_v8(stage=r.TOKEN_STAGE,invocations=rows[:1],**opts)
    joined=r.summarize_native_factory_readiness_v8((got,token))
    assert joined["actor_count"]==5 and joined["source_family_count"]==1
    assert joined["actors"][1]["stages"][r.TOKEN_STAGE]["status"]=="NOT_MEASURED"
    assert not joined["temporal_survival_qualified"]
    with pytest.raises(ValueError,match="REPORT_DRIFT"):
        r.summarize_native_factory_readiness_v8((dict(got,stage=r.TOKEN_STAGE),))

def test_unstructured_programming_error_is_not_source_hold(monkeypatch):
    model,inv=setup(monkeypatch)
    def broken(**kw):raise ValueError("cannot reshape array")
    monkeypatch.setattr(r,"bind_factory_objective_v8",broken)
    with pytest.raises(ValueError,match="cannot reshape"):
        r.audit_native_factory_stage_v8(model=model,manifest=MAN,stage=r.NATIVE_STAGE,
            invocations=[inv("ok","1"*64)],max_replay_faces=10,max_steps_per_owner=3)
