"""Dispatch tests with mocked heavy native model owners; no real GPU claim."""
from types import SimpleNamespace
import pytest
import torch
from tools.truth_foundry import native_factory_objective_v8 as owner
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext import native_material_training_v1 as native


def fixture(monkeypatch):
    teacher=SimpleNamespace(source_qualification_key="actor",receipt_sha256=lambda:"c"*64)
    base=dict(teacher=teacher,sequence=object(),manifest="a"*64,registry={},canonical=object(),
        canonical_axis=object(),auxiliary_joint_owner_fields=None)
    calls=[]
    model=SimpleNamespace(cfg=SimpleNamespace(material_domain_policy="ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"),
        native_material_objective_v1=lambda **kw:(calls.append(kw) or dict(loss=torch.tensor(1.),terms={"skin":torch.tensor(1.)})))
    monkeypatch.setattr(owner,"bind_factory_native_reconstruction_v1",lambda **kw:dict(base,registry=kw["registry"]))
    monkeypatch.setattr(owner,"bind_conditional_native_v8",lambda **kw:(kw["base"],
        dict(channel_receipts={},expected_terms={"fixture":["skin"]})))
    monkeypatch.setattr(native,"material_teacher_fields_v1",lambda *a,**kw:dict(schema="fixture"))
    return model,calls


def test_profile_is_required_before_actual_objective_call(monkeypatch):
    model,calls=fixture(monkeypatch);registry={}
    kw=dict(model=model,candidate={"candidate_sha256":"b"*64},manifest="a"*64,
        registry=registry,stage=owner.NATIVE_STAGE)
    _,profile=owner.bind_factory_objective_v8(**kw)
    with pytest.raises(ValueError,match="EXTERNAL_PROFILE_HOLD"):
        owner.execute_factory_objective_v8(**kw)
    assert not calls
    registry["actor:factory_objective:"+owner.NATIVE_STAGE]=dict(schema=owner.SCHEMA,
        profile_sha256=digest_json(profile),dataset_manifest_sha256="a"*64,independent_objective_input_review=True)
    _,report=owner.execute_factory_objective_v8(**kw)
    assert len(calls)==1 and report["actual_terms"]==["skin"] and report["objective_executed"]
    assert not report["training_admission"] and not report["optimizer_started"]
    with pytest.raises(ValueError,match="EXTERNAL_PROFILE_HOLD"):
        owner.execute_factory_objective_v8(**kw,inputs={"seed":1})


def test_missing_expected_loss_is_not_silent_skip(monkeypatch):
    model,calls=fixture(monkeypatch);registry={}
    kw=dict(model=model,candidate={"candidate_sha256":"b"*64},manifest="a"*64,
        registry=registry,stage=owner.NATIVE_STAGE)
    _,profile=owner.bind_factory_objective_v8(**kw)
    registry["actor:factory_objective:"+owner.NATIVE_STAGE]=dict(schema=owner.SCHEMA,
        profile_sha256=digest_json(profile),dataset_manifest_sha256="a"*64,independent_objective_input_review=True)
    model.native_material_objective_v1=lambda **kw:dict(loss=torch.tensor(1.),terms={"face":torch.tensor(1.)})
    with pytest.raises(ValueError,match="EXPECTED_TERM_MISSING"):
        owner.execute_factory_objective_v8(**kw)
    with pytest.raises(ValueError,match="NATIVE_INPUT_FIELDS"):
        owner.bind_factory_objective_v8(**kw,inputs={"teacher":object()})
