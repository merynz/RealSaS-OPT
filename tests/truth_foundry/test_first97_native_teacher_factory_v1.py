import json
import numpy as np
import pytest
from tools.truth_foundry import first97_native_teacher_factory_v1 as factory

def test_taxonomy_uses_exact_model_roles():
    tax,sha=factory.taxonomy_v1()
    assert len(sha)==64
    assert len(tax["ROLE_NAMES_V2"])==len(tax["ROLE_PARENTS_V2"])==19
    assert tax["SLR_ROLES_V2"]==("anatomy","garment","equipment","hair_fur")

def test_family_failure_does_not_discard_other_numeric_candidates(tmp_path,monkeypatch):
    monkeypatch.delenv("GITHUB_ACTIONS",raising=False)
    # Exact population shape, two source variants, no manufactured production receipts.
    keys=[f"x{i}" for i in range(96)]+["airi__variant_A","airi__variant_B"]
    plan=dict(expected_sources=97,expected_scopes=98,
              protected_receipts={x:"0"*64 for x in keys},pending=[],source_locators={})
    native=tmp_path/"native";native.mkdir()
    actor=native/"x0";actor.mkdir()
    (actor/"RECEIPT.json").write_text(json.dumps({"source_sha256":"a"*64}))
    def identity(item,folder):
        if folder!=actor:raise ValueError("TEST_MISSING")
    monkeypatch.setattr(factory,"_native_identity",identity)
    monkeypatch.setattr(factory,"_verify_inputs",lambda *a:None)
    monkeypatch.setattr(factory,"_frame",lambda *a:{"teacher_admission":False,"model_batch_bound":False})
    monkeypatch.setattr(factory,"_rig_presence",lambda *a:False)
    def fail(*args,**kwargs):raise ValueError("TEST_SURFACE_HOLD")
    monkeypatch.setattr(factory,"materialize_native_surface_targets_v1",fail)
    output=tmp_path/"out"
    report=factory.run_v1(plan,native,output)
    assert report["processed_scopes"]==98
    row=next(r for r in report["rows"] if r["scope"]=="x0")
    assert row["families"]["frame"]["state"]=="NUMERIC_CANDIDATE"
    assert row["families"]["rig"]["state"]=="NOT_APPLICABLE_NO_NATIVE_SKIN_PALETTE"
    assert row["families"]["surface"]["state"]=="HOLD"
    assert not report["teacher_admission"]
    report=factory.run_v1(plan,native,output)
    row=next(r for r in report["rows"] if r["scope"]=="x0")
    assert row["families"]["frame"]["reused"] is True
    assert row["families"]["rig"]["reused"] is True
