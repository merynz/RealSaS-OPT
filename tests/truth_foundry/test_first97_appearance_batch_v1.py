"""Population worker orchestration tests, not a material qualification."""
from pathlib import Path
import json
import numpy as np
import pytest

try:
    from tools.truth_foundry import first97_appearance_batch_v1 as w
except ModuleNotFoundError as e:
    if e.name not in ('tools','tools.truth_foundry'): raise
    import first97_appearance_batch_v1 as w


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    # Only this synthetic fixture executes the private worker in CI.
    # Production entrypoints retain their fail-closed Actions guard.
    monkeypatch.delenv('GITHUB_ACTIONS', raising=False)
    rows=[dict(scope=f's{i:03d}',source_id=f'source{min(i,96)}',archive_sha256='a'*64,native_receipt_sha256='b'*64) for i in range(98)]
    manifest=tmp_path/'MANIFEST.json'; w.write(manifest,dict(rows=rows,expected_actors=98,expected_sources=97))
    native=tmp_path/'native'; base=tmp_path/'baseline'; rec=tmp_path/'recovery'; out=tmp_path/'output'
    for p in (native,base,rec): p.mkdir()
    w.write(base/'SUMMARY.json',dict(rows=[dict(scope=r['scope'],source_id=r['source_id'],families={f:dict(state='NUMERIC_CANDIDATE') for f in ('frame','surface')}) for r in rows]))
    w.write(rec/'SUMMARY.json',dict(baseline_summary_sha256=w.sha(base/'SUMMARY.json'),baseline_untouched=True,teacher_admission=False,model_batch_bound=False))
    monkeypatch.setattr(w.binder,'read',lambda p,h: dict(files={'CAMERAS.json':'c'*64},source_sha256='d'*64,reference_pose='native_default') if p.name=='RECEIPT.json' else dict(view_angles=list(w.ANGLES),camera_13=[[]]*8))
    calls=[]
    def replay(actor,nr,angle,camera):
        calls.append(angle)
        return dict(hit_count=1,replay_valid_hits=1),dict(dummy=np.ones(1))
    monkeypatch.setattr(w.material,'replay',replay)
    monkeypatch.setattr(w.binder,'bind',lambda *a,**k: (dict(trainer_mask=np.zeros(1,bool)),dict(query_count=1,teacher_admission=False,model_batch_bound=False,training_started=False)))
    return (manifest,native,base,rec,out),calls


def test_resume_and_drift(fixture):
    args,calls=fixture; out=args[-1]
    a=w.run(*args,scopes=['s000']); assert a['states']=={'NUMERIC_CANDIDATE':1} and len(calls)==8
    assert w.run(*args,scopes=['s000'])==a and len(calls)==8
    with pytest.raises(ValueError,match='PLAN_DRIFT'): w.run(*args,scopes=['s000'],budget=3)
    (out/'s000'/'REPORT.json').write_text('{}')
    b=w.run(*args,scopes=['s000']); assert b['states']=={'HOLD':1} and 'OUTPUT_HASH_DRIFT' in b['rows'][0]['reason']


def test_partial_view_not_complete(fixture, monkeypatch):
    args,calls=fixture; original=w.material.replay
    def replay(actor,nr,angle,camera):
        if angle==45: raise ValueError('TEST_HOLD')
        return original(actor,nr,angle,camera)
    monkeypatch.setattr(w.material,'replay',replay)
    r=w.run(*args,scopes=['s000']); assert r['states']=={'PARTIAL_OR_HOLD':1} and r['rows'][0]['views']==7
    assert r['teacher_admission'] is False


def test_partial_material_not_complete(fixture, monkeypatch):
    args,_=fixture
    monkeypatch.setattr(w.material,'replay',lambda *a: (dict(hit_count=2,replay_valid_hits=1),dict(dummy=np.ones(1))))
    r=w.run(*args,scopes=['s000']); assert r['states']=={'PARTIAL_OR_HOLD':1} and r['rows'][0]['views']==8


def test_unknown_scope(fixture):
    args,_=fixture
    with pytest.raises(ValueError,match='UNKNOWN_SCOPE'): w.run(*args,scopes=['missing'])


def test_private_worker_rejects_ci(fixture, monkeypatch):
    args,calls=fixture
    monkeypatch.setenv('GITHUB_ACTIONS','true')
    with pytest.raises(ValueError,match='PRIVATE_WORKER_ONLY'):
        w.run(*args,scopes=['s000'])
    assert not calls and not args[-1].exists()
