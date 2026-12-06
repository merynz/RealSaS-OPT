from types import SimpleNamespace
import pytest
import torch
from tools.truth_foundry import native_factory_stageab_session_v8 as s
from tests.models.test_rss_vnext_factory_stageab_objective_v8 import scheduler


def setup(monkeypatch):
    t=object.__new__(s.NativeStageAOptimizerV1)
    model=torch.nn.Linear(2,2)
    model.task_modules=lambda:(("reference",model),)
    t.model=model;t.optimizer=torch.optim.AdamW(model.parameters())
    t.step=0;t.scheduler=scheduler();t.curriculum=SimpleNamespace(total_steps=2)
    t.dataset_manifest_sha256="a"*64;t.objective_policy_sha256="b"*64
    t.pretrained_source_sha256="c"*64
    row=dict(split="TRAIN",dataset_manifest_sha256="a"*64,source_asset_sha256="d"*64,
        canonical_pose_program_sha256="e"*64,stage_a_pretrained_graph_sha256="c"*64)
    t.trusted_source_registry={"actor:A":row}
    t.source_registry_sha256=s.digest_json(t.trusted_source_registry)
    source=s.ReferenceTrainingSourceV8("actor:A","d"*64,"family","e"*64,s.digest_json(row))
    plan=s.ReferenceTrainingPlanV8("STAGE_A","a"*64,s._task_pin(model.task_modules()),"b"*64,
        t.source_registry_sha256,s.scheduler_identity_v1(t.scheduler),"c"*64,1,(source,source))
    pin=s.digest_json(plan.identity())
    registry={"factory_reference_training_plan:"+pin:dict(schema=s.SCHEMA,plan_sha256=pin,
        dataset_manifest_sha256="a"*64,independent_source_schedule_review=True,
        initial_task_and_optimizer_reviewed=True),
        "actor:A:phase_source_split":dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",
            dataset_manifest_sha256="a"*64,source_qualification_key="actor:A",source_asset_sha256="d"*64,
            source_family_id="family",split="fit",independent_source_family_review=True)}
    calls=[]
    monkeypatch.setattr(s,"bind_factory_reference_batches_v1",lambda **kw:calls.append("bind"))
    def step(batch):
        calls.append("step");t.optimizer.zero_grad();loss=model(torch.ones(1,2)).square().mean()
        loss.backward();t.optimizer.step();t.step+=1
        return loss.detach()
    t.train_step=step
    return t,plan,registry,calls


def test_stationary_schedule_not_mutating_task_review(monkeypatch):
    t,p,r,c=setup(monkeypatch)
    with pytest.raises(ValueError,match="EXTERNAL_PLAN_HOLD"):
        s.ReferenceTrainingSessionV8(t,p,review_registry={})
    a=s.ReferenceTrainingSessionV8(t,p,review_registry=r)
    batch=SimpleNamespace(source_render_qualification_key="actor:A")
    for i in range(2):
        _,report=a.step(((batch,None),))
        assert report["cursor"]==i+1
    assert c==["bind","step","bind","step"] and t.step==2
    with pytest.raises(ValueError,match="GROUP_DOMAIN"):a.step(((batch,None),))


def test_source_mutation_fails_before_optimizer_and_invalidates_session(monkeypatch):
    t,p,r,c=setup(monkeypatch);a=s.ReferenceTrainingSessionV8(t,p,review_registry=r)
    t.trusted_source_registry["actor:A"]["split"]="VAL"
    batch=SimpleNamespace(source_render_qualification_key="actor:A")
    with pytest.raises(ValueError,match="SOURCE_ROW_DRIFT"):a.step(((batch,None),))
    assert not c and t.step==0
    with pytest.raises(ValueError,match="SESSION_DRIFT"):a.step(((batch,None),))


def test_prefit_pin_is_checked_before_first_optimizer_step(monkeypatch):
    from dataclasses import replace
    from tests.models.test_rss_vnext_reference_gate_v8 import strict_ab_fixture
    from tools.truth_foundry.native_factory_reference_gate_v8 import PREFIT
    t,p,r,c=setup(monkeypatch)
    _,_,_,pre,_=strict_ab_fixture()
    sha=s.digest_json(pre);p=replace(p,reference_gate_prefit_sha256=sha)
    pin=s.digest_json(p.identity())
    r["factory_reference_training_plan:"+pin]=dict(schema=s.SCHEMA,plan_sha256=pin,
        dataset_manifest_sha256=p.manifest_sha256,independent_source_schedule_review=True,
        initial_task_and_optimizer_reviewed=True)
    with pytest.raises(ValueError,match="PREFIT_PLAN_HOLD"):
        s.ReferenceTrainingSessionV8(t,p,review_registry=r)
    r["factory_reference_prefit:"+sha]=pre
    r["factory_reference_prefit:"+sha+":review"]=dict(schema=PREFIT,plan_sha256=sha,
        dataset_manifest_sha256=p.manifest_sha256,independent_heldout_schedule_and_threshold_review_before_fit=True)
    for row in pre["rows"]:
        r[row["source_key"]+":phase_source_split"]=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",
            dataset_manifest_sha256=p.manifest_sha256,source_qualification_key=row["source_key"],
            source_asset_sha256=row["source_asset_sha256"],source_family_id=row["source_family_id"],
            split="heldout",independent_source_family_review=True)
    session=s.ReferenceTrainingSessionV8(t,p,review_registry=r)
    assert session.plan.reference_gate_prefit_sha256==sha
    assert not c and t.step==0
