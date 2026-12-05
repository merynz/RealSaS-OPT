"""Real CPU AdamW/resume against small deterministic F16-shaped fixtures."""
import dataclasses
import pytest
import torch
from tools.truth_foundry import native_factory_training_session_v8 as s
from models.rss_vnext.native_material_training_v1 import NativeMaterialTrainerV1,NATIVE_STAGE,FLOW_STAGE

def make(monkeypatch,plan=None):
    model=torch.nn.Module()
    model.tessa=torch.nn.Module();model.tessa.material_domain=torch.nn.Linear(2,2)
    model.axis=torch.nn.Linear(2,2);model.mira=torch.nn.Module();model.mira.codec=torch.nn.Linear(2,2)
    model.iris=torch.nn.Linear(2,2);model.iris.requires_grad_(False)
    def objective(**kw):
        x=torch.rand(2,2)
        y=model.mira.codec(model.axis(model.tessa.material_domain(x)))
        loss=y.square().mean()
        return dict(loss=loss,terms={"skin":loss})
    for name in ("native_material_objective_v1","material_token_objective_v1",
                 "material_flow_objective_v1","material_observation_pose_objective_v1",
                 "material_edit_training_objective_v1"):setattr(model,name,objective)
    t=NativeMaterialTrainerV1(model,torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),lr=.001),NATIVE_STAGE)
    def train(*,trainer,candidate,expected_profile_sha256,max_grad_norm,**kw):
        if candidate!=expected_profile_sha256:raise ValueError("SCHEDULE_PROFILE_DRIFT")
        r=trainer.train_step(max_grad_norm=max_grad_norm)
        return r,{"profile_sha256":candidate}
    monkeypatch.setattr(s,"train_factory_objective_v8",train)
    if plan is None:
        plan=s.NativeFactoryTrainingPlanV8("a"*64,"b"*64,"c"*64,"d"*64,NATIVE_STAGE,("1"*64,"2"*64,"3"*64),1.)
    return s.NativeFactoryTrainingSessionV8(t,plan)

def test_interrupted_resume_matches_uninterrupted_cpu_step_and_rng(monkeypatch,tmp_path):
    torch.manual_seed(45)
    a=make(monkeypatch)
    a.step(candidate="1"*64,registry={})
    file=tmp_path/"resume.pt";pin=a.save(file)
    expected,_=a.step(candidate="2"*64,registry={})
    expected_rng=torch.get_rng_state().clone()
    b=make(monkeypatch)
    assert b.restore(file,expected_sha256=pin)==1
    actual,report=b.step(candidate="2"*64,registry={})
    assert report["schedule_cursor"]==2
    assert torch.equal(expected["loss"],actual["loss"])
    assert torch.equal(expected_rng,torch.get_rng_state())
    assert all(torch.equal(x,y) for x,y in zip(a.trainer.model.state_dict().values(),b.trainer.model.state_dict().values()))
    for x,y in zip(a.trainer.optimizer.state.values(),b.trainer.optimizer.state.values()):
        assert all(torch.equal(x[k],y[k]) for k in x)
    b.step(candidate="3"*64,registry={})
    with pytest.raises(ValueError,match="EXHAUSTED"):b.step(candidate="3"*64,registry={})

def test_profile_drift_and_checkpoint_identity_fail_closed(monkeypatch,tmp_path):
    a=make(monkeypatch)
    a.step(candidate="1"*64,registry={})
    path=tmp_path/"resume.pt";pin=a.save(path)
    b=make(monkeypatch,dataclasses.replace(a.plan,profile_sha256s=("1"*64,"3"*64,"2"*64)))
    before=[p.detach().clone() for p in b.trainer.model.parameters()]
    with pytest.raises(ValueError,match="IDENTITY_DRIFT"):b.restore(path,expected_sha256=pin)
    assert all(torch.equal(p,x) for p,x in zip(b.trainer.model.parameters(),before))
    with pytest.raises(ValueError,match="FILE_OR_DESTINATION"):b.restore(path,expected_sha256="0"*64)
    c=make(monkeypatch);c.restore(path,expected_sha256=pin)
    with pytest.raises(ValueError,match="SCHEDULE_PROFILE_DRIFT"):c.step(candidate="1"*64,registry={})
    assert c.cursor==1
    with pytest.raises(ValueError,match="SESSION_DRIFT"):c.step(candidate="2"*64,registry={})
    with pytest.raises(ValueError,match="FRESH_SESSION_REQUIRED"):
        s.NativeFactoryTrainingSessionV8(b.trainer,dataclasses.replace(a.plan,stage=FLOW_STAGE))
