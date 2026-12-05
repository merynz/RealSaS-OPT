import dataclasses
import pytest
import torch
from models.rss_vnext.native_material_training_v1 import NativeMaterialTrainerV1,NATIVE_STAGE
from tools.truth_foundry import native_factory_training_session_v8 as s

def make():
    m=torch.nn.Module()
    m.tessa=torch.nn.Module();m.tessa.material_domain=torch.nn.Linear(2,2)
    m.axis=torch.nn.Linear(2,2);m.mira=torch.nn.Module();m.mira.codec=torch.nn.Linear(2,2)
    m.iris=torch.nn.Linear(2,2);m.iris.requires_grad_(False)
    def objective(x,skip=False):
        y=m.axis(m.tessa.material_domain(x))
        if not skip:y=m.mira.codec(y)
        loss=y.square().mean()
        return dict(loss=loss,terms={"skin":loss})
    for n in ("native_material_objective_v1","material_token_objective_v1","material_flow_objective_v1",
              "material_observation_pose_objective_v1","material_edit_training_objective_v1"):setattr(m,n,objective)
    return NativeMaterialTrainerV1(m,torch.optim.AdamW(p for p in m.parameters() if p.requires_grad),NATIVE_STAGE)

def calls(xs):
    return ((dict(x=x),lambda r:None) for x in xs)

def test_ragged_equals_mean_of_actor_losses_not_vertex_mean():
    torch.manual_seed(7)
    a=make();b=make();b.model.load_state_dict(a.model.state_dict())
    xs=[torch.rand(3,2),torch.rand(57,2)*2.]
    expected=sum(b.model.native_material_objective_v1(x=x)["loss"] for x in xs)/len(xs)
    expected.backward()
    reference_grad=[p.grad.clone() for p in b.model.parameters() if p.requires_grad]
    b.optimizer.step()
    result=a.train_ragged_step(calls(xs),actor_count=2)
    assert result["loss"]==pytest.approx(float(expected))
    assert result["optimizer_step_receipt"]["actor_count"]==2 and a.global_step==1
    for p,q in zip((p for p in a.model.parameters() if p.requires_grad),reference_grad):
        torch.testing.assert_close(p.grad,q,rtol=1e-5,atol=1e-7)
    for p,q in zip(a.model.parameters(),b.model.parameters()):
        torch.testing.assert_close(p,q,rtol=1e-5,atol=1e-7)

def test_second_actor_disconnected_cannot_hide_behind_first_gradients():
    a=make();before=[p.detach().clone() for p in a.model.parameters()]
    inv=[(dict(x=torch.ones(2,2)),lambda r:None),(dict(x=torch.ones(7,2),skip=True),lambda r:None)]
    with pytest.raises(RuntimeError,match="GRADIENT_GATE"):a.train_ragged_step(inv,actor_count=2)
    assert not a.optimizer.state and a.global_step==0
    assert all(torch.equal(p,v) and p.grad is None for p,v in zip(a.model.parameters(),before))
    with pytest.raises(ValueError,match="COUNT_DRIFT"):
        a.train_ragged_step(calls([torch.ones(2,2)]),actor_count=2)
    assert a.global_step==0 and not a.optimizer.state

def test_ragged_session_resume_and_short_tail(tmp_path,monkeypatch):
    def dispatch(*,trainer,actors,expected_profile_sha256s,**kw):
        assert len(actors)==len(expected_profile_sha256s)
        return trainer.train_ragged_step(calls(actors),actor_count=len(actors)),{}
    monkeypatch.setattr(s,"train_factory_ragged_step_v8",dispatch)
    plan=s.NativeFactoryTrainingPlanV8("a"*64,"b"*64,"c"*64,"d"*64,NATIVE_STAGE,
        ("1"*64,"2"*64,"3"*64),actors_per_step=2)
    a=s.NativeFactoryTrainingSessionV8(make(),plan)
    a.step_batch([torch.ones(3,2),torch.ones(9,2)])
    assert a.cursor==2 and a.trainer.global_step==1
    path=tmp_path/"ragged.pt";pin=a.save(path)
    b=s.NativeFactoryTrainingSessionV8(make(),plan)
    assert b.restore(path,expected_sha256=pin)==2
    assert b.trainer.global_step==1
    x=torch.ones(19,2)
    a.step_batch([x]);r,_=b.step_batch([x])
    assert r["optimizer_step_receipt"]["actor_count"]==1
    assert b.cursor==3 and b.trainer.global_step==2
    assert all(torch.equal(p,q) for p,q in zip(a.trainer.model.parameters(),b.trainer.model.parameters()))
    with pytest.raises(ValueError,match="EXHAUSTED"):b.step_batch([x])
    other=s.NativeFactoryTrainingSessionV8(make(),dataclasses.replace(plan,actors_per_step=1))
    with pytest.raises(ValueError,match="IDENTITY_DRIFT"):other.restore(path,expected_sha256=pin)
