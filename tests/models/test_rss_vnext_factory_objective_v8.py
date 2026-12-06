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


def test_flow_invocation_seed_is_bound_and_local(monkeypatch):
    from models.rss_vnext.contracts import RSSvNextSceneState
    model,calls=fixture(monkeypatch)
    state=object.__new__(RSSvNextSceneState)
    state.observed_rgba=torch.zeros(1,1,4,8,8)
    state.camera_features=None
    state.generated_view_count=6
    state.scene_triplanes=torch.zeros(1,3,1,2,2)
    flow=dict(schema="flow fixture")
    proposal=dict(schema="proposal fixture")
    monkeypatch.setattr(owner,"material_flow_fields_v1",lambda *a,**kw:flow)
    monkeypatch.setattr(owner,"record_proposal_binding_fields_v1",lambda *a,**kw:proposal)
    registry={"actor:material_flow":flow,"actor:record_proposal":dict(**proposal,
        upstream_execution_qualified=True,dataset_manifest_sha256="a"*64,source_qualification_key="actor")}
    kw=dict(model=model,candidate={"candidate_sha256":"b"*64},manifest="a"*64,
        registry=registry,stage=owner.FLOW_STAGE)
    inputs=dict(state=state,proposal=object(),observation_grid_target=object(),seed=7)
    before=torch.random.get_rng_state().clone()
    a,p=owner.bind_factory_objective_v8(**kw,inputs=inputs)
    b,q=owner.bind_factory_objective_v8(**kw,inputs=inputs)
    assert p==q and p["stage_policy"]["seed"]==7
    assert torch.equal(torch.rand(8,generator=a["generator"]),torch.rand(8,generator=b["generator"]))
    assert torch.equal(before,torch.random.get_rng_state())
    _,other=owner.bind_factory_objective_v8(**kw,inputs={**inputs,"seed":8})
    assert digest_json(other)!=digest_json(p)
    with pytest.raises(ValueError,match="FLOW_SEED_REQUIRED"):
        owner.bind_factory_objective_v8(**kw,inputs={**inputs,"seed":True})


def test_factory_optimizer_uses_same_reviewed_forward_and_fails_before_step(monkeypatch):
    # Real CPU parameters, backward, AdamW; not a real actor/model fit.
    fake,calls=fixture(monkeypatch)
    net=torch.nn.Module()
    net.cfg=fake.cfg
    net.tessa=torch.nn.Module();net.tessa.material_domain=torch.nn.Linear(1,1,bias=False)
    net.axis=torch.nn.Linear(1,1,bias=False)
    net.mira=torch.nn.Module();net.mira.codec=torch.nn.Linear(1,1,bias=False)
    net.iris=torch.nn.Linear(1,1,bias=False);net.iris.requires_grad_(False)
    active=[p for p in net.parameters() if p.requires_grad]
    with torch.no_grad():
        for p in active:p.fill_(2.)
    mode=["skin"]
    def objective(**kwargs):
        calls.append(kwargs)
        loss=sum(p.square().sum() for p in active)
        if mode[0]=="nonfinite":loss=loss*float("nan")
        return dict(loss=loss,terms={mode[0]:loss})
    for name in owner.OBJECTIVES.values():setattr(net,name,objective)
    opt=torch.optim.AdamW(active,lr=.01)
    trainer=native.NativeMaterialTrainerV1(net,opt,owner.NATIVE_STAGE)
    registry={}
    kw=dict(candidate={"candidate_sha256":"b"*64},manifest="a"*64,
        registry=registry,stage=owner.NATIVE_STAGE)
    _,profile=owner.bind_factory_objective_v8(model=net,**kw)
    before=[p.detach().clone() for p in net.parameters()]
    with pytest.raises(ValueError,match="EXTERNAL_PROFILE_HOLD"):
        owner.train_factory_objective_v8(trainer=trainer,**kw)
    assert not calls and not opt.state and trainer.global_step==0
    registry["actor:factory_objective:"+owner.NATIVE_STAGE]=dict(schema=owner.SCHEMA,
        profile_sha256=digest_json(profile),dataset_manifest_sha256="a"*64,independent_objective_input_review=True)
    mode[0]="face"
    with pytest.raises(ValueError,match="EXPECTED_TERM_MISSING"):
        owner.train_factory_objective_v8(trainer=trainer,**kw)
    mode[0]="nonfinite"
    with pytest.raises(ValueError,match="FINITE_LOSS_REQUIRED"):
        owner.train_factory_objective_v8(trainer=trainer,**kw)
    assert all(torch.equal(p,v) for p,v in zip(net.parameters(),before))
    assert not opt.state and trainer.global_step==0
    mode[0]="skin"
    _,report=owner.train_factory_objective_v8(trainer=trainer,max_grad_norm=.5,**kw)
    assert len(calls)==3 and report["actual_terms"]==["skin"]
    assert report["optimizer_step_executed"] and not report["training_admission"]
    step=report["optimizer_step_receipt"]
    assert step["global_step"]==1 and step["preclip_global_norm"]==pytest.approx(4*3**.5)
    assert step["gradient_tensor_count"]==3 and step["connected_zero_tensor_count"]==0
    assert step["disconnected_tensor_count"]==0 and step["max_grad_norm"]==.5
    assert all(not torch.equal(p,v) for p,v in zip(active,before[:3]))
    assert torch.equal(net.iris.weight,before[3]) and net.iris.weight.grad is None
    assert len(opt.state)==3
    opt.param_groups[0]["params"].reverse()
    with pytest.raises(ValueError,match="OPTIMIZER_BINDING_DRIFT"):
        owner.train_factory_objective_v8(trainer=trainer,**kw)
    assert trainer.global_step==1 and len(calls)==3
