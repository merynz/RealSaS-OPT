import dataclasses
import pytest
import torch
from tools.truth_foundry import native_factory_phase_transition_v8 as g
from tools.truth_foundry import native_factory_training_session_v8 as s
from models.rss_vnext.native_material_training_v1 import NativeMaterialTrainerV1,NATIVE_STAGE,TOKEN_STAGE,FLOW_STAGE

def policy():
    return g.NativePhaseGatePolicyV8(NATIVE_STAGE,"e"*64,
        (("a","family1","fit","body"),("b","family2","heldout","body"),
         ("c","family3","heldout","wing"),("d","family4","heldout","wing")),
        (("free_oriented_topology_exact",1.),("free_position_rmse_anatomical",.01),
         ("hard_source_skin_tv",.05),("posed_surface_rmse_anatomical",.02)),
        (("fit","body",1.),("heldout","body",1.),("heldout","wing",.5)))

def rows():
    good=dict(free_oriented_topology_exact=1,free_position_rmse_anatomical=.001,
        hard_source_skin_tv=.01,posed_surface_rmse_anatomical=.01)
    return [dict(actor_id=a,measurements=dict(good),evidence_sha256="f"*64) for a in ("a","b","c")]

def test_missing_actor_stays_in_denominator_and_strata_cannot_hide_failure():
    p=policy();r=g.evaluate_native_phase_gate_v8(p,source_checkpoint_sha256="1"*64,manifest_sha256="a"*64,rows=rows())
    assert r["measured_gate_passed"] and r["qualified_actor_ids"]==["a","b","c"]
    wing=next(x for x in r["coverage"] if x["stratum"]=="wing")
    assert (wing["total"],wing["passed"],wing["unmeasured"])==(2,1,1)
    assert not r["training_admission"]
    bad=rows();bad[-1]["measurements"]["free_oriented_topology_exact"]=0
    assert not g.evaluate_native_phase_gate_v8(p,source_checkpoint_sha256="1"*64,manifest_sha256="a"*64,rows=bad)["measured_gate_passed"]
    with pytest.raises(ValueError,match="SPLIT_LEAKAGE"):
        dataclasses.replace(p,actors=(p.actors[0],("b","family1","heldout","body"),*p.actors[2:])).digest()

def make(stage,plan,monkeypatch):
    m=torch.nn.Module();m.tessa=torch.nn.Module();m.tessa.material_domain=torch.nn.Linear(1,1)
    m.axis=torch.nn.Module();m.axis.skin_embedding=torch.nn.Linear(1,1)
    m.axis.skin_code_head=torch.nn.Linear(1,1)
    m.mira=torch.nn.Module();m.mira.codec=torch.nn.Linear(1,1)
    if stage==TOKEN_STAGE:
        for n,p in m.named_parameters():p.requires_grad_(n.startswith("axis."))
    def objective(**kwargs):
        loss=sum(p.square().sum() for p in m.parameters() if p.requires_grad)
        return dict(loss=loss,terms={"skin":loss})
    for n in ("native_material_objective_v1","material_token_objective_v1","material_flow_objective_v1",
              "material_observation_pose_objective_v1","material_edit_training_objective_v1"):setattr(m,n,objective)
    t=NativeMaterialTrainerV1(m,torch.optim.AdamW(p for p in m.parameters() if p.requires_grad),stage)
    monkeypatch.setattr(s,"train_factory_objective_v8",lambda *,trainer,**kw:(trainer.train_step(),{}))
    return s.NativeFactoryTrainingSessionV8(t,plan)

def test_weights_only_phase_transition_is_reviewed_and_not_epoch_based(tmp_path,monkeypatch):
    p=policy()
    plan=s.NativeFactoryTrainingPlanV8("a"*64,"b"*64,"c"*64,"d"*64,NATIVE_STAGE,
        ("1"*64,"2"*64),phase_gate_policy_sha256=p.digest())
    source=make(NATIVE_STAGE,plan,monkeypatch)
    source.step(candidate={},registry={});assert source.cursor==1
    path=tmp_path/"phase.pt";pin=source.save(path)
    next_plan=dataclasses.replace(plan,stage=TOKEN_STAGE,parent_checkpoint_sha256=pin,phase_gate_policy_sha256=None)
    target=make(TOKEN_STAGE,next_plan,monkeypatch);before=[v.detach().clone() for v in target.trainer.model.parameters()]
    args=dict(policy=p,rows=rows(),expected_sha256=pin)
    with pytest.raises(ValueError,match="INDEPENDENT_REVIEW_HOLD"):
        g.load_native_phase_weights_v8(target,path,registry={},**args)
    assert all(torch.equal(a,b) for a,b in zip(before,target.trainer.model.parameters()))
    report=g.evaluate_native_phase_gate_v8(p,source_checkpoint_sha256=pin,manifest_sha256="a"*64,rows=rows())
    key=g._digest(report);reg={"native_phase_gate:"+key:dict(schema=g.SCHEMA,report_sha256=key,
        source_checkpoint_sha256=pin,evaluator_sha256=p.evaluator_sha256,independent_evaluation_review=True,
        source_training_split_verified=True)}
    rng=torch.get_rng_state().clone()
    got=g.load_native_phase_weights_v8(target,path,registry=reg,**args)
    assert got["source_global_step"]==1 and target.cursor==0 and not target.trainer.optimizer.state
    assert not got["training_admission"] and torch.equal(torch.get_rng_state(),rng)
    assert all(torch.equal(a,b) for a,b in zip(source.trainer.model.parameters(),target.trainer.model.parameters()))
    assert target.trainer.model.tessa.material_domain.weight.requires_grad is False
    assert source.trainer.optimizer.state
