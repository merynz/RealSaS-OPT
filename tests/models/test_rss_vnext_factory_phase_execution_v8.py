import pytest
from tools.truth_foundry.native_factory_training_session_v8 import NativeFactoryTrainingPlanV8,_digest
from tools.truth_foundry.native_factory_phase_transition_v8 import NativePhaseGatePolicyV8,METRICS
from tools.truth_foundry.native_factory_phase_execution_v8 import (
    NativePhaseEvaluationPlanV8,evaluation_input_fields_v8,_check_split,verify_phase_execution_v8,SCHEMA)
from models.rss_vnext.native_material_training_v1 import NATIVE_STAGE


def fixture():
    gate=NativePhaseGatePolicyV8(NATIVE_STAGE,"a"*64,
        (("a","family-a","fit","body"),("b","family-b","heldout","body")),
        tuple((k,1.) for k in METRICS[NATIVE_STAGE]),(("fit","body",1.),("heldout","body",1.)))
    inputs=dict(max_replay_faces=64,max_steps_per_owner=16,probe_seed=3)
    pin=_digest(evaluation_input_fields_v8(NATIVE_STAGE,inputs))
    p=NativePhaseEvaluationPlanV8(gate,"b"*64,
        (("a","source-a","c"*64,"d"*64,pin),("b","source-b","e"*64,"f"*64,pin)))
    plan=NativeFactoryTrainingPlanV8("b"*64,"1"*64,"2"*64,"3"*64,NATIVE_STAGE,
        ("4"*64,"5"*64),phase_gate_policy_sha256=gate.digest(),
        phase_evaluation_plan_sha256=p.digest(),
        training_source_addresses=(("source-a","c"*64,"family-a"),("other","6"*64,"family-c")))
    return p,plan.identity()


def test_predeclared_split_detects_asset_alias_family_and_unused_fit():
    p,ident=fixture()
    _check_split(p,ident,1)
    with pytest.raises(ValueError,match="FIT_PREFIX_HOLD"):
        _check_split(p,dict(ident,training_source_addresses=tuple(reversed(ident["training_source_addresses"]))),1)
    for address in (("alias","e"*64,"other-family"),("alias","9"*64,"family-b"),("source-b","9"*64,"other")):
        with pytest.raises(ValueError,match="SPLIT_LEAKAGE"):
            _check_split(p,dict(ident,training_source_addresses=(ident["training_source_addresses"][0],address)),1)
    with pytest.raises(ValueError,match="CHECKPOINT_DRIFT"):
        _check_split(p,dict(ident,phase_evaluation_plan_sha256="0"*64),1)


def test_execution_handoff_requires_exact_rows_and_external_review():
    p,ident=fixture();rows=[dict(actor_id="a",measurements={},evidence_sha256="9"*64)]
    report=dict(schema=SCHEMA,plan_sha256=p.digest(),source_checkpoint_sha256="8"*64,
        checkpoint_identity_sha256=_digest(ident),evaluator_sha256=p.gate.evaluator_sha256,
        measurement_rows_sha256=_digest(rows),training_admission=False)
    execution=dict(report=report)
    kw=dict(policy=p.gate,identity=ident,rows=rows,checkpoint_sha256="8"*64)
    with pytest.raises(ValueError,match="EXTERNAL_REVIEW_HOLD"):
        verify_phase_execution_v8(execution,registry={},**kw)
    pin=_digest(report);reg={"native_phase_execution:"+pin:dict(schema=SCHEMA,report_sha256=pin,
        independent_execution_and_release_review=True,source_checkpoint_sha256="8"*64)}
    assert verify_phase_execution_v8(execution,registry=reg,**kw)==pin
    with pytest.raises(ValueError,match="REPORT_DRIFT"):
        verify_phase_execution_v8(execution,registry=reg,**dict(kw,rows=[]))


def test_live_flow_plan_pins_raw_condition_not_stale_h():
    from dataclasses import replace
    from types import SimpleNamespace
    import torch
    from models.rss_vnext.native_material_training_v1 import FLOW_STAGE
    from models.rss_vnext.material_live_iris_v8 import LiveIRISConditionV8
    from models.rss_vnext.material_record_condition_v1 import MaterialShapeProposalV1,tensor_pin_v1
    p,_=fixture()
    g=replace(p.gate,source_stage=FLOW_STAGE,thresholds=tuple((k,1.) for k in METRICS[FLOW_STAGE]))
    raw=LiveIRISConditionV8(torch.rand(1,1,4,16,16),torch.rand(1,6,4,16,16),
        torch.zeros(1,6,13),torch.zeros(1,6,3,16,16),"a"*64,"b"*64)
    proposal=MaterialShapeProposalV1(tensor_pin_v1(raw.original_rgba[:,0]),"a"*40,"b"*64,"c"*64,2,
        torch.tensor([[0,0,0]]),torch.zeros(1,32),
        torch.tensor([[0.,0.,0.],[.5,0.,0.],[0.,.5,0.]]),torch.tensor([[0,1,2]]),torch.eye(4),torch.eye(4))
    inputs=dict(live_condition=raw,proposal=proposal,observation_grid_target=SimpleNamespace(sha256=lambda:"a"*64),
        policy=SimpleNamespace(binding_fields=lambda:{"seed":3}),source_poses=torch.zeros(1,3,3),
        source_mask=torch.ones(1,3,dtype=torch.bool),probes=(),aux_min_probability=None)
    args=dict(live_iris=True,manifest=p.manifest_sha256,source_key="source-a",asset="c"*64)
    fields=evaluation_input_fields_v8(FLOW_STAGE,inputs,**args)
    other=evaluation_input_fields_v8(FLOW_STAGE,dict(inputs,live_condition=replace(raw,generated_rgba=raw.generated_rgba*.5)),**args)
    assert _digest(fields)!=_digest(other)
    assert "state" not in fields
    with pytest.raises(ValueError,match="INPUTS"):
        evaluation_input_fields_v8(FLOW_STAGE,dict(inputs,state=object()),**args)
    live=replace(p,gate=g,live_iris=True,retention_plan_sha256="7"*64)
    identity=dict(phase_evaluation_plan_sha256=live.digest(),phase_gate_policy_sha256=g.digest(),
        steps=1,training_source_addresses=(("source-a","c"*64,"family-a"),))
    with pytest.raises(ValueError,match="CHECKPOINT_DRIFT"):_check_split(live,identity,1)
    identity["condition_execution_policy"]="FRESH_IRIS_PER_FORWARD_V8"
    with pytest.raises(ValueError,match="CHECKPOINT_DRIFT"):_check_split(live,identity,1)
    identity["retention_plan_sha256"]="7"*64
    _check_split(live,identity,1)
