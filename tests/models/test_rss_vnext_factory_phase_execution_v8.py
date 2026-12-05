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
