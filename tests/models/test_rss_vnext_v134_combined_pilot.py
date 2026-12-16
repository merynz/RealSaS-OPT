"""Candidate execution-plan regression, not real source or fit admission."""
from copy import deepcopy
from dataclasses import asdict,replace
from types import SimpleNamespace
import pytest
import torch
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from tools.truth_foundry import native_projected_train_pilot_v1 as pilot

# Source config identity independently retained in the actual V65.5 plan.
SOURCE_CONFIG="58ba1a984b61783fc1e504187264435bbb937220b7853f228625b2c1e31c9926"

@pytest.fixture
def sealed_source(monkeypatch):
    cfg=make_busted_native_capacity_config_v8()
    assert pilot._historical_pilot_config_matches_v1(cfg,SOURCE_CONFIG)
    actors={str(i):dict(actor=str(i),pilot_use="NATIVE_AE_FIT_ONLY",
        source_purpose=dict(split="VAL",source_asset_sha256=f"{i:064x}"),
        fit_count=2,holdout_count=1) for i in range(16)}
    p=dict(schema="BUSTED.NativeProjectedTrainPilotPlan.v1",purpose="NATIVE_AE_EXPERIMENT_ONLY",
        source_receipts_immutable=True,production_training_admission=False,independent_actor_validation=False,
        cohort={a:digest_json(row) for a,row in actors.items()},selected=list(actors),rounds=256,
        schedule_policy="FIRST_ROUND_PINNED_THEN_SHA256_ACTOR_ORDER_V1",
        sampling_policy="PER_ACTOR_CYCLIC_WINDOW_SEED_V1",execution_mode="compact",precision="FP32",
        pointer_policy="V65_HYBRID_256_UNIQUE_PAIR_MULTIPLICITY_V1",pointer_multiplicity_weight=1.,
        initial_run_target_round=32,config_sha256=SOURCE_CONFIG,
        optimizer=dict(name="AdamW",lr=1e-4,betas=[.9,.999],eps=1e-8,
            weight_decay=.01,foreach=False,fused=False,max_grad_norm=None))
    pin=digest_json(p)
    monkeypatch.setattr(pilot,"PLAN_SHA256",pin)
    return dict(plan=p,plan_sha256=pin,actors=actors)


def test_separate_plan_pins_exact_execution_profile_and_source(sealed_source):
    cfg=make_busted_native_capacity_config_v8(native_dual_skin=True)
    original=deepcopy(sealed_source)
    plan,pin=pilot.propose_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
        selected=["1","3"],rounds=4,axis3_review_pins={"1":None,"3":None})
    assert sealed_source==original and pin!=sealed_source["plan_sha256"]
    old=pilot.validate_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
        plan=plan,expected_plan_sha256=pin)
    assert old==make_busted_native_capacity_config_v8()
    for k,v in (("production_training_admission",True),("rounds",0),
                ("pointer_policy","V65_HYBRID_256_UNIQUE_PAIR_MULTIPLICITY_V1"),
                ("selected",["1","1"]),("source_config_sha256","a"*64)):
        bad={**plan,k:v}
        with pytest.raises(ValueError,match="V134_"):
            pilot.validate_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
                plan=bad,expected_plan_sha256=digest_json(bad))
    with pytest.raises(ValueError,match="V134_PLAN_PIN"):
        pilot.validate_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
            plan={**plan,"rounds":8},expected_plan_sha256=pin)
    with pytest.raises(ValueError,match="V134_CONFIG_PIN"):
        pilot.validate_native_combined_pilot_plan_v134(old,source_manifest=sealed_source,
            plan=plan,expected_plan_sha256=pin)
    with pytest.raises(ValueError,match="PLAN_PIN"):
        pilot.validate_native_projected_pilot_manifest_v1(sealed_source,expected_plan_sha256=pin)
    bad=deepcopy(plan);bad["optimizer"]["head_lr"]=.1
    with pytest.raises(ValueError,match="V134_OPTIMIZER_PIN"):
        pilot.validate_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
            plan=bad,expected_plan_sha256=digest_json(bad))


def test_structural_review_required_per_selected_actor(sealed_source):
    cfg=make_busted_native_capacity_config_v8(native_dual_skin=True,
        native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
    with pytest.raises(ValueError,match="V134_AXIS3_REVIEW_PIN"):
        pilot.propose_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
            selected=["1"],rounds=1,axis3_review_pins={"1":None})
    plan,pin=pilot.propose_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
        selected=["1"],rounds=1,axis3_review_pins={"1":"a"*64})
    assert plan["axis3_review_pins"]["1"]=="a"*64
    # This only verifies the declaration; the session still must replay the
    # actual ledger and compare the returned review digest before registration.
    assert pin==digest_json(plan)


def test_v77_fp64_source_targets_enter_existing_fp32_readout_chart():
    from torch import nn
    from models.rss_vnext.experts.axis.native_readout_learning_v77 import native_readout_inputs_v77
    m=nn.Module()
    m.axis=nn.Module();m.axis.native_local_trs_head=nn.Linear(4,12);m.axis.native_origin_head=nn.Linear(4,3)
    m.tessa=nn.Module();m.tessa.material_domain=nn.Module()
    m.tessa.material_domain.record_bind_relation=nn.Module()
    m.tessa.material_domain.record_bind_relation.joint=nn.Linear(4,15)
    h=torch.randn(2,4);p=torch.randn(2,3);b=torch.randn(2,15,dtype=torch.float64)
    pose=dict(translation=torch.randn(2,3,dtype=torch.float64),
        rotation6d=torch.randn(2,6,dtype=torch.float64),logscale=torch.randn(2,3,dtype=torch.float64),
        output_origin_offset=torch.randn(3,dtype=torch.float64))
    inputs=native_readout_inputs_v77(m,h,h,p,pose,b)
    assert all(x.dtype==y.dtype==torch.float32 for x,y in inputs)
    torch.testing.assert_close(inputs[2][1][:,:3],b.float()[:,:3]-p)
    torch.testing.assert_close(inputs[1][1],pose["output_origin_offset"].float()[None])
    bad={**pose,"translation":torch.ones(2,3,dtype=torch.int64)}
    with pytest.raises(ValueError,match="V77_DIRECT_SOURCE_DOMAIN"):
        native_readout_inputs_v77(m,h,h,p,bad,b)


def test_combined_registration_uses_historical_config_and_pinned_structure(sealed_source,monkeypatch):
    cfg=make_busted_native_capacity_config_v8(native_dual_skin=True,
        native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_STRUCTURE_V1")
    plan,pin=pilot.propose_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
        selected=["1"],rounds=1,axis3_review_pins={"1":"a"*64})
    # Isolate registration dispatch. Source/runtime and structural math are
    # deliberately stubs here; real evidence cannot be minted by this test.
    session=pilot.NativeProjectedPilotSessionV1.__new__(pilot.NativeProjectedPilotSessionV1)
    session.combined=True;session.plan=plan;session.pin=pin;session.manifest=sealed_source
    session.source_config=make_busted_native_capacity_config_v8()
    session.trainer=SimpleNamespace(model=SimpleNamespace(cfg=cfg))
    session.cursor=0;session._bound_actors={}
    session._check=lambda:None
    inv={"profile":"source"}
    def verify(source_config,**kw):
        assert source_config==session.source_config and kw["expected_plan_sha256"]==pilot.PLAN_SHA256
        assert kw["axis3_review"] is None and kw["source_invocation"] is inv
        return dict(sequence=SimpleNamespace(validate=lambda axis_cfg:None),binding_sha256="source"),{"passed":True}
    monkeypatch.setattr(pilot,"verify_native_projected_pilot_actor_v1",verify)
    from tools.truth_foundry import native_factory_objective_v8 as factory
    monkeypatch.setattr(factory,"prepare_factory_axis3_review_candidate_v8",
        lambda **kw:dict(review_sha256=kw["ledger_bytes"].decode()))
    with pytest.raises(ValueError,match="V134_AXIS3_REVIEW_REQUIRED"):
        session.register_actor(actor="1",source_invocation=inv)
    with pytest.raises(ValueError,match="V134_AXIS3_REVIEW_DRIFT"):
        session.register_actor(actor="1",source_invocation=inv,axis3_review={"ledger_bytes":b"b"*64})
    assert not session._bound_actors
    audit=session.register_actor(actor="1",source_invocation=inv,axis3_review={"ledger_bytes":b"a"*64})
    assert audit["passed"] and session._bound_actors["1"][1]["axis3_review_candidate"]["review_sha256"]=="a"*64
    assert session.checkpoint_schema=="BUSTED.NativeProjectedCombinedPilotCheckpoint.v1"


def test_v81_plan_is_explicit_and_only_graph_first(sealed_source):
    from models.rss_vnext.experts.axis.native_post_graph_role_v81 import POLICY_V81
    cfg=make_busted_native_capacity_config_v8(native_dual_skin=True,
        native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_V1")
    kw=dict(source_manifest=sealed_source,selected=["1"],rounds=1,axis3_review_pins={"1":None})
    old,old_pin=pilot.propose_native_combined_pilot_plan_v134(cfg,**kw)
    plan,pin=pilot.propose_native_combined_pilot_plan_v134(cfg,**kw,post_graph_role_v81=True)
    assert pin!=old_pin and plan["optimizer"]["post_graph_role_policy"]==POLICY_V81
    assert "post_graph_role_policy" not in old["optimizer"]
    invalid=deepcopy(plan);invalid["optimizer"]["role_logit_target"]=3.
    with pytest.raises(ValueError,match="V134_OPTIMIZER_PIN"):
        pilot.validate_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
            plan=invalid,expected_plan_sha256=digest_json(invalid))
    with pytest.raises(ValueError,match="V134_OPTIMIZER_PIN"):
        pilot.propose_native_combined_pilot_plan_v134(make_busted_native_capacity_config_v8(
            native_dual_skin=True),**kw,post_graph_role_v81=True)


def test_v94_margin_plan_is_explicit_and_graph_first_only(sealed_source):
    cfg=make_busted_native_capacity_config_v8(native_graph_readout_policy="FACTORIZED_NATIVE_GRAPH_V1",
        native_dual_skin=True)
    kw=dict(source_manifest=sealed_source,selected=["1"],rounds=2,axis3_review_pins={"1":None})
    old,oldpin=pilot.propose_native_combined_pilot_plan_v134(cfg,**kw)
    new,pin=pilot.propose_native_combined_pilot_plan_v134(cfg,parent_margin_v94=True,**kw)
    assert pin!=oldpin and {k:v for k,v in new.items() if k!="parent_margin_policy"}==old
    pilot.validate_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,plan=new,
        expected_plan_sha256=pin)
    bad={**new,"parent_margin_policy":"UNKNOWN"}
    with pytest.raises(ValueError,match="V134_PARENT_MARGIN_POLICY"):
        pilot.validate_native_combined_pilot_plan_v134(cfg,source_manifest=sealed_source,
            plan=bad,expected_plan_sha256=digest_json(bad))
    causal=make_busted_native_capacity_config_v8(native_dual_skin=True)
    with pytest.raises(ValueError,match="V134_PARENT_MARGIN_POLICY"):
        pilot.propose_native_combined_pilot_plan_v134(causal,parent_margin_v94=True,**kw)
