import copy
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry.native_factory_reference_gate_v8 import (
    PLAN,REPORT,MEASUREMENT,reference_gate_report_v8,reference_gate_key_v8,require_reference_gate_v8)

MAN="a"*64

def pin(x):
    return digest_json(x)

def measured(body):
    return dict(body,measurement_sha256=pin(body))

def fixture():
    exports={s:dict(plan_sha256=pin(s),task_checkpoint_sha256=pin(s+"ckpt"),
        dataset_manifest_sha256=MAN) for s in ("STAGE_A","STAGE_B")}
    plan=dict(schema=PLAN,kind="AB",dataset_manifest_sha256=MAN,evaluator_sha256=pin("code"),
        fit_plan_sha256={s:v["plan_sha256"] for s,v in exports.items()},
        thresholds={"A":dict(foreground_rgb_white_rmse=.2,alpha_rmse=.2,silhouette_iou=.8),
            "B":dict(foreground_rgb_rmse=.2,foreground_encoded_normal_angle_deg=20),
            "AB":dict(foreground_rgb_rmse=.3,foreground_encoded_normal_angle_deg=30)},
        rows=[],coverage={"wing":1.})
    ms=[]
    for actor in ("a","b"):
        common=dict(source_asset_sha256=pin(actor),source_family_id=actor,canonical_pose_program_sha256=pin(actor+"pose"))
        def row(profile,key,level,seed):
            r=dict(**common,profile=profile,source_key=key,source_receipt_sha256=pin(key),
                level=level,seed=seed,stratum="wing")
            plan["rows"].append(r);return r
        def body(r,stage):
            return dict({k:v for k,v in r.items() if k not in ("profile","stratum")},
                schema=MEASUREMENT,stage=stage,checkpoint_sha256=exports[stage]["task_checkpoint_sha256"],
                fit_plan_sha256=exports[stage]["plan_sha256"],dataset_manifest_sha256=MAN,
                optimizer_executed=False,training_admission=False,product_release_qualified=False,
                prediction_sha256=[pin(r["source_key"]+"output")])
        a=measured(dict(body(row("A",actor+"A",None,1),"STAGE_A"),
            measurements=dict(source_foreground_pixels=10,foreground_rgb_white_rmse=.1,alpha_rmse=.1,silhouette_iou=.9)))
        ms.append(a)
        for level in (0,1):
            for profile in ("B","AB"):
                m=body(row(profile,actor+"B"+str(level),level,2),"STAGE_B")
                m["conditioning_profile"]="CASCADE_B_GENERATED_A_FRONT" if profile=="AB" else "ISOLATED_B_QUALIFIED_CANONICAL_FRONT_NOT_A_GENERATION"
                m["measurements"]=[dict(view_index=i,valid_pixels=10,foreground_pixels=5,
                    foreground_rgb_rmse=.1,foreground_encoded_normal_angle_deg=10) for i in range(6)]
                if profile=="AB":m.update(sampler_executed=True,stage_a_measurement_sha256=a["measurement_sha256"],
                    stage_a_checkpoint_sha256=a["checkpoint_sha256"],stage_a_seed=a["seed"],
                    generated_canonical_rgba_sha256=a["prediction_sha256"][0])
                ms.append(measured(m))
    return plan,exports,ms

def report(p,e,m):
    return reference_gate_report_v8("AB",MAN,plan=p,exports=e,measurements=m)

def test_gate_missing_or_failed_view_keeps_actor_denominator():
    p,e,m=fixture()
    assert report(p,e,m)["passed"]
    assert report(p,e,m[:-1])["strata"]=={"wing":{"planned":2,"passed":1}}
    x=m[-1];x.pop("measurement_sha256");x["measurements"][5]["foreground_encoded_normal_angle_deg"]=31
    m[-1]=measured(x)
    assert not report(p,e,m)["passed"]

def test_gate_rejects_cascade_link_and_unreviewed_handoff():
    p,e,m=fixture()
    x=m[-1];x.pop("measurement_sha256");x["stage_a_measurement_sha256"]=pin("wrong")
    m[-1]=measured(x)
    with pytest.raises(ValueError,match="CASCADE_LINK_DRIFT"):report(p,e,m)
    p,e,m=fixture();r=report(p,e,m);key=reference_gate_key_v8("AB",e)
    reg={key:dict(plan=p,measurements=m,report=r)}
    with pytest.raises(ValueError,match="PLAN_REVIEW_HOLD"):require_reference_gate_v8("AB",MAN,e,reg)
    reg["factory_reference_gate_plan:"+pin(p)]=dict(schema=PLAN,plan_sha256=pin(p),
        dataset_manifest_sha256=MAN,independent_heldout_schedule_and_threshold_review_before_fit=True)
    with pytest.raises(ValueError,match="DECISION_HOLD"):require_reference_gate_v8("AB",MAN,e,reg)
    reg[key+":review"]=dict(schema=REPORT,report_sha256=r["report_sha256"],plan_sha256=pin(p),
        independent_exact_evaluator_execution_review=True,source_family_split_verified=True)
    assert require_reference_gate_v8("AB",MAN,e,reg)==r
    e=copy.deepcopy(e);e["STAGE_A"]["plan_sha256"]=pin("different")
    with pytest.raises(ValueError,match="PLAN_DRIFT"):require_reference_gate_v8("AB",MAN,e,reg)

def test_gate_requires_peeled_schedule_and_matched_isolated_cascade():
    p,e,m=fixture()
    p["rows"]=[r for r in p["rows"] if r["level"] in (0,None)]
    with pytest.raises(ValueError,match="PEELED_COVERAGE"):report(p,e,[])
    p,e,m=fixture();p["rows"].pop()
    with pytest.raises(ValueError,match="CASCADE_SCHEDULE"):report(p,e,[])


def test_h_gate_requires_peeled_measurement_and_exact_ab_parents():
    export=dict(plan_sha256=pin("hplan"),source_checkpoint_sha256=pin("hweights"),
        dataset_manifest_sha256=MAN,stage_a_task_sha256=pin("aweights"),stage_b_task_sha256=pin("bweights"))
    exports={"H":export}
    plan=dict(schema=PLAN,kind="H",dataset_manifest_sha256=MAN,evaluator_sha256=pin("code"),
        fit_plan_sha256={"H":export["plan_sha256"]},thresholds={"H":dict(
            foreground_rgb_white_rmse=.2,alpha_rmse=.2,silhouette_iou=.8,role_balanced_recall=.8)},
        rows=[],coverage={"armored":1.})
    ms=[]
    for level in (0,2):
        row=dict(profile="H",source_key="h"+str(level),level=level,seed=None,stratum="armored",
            source_asset_sha256=pin("asset"),source_family_id="family",canonical_pose_program_sha256=pin("pose"),
            source_receipt_sha256=pin("row"+str(level)))
        plan["rows"].append(row)
        m=dict({k:v for k,v in row.items() if k not in ("profile","stratum")},schema=MEASUREMENT,
            stage="H",checkpoint_sha256=export["source_checkpoint_sha256"],fit_plan_sha256=export["plan_sha256"],
            dataset_manifest_sha256=MAN,stage_a_checkpoint_sha256=export["stage_a_task_sha256"],
            stage_b_checkpoint_sha256=export["stage_b_task_sha256"],prediction_sha256=[pin("pixels")],
            optimizer_executed=False,training_admission=False,product_release_qualified=False,
            measurements=dict(source_foreground_pixels=20,foreground_rgb_white_rmse=.1,alpha_rmse=.1,
                silhouette_iou=.9,role_balanced_recall=.9))
        ms.append(measured(m))
    def evaluate():
        return reference_gate_report_v8("H",MAN,plan=plan,exports=exports,measurements=ms)
    assert evaluate()["passed"]
    last=ms.pop()
    assert not evaluate()["passed"]
    last.pop("measurement_sha256")
    last["measurements"]["role_balanced_recall"]=None
    ms.append(measured(last))
    assert not evaluate()["passed"]
    last=dict(ms[-1]);last.pop("measurement_sha256")
    last["stage_b_checkpoint_sha256"]=pin("wrong")
    ms[-1]=measured(last)
    with pytest.raises(ValueError,match="H_PARENT_DRIFT"):evaluate()


def strict_ab_fixture():
    from tools.truth_foundry.native_factory_reference_gate_v8 import METRIC_POLICY,reference_prefit_fields_v8
    p,e,m=fixture();p["metric_policy"]=METRIC_POLICY
    for profile in ("A","B","AB"):
        p["thresholds"][profile]["rgb_white_rmse" if profile=="A" else "rgb_rmse"]=.2
    for x in m:
        x.pop("measurement_sha256")
        if x["stage"]=="STAGE_A":
            x["measurements"].update(rgb_white_rmse=.1,valid_pixels=20)
        else:
            for view in x["measurements"]:view["rgb_rmse"]=.1
        x["measurement_sha256"]=pin(x)
    # Cascade must pin the re-sealed A measurement.
    by_asset={x["source_asset_sha256"]:x for x in m if x["stage"]=="STAGE_A"}
    for x in m:
        if x.get("conditioning_profile")=="CASCADE_B_GENERATED_A_FRONT":
            x.pop("measurement_sha256")
            x["stage_a_measurement_sha256"]=by_asset[x["source_asset_sha256"]]["measurement_sha256"]
            x["measurement_sha256"]=pin(x)
    pre=reference_prefit_fields_v8(p);sha=pin(pre)
    for x in e.values():x["reference_gate_prefit_sha256"]=sha
    return p,e,m,pre,sha


def test_prefit_gate_detects_empty_view_error_and_postfit_threshold_change():
    p,e,m,pre,sha=strict_ab_fixture()
    assert report(p,e,m)["passed"]
    x=m[-1];x.pop("measurement_sha256")
    x["measurements"][-1].update(foreground_pixels=0,foreground_rgb_rmse=None,
        foreground_encoded_normal_angle_deg=None,rgb_rmse=.8)
    x["measurement_sha256"]=pin(x)
    assert not report(p,e,m)["passed"]
    p["thresholds"]["AB"]["rgb_rmse"]=.9
    with pytest.raises(ValueError,match="PREFIT_EXPORT_DRIFT"):report(p,e,m)


def test_prefit_review_and_split_must_exist_before_fit():
    from tools.truth_foundry.native_factory_reference_gate_v8 import require_reference_prefit_v8,PREFIT
    p,e,m,pre,sha=strict_ab_fixture()
    reg={"factory_reference_prefit:"+sha:pre}
    with pytest.raises(ValueError,match="PREFIT_REVIEW_HOLD"):
        require_reference_prefit_v8(sha,"AB",MAN,(),reg)
    reg["factory_reference_prefit:"+sha+":review"]=dict(schema=PREFIT,plan_sha256=sha,
        dataset_manifest_sha256=MAN,independent_heldout_schedule_and_threshold_review_before_fit=True)
    for r in pre["rows"]:
        reg[r["source_key"]+":phase_source_split"]=dict(schema="BUSTED.PhaseSourceSplitReview.v8.1",
            dataset_manifest_sha256=MAN,source_qualification_key=r["source_key"],source_asset_sha256=r["source_asset_sha256"],
            source_family_id=r["source_family_id"],split="heldout",independent_source_family_review=True)
    assert require_reference_prefit_v8(sha,"AB",MAN,(("fit","f"*64,"fit"),),reg)==pre
    with pytest.raises(ValueError,match="PREFIT_SPLIT_LEAKAGE"):
        require_reference_prefit_v8(sha,"AB",MAN,(("fit","f"*64,"a"),),reg)


def test_unknown_role_cohort_is_not_negative_truth_or_a_semantic_pass():
    from tools.truth_foundry.native_factory_reference_gate_v8 import _metrics
    limits=dict(rgb_white_rmse=.2,foreground_rgb_white_rmse=.2,alpha_rmse=.2,silhouette_iou=.8,role_balanced_recall=.8)
    row=dict(rgb_white_rmse=.1,foreground_rgb_white_rmse=.1,alpha_rmse=.1,silhouette_iou=.9,
        source_foreground_pixels=10,valid_alpha_pixels=20,role_balanced_recall=None,role_counts={})
    assert _metrics("H",row,limits,strict=True,role_known=False)
    assert not _metrics("H",row,limits,strict=True,role_known=True)
    row.update(role_balanced_recall=.9,role_counts={"0":{"known":10,"correct":9}})
    assert _metrics("H",row,limits,strict=True,role_known=True)
    assert not _metrics("H",row,limits,strict=True,role_known=False)
    row["role_counts"]["0"]["correct"]=1
    assert not _metrics("H",row,limits,strict=True,role_known=True)
