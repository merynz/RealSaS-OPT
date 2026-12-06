import copy
import pytest
from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from models.rss_vnext.native_material_training_v1 import FLOW_STAGE
from tools.truth_foundry.native_factory_live_h_retention_v8 import (
    PLAN,REPORT,PROFILE,live_h_retention_report_v8,require_live_h_retention_v8)


def fixture():
    plan=dict(schema=PLAN,dataset_manifest_sha256="a"*64,architecture_sha256="b"*64,
        baseline_checkpoint_sha256="c"*64,evaluator_sha256="d"*64,
        thresholds=dict(foreground_rgb_white_rmse=.4,alpha_rmse=.4,silhouette_iou=.5,role_balanced_recall=.5),
        max_regression=dict(foreground_rgb_white_rmse=.05,alpha_rmse=.05,silhouette_iou=.05,role_balanced_recall=.05),
        rows=[],coverage={"wing":1.})
    m=[]
    for asset,family in (("e"*64,"a"),("f"*64,"b")):
        for level in (0,1):
            key=family+str(level);source=digest_json(key)
            plan["rows"].append(dict(source_key=key,source_asset_sha256=asset,source_family_id=family,
                canonical_pose_program_sha256="7"*64,source_receipt_sha256=source,level=level,stratum="wing"))
            metrics=dict(source_foreground_pixels=20,foreground_rgb_white_rmse=.1,alpha_rmse=.1,
                silhouette_iou=.9,role_balanced_recall=.9)
            m.append(dict(source_key=key,source_receipt_sha256=source,baseline_metrics=dict(metrics),
                candidate_metrics=dict(metrics),baseline_prediction_sha256=["8"*64]*3,
                candidate_prediction_sha256=["9"*64]*3))
    identity=dict(stage=FLOW_STAGE,condition_execution_policy=PROFILE,manifest_sha256="a"*64,
        architecture_sha256="b"*64,parent_checkpoint_sha256="c"*64,retention_plan_sha256=digest_json(plan))
    return dict(plan=plan,identity=identity,checkpoint_sha256="1"*64,baseline_model_sha256="2"*64,
        candidate_model_sha256="3"*64,measurements=m)


def test_paired_retention_counts_missing_and_semantic_regression():
    kw=fixture();assert live_h_retention_report_v8(**kw)["passed"]
    m=kw["measurements"];m[-1]["candidate_metrics"]["role_balanced_recall"]=.8
    r=live_h_retention_report_v8(**kw)
    assert not r["passed"] and r["strata"]=={"wing":{"planned":2,"passed":1}}
    m.pop()
    assert live_h_retention_report_v8(**kw)["strata"]==r["strata"]
    m[0]["baseline_metrics"]["role_balanced_recall"]=None
    assert live_h_retention_report_v8(**kw)["strata"]["wing"]["passed"]==0


def test_retention_handoff_requires_exact_plan_pair_and_phase_model():
    kw=fixture();r=live_h_retention_report_v8(**kw);key="factory_live_h_retention:"+kw["checkpoint_sha256"]
    execution=dict(report=dict(loaded_model_sha256=kw["candidate_model_sha256"],
        source_checkpoint_sha256=kw["checkpoint_sha256"],evaluator_sha256=kw["plan"]["evaluator_sha256"]))
    args=dict(identity=kw["identity"],checkpoint_sha256=kw["checkpoint_sha256"],phase_execution=execution)
    reg={key:dict(plan=kw["plan"],report=r,measurements=kw["measurements"])}
    with pytest.raises(ValueError,match="PLAN_REVIEW_HOLD"):require_live_h_retention_v8(registry=reg,**args)
    pin=kw["identity"]["retention_plan_sha256"]
    reg["factory_live_h_retention_plan:"+pin]=dict(schema=PLAN,plan_sha256=pin,
        independent_schedule_and_limits_review_before_fit=True,upstream_a_b_h_and_native_family_split_reviewed=True)
    with pytest.raises(ValueError,match="DECISION_HOLD"):require_live_h_retention_v8(registry=reg,**args)
    reg[key+":review"]=dict(schema=REPORT,report_sha256=digest_json(r),
        independent_exact_paired_checkpoint_execution_review=True)
    assert require_live_h_retention_v8(registry=reg,**args)==r
    execution["report"]["loaded_model_sha256"]="4"*64
    with pytest.raises(ValueError,match="DECISION_HOLD"):require_live_h_retention_v8(registry=reg,**args)
    reg=copy.deepcopy(reg);reg[key]["plan"]["max_regression"]["alpha_rmse"]=.9
    with pytest.raises(ValueError,match="PLAN_DRIFT"):require_live_h_retention_v8(registry=reg,**args)
