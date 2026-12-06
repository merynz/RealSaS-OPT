import torch
import pytest
from tools.truth_foundry.native_factory_reference_evaluator_v8 import (
    rgba_metrics_v8,b_view_metrics_v8,_heldout_source)

def test_rgba_metrics_missing_foreground_not_optimistic():
    t=torch.zeros(1,4,2,2);p=t.clone();t[:,3,0,0]=1
    m=torch.ones(1,1,2,2)
    d=rgba_metrics_v8(p,t,m)
    assert d["silhouette_iou"]==0 and d["foreground_rgb_white_rmse"]==1
    assert d["alpha_rmse"]==.5
    d=rgba_metrics_v8(p,p,m)
    assert d["silhouette_iou"] is None and d["foreground_rgb_white_rmse"] is None

def test_b_normal_angle_and_separate_view_denominators():
    rgb=torch.zeros(1,6,3,2,2);normal=torch.full_like(rgb,.5)
    normal[:,:,2]=1
    alpha=torch.ones(1,6,1,2,2);alpha[:,1]=0
    pred=normal.clone();pred[:,0,2]=0
    d=b_view_metrics_v8(rgb,pred,rgb,normal,alpha,torch.ones_like(alpha))
    assert d[0]["foreground_encoded_normal_angle_deg"]==180
    assert d[1]["foreground_encoded_normal_angle_deg"] is None
    assert d[2]["foreground_encoded_normal_angle_deg"]==0

def test_heldout_same_family_or_asset_cannot_pass():
    kw=dict(key="k",asset="a"*64,family="f",pose="p".replace("p","b")*64,manifest="c"*64,
        fit_families={"f"},fit_assets=set(),source_registry={},review_registry={})
    with pytest.raises(ValueError,match="HELDOUT_SOURCE_DRIFT"):_heldout_source(**kw)
    kw.update(fit_families=set(),fit_assets={"a"*64})
    with pytest.raises(ValueError,match="HELDOUT_SOURCE_DRIFT"):_heldout_source(**kw)


def test_cascade_uses_product_white_composite_and_rejects_alpha_hold():
    from models.rss_vnext.material_single_reference_inference_v1 import canonical_stage_b_front_v1
    a=torch.zeros(1,4,16,16)
    a[:,3,:8]=1
    a[:,3,8:12]=.5
    a[:,0]=.25
    front=canonical_stage_b_front_v1(a)
    assert torch.equal(front[0,:,0,0],torch.tensor([.25,0.,0.]))
    assert torch.equal(front[0,:,9,0],torch.tensor([.625,.5,.5]))
    assert torch.equal(front[0,:,15,0],torch.ones(3))
    for alpha in (0.,1.):
        a[:,3]=alpha
        with pytest.raises(ValueError,match="CANONICAL_ALPHA_HOLD"):
            canonical_stage_b_front_v1(a)


def test_isolated_b_cannot_accept_generated_condition():
    from tools.truth_foundry.native_factory_reference_evaluator_v8 import evaluate_stage_b_heldout_v8
    with pytest.raises(ValueError,match="B_ISOLATED_ONLY"):
        evaluate_stage_b_heldout_v8(generated_a=object())
