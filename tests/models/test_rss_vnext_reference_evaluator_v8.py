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
