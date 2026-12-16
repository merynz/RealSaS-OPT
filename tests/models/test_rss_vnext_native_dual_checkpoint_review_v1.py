"""CPU numerical and fail-closed witnesses; no trained cohort checkpoint."""
import pytest
import torch

from models.rss_vnext.native_dual_latent_sensitivity_v1 import (
    perturb_native_latent_v1,skin_comparison_v1,validate_sensitivity_arms_v1,replay_core_pair,
)
from tools.truth_foundry.native_projected_checkpoint_review_v1 import _fit_metrics
from models.axis.rig_program_model_v6 import RigTokenKindV6
from types import SimpleNamespace


def test_fp16_and_relative_rms_are_separate_and_deterministic():
    x=torch.linspace(-1.03,2.29,100).reshape(10,10)
    a,m=perturb_native_latent_v1(x,field="vertex_latent",mode="REL_RMS_1E4",seed=42)
    b,n=perturb_native_latent_v1(x,field="vertex_latent",mode="REL_RMS_1E4",seed=42)
    assert torch.equal(a,b) and m==n
    assert m["relative_rms"]==pytest.approx(1e-4,rel=.002)
    y,q=perturb_native_latent_v1(x,field="vertex_latent",mode="FP16_ROUNDTRIP",seed=42)
    assert torch.equal(y,x.half().float())
    assert q["relative_rms"]>0 and not torch.equal(y,a)
    z,u=perturb_native_latent_v1(torch.zeros_like(x),field="joint_latent",mode="REL_RMS_1E3",seed=42)
    assert u["zero_signal"] and not bool(z.any())
    with pytest.raises(ValueError,match="ARMS"):
        validate_sensitivity_arms_v1([("token_ids","FP16_ROUNDTRIP")])
    with pytest.raises(ValueError,match="ARMS"):
        validate_sensitivity_arms_v1([("context","FP16_ROUNDTRIP")]*2)


def test_skin_metrics_distinguish_support_and_weight_quality():
    target=torch.tensor([[1.,0.,0.],[.25,.75,0.],[0.,0.,1.]])
    pred=torch.tensor([[.9,.1,0.],[.5,.5,0.],[0.,0.,1.]])
    r=skin_comparison_v1(pred,target)
    assert r["support_exact_rows"]==2
    assert r["support_precision"]==pytest.approx(.8)
    assert r["support_recall"]==1
    assert r["mean_tv"]==pytest.approx(.35/3)
    assert r["max_tv"]==pytest.approx(.25)
    with pytest.raises(ValueError,match="SKIN_DOMAIN"):
        skin_comparison_v1(pred*.5,target)


def test_perturbation_never_compares_different_face_or_graph_addresses():
    offsets=torch.tensor([0,3])
    faces=torch.tensor([[0,1,2]])
    g=dict(graph_identity=dict(native_parents=(-1,0)),material_order=(0,1),parents=(-1,0))
    base=dict(free_offsets=offsets,free_faces=faces,free_core=g)
    f=dict(offsets=offsets,faces=faces,core=g)
    assert replay_core_pair(f,base)==(g,g)
    with pytest.raises(ValueError,match="FREE_COUNT_HOLD"):
        replay_core_pair({**f,"offsets":torch.tensor([0,4])},base)
    with pytest.raises(ValueError,match="FREE_FACE_HOLD"):
        replay_core_pair({**f,"faces":faces[:,[0,2,1]]},base)
    with pytest.raises(ValueError,match="FREE_GRAPH_HOLD"):
        replay_core_pair({**f,"core":{**g,"parents":(-1,-1)}},base)


def test_fit_report_uses_raw_graph_not_teacher_forced_parents():
    target=torch.eye(2)
    j=int(RigTokenKindV6.JOINT)
    seq=SimpleNamespace(kind_ids=torch.tensor([[j,j]]),
                        coord_indices=torch.tensor([[[0,1,0],[1,0,1]]]))
    bound=dict(skin=target,targets=dict(parents=(-1,0)),sequence=seq)
    result=dict(skin=target[None],native_graph_parent_logits=torch.tensor([[0.,0.,3.],[0.,0.,3.]]),
        native_graph_coord_logits=torch.tensor([[[2.,0.],[0.,2.],[2.,0.]],[[0.,2.],[2.,0.],[2.,0.]]]),
        loss=torch.tensor(.4),terms={"skin":torch.tensor(0.)})
    r=_fit_metrics(result,bound)
    assert r["raw_parent_correct"]==1 and r["raw_joint_coordinate_correct"]==1
    assert r["skin"]["support_exact_rows"]==2
