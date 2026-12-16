"""Opt-in owner and consumer contracts, not actor or product admission."""
import pytest
import torch
from models.rss_vnext.experts.axis.native_graph_first_candidate_v1 import (
    NativeFactorizedGraphReadoutV1,native_parent_margin_loss_v94,
)
from models.rss_vnext.native_capacity_profile_v8 import make_busted_native_capacity_config_v8
from models.rss_vnext.unified_character_model import RSSvNextSkinCoupler
from models.rss_vnext.mira_native_dual_proposal_v1 import (
    bind_native_dual_free_chart_proposal_v1,decode_native_dual_free_chart_proposal_v1,
)
from compiler.rss_vnext.core.rss_vnext_discrete_skin_replay_v1 import (
    replay_rss_vnext_native_dual_free_chart_proposal_v1,
)
from compiler.realsas_compiler_core.types import QualificationError


def test_margin_actor_mean_is_opt_in_and_reaches_actual_graph():
    torch.manual_seed(94)
    graph=NativeFactorizedGraphReadoutV1(8,5,heads=2)
    x=torch.randn(3,8,requires_grad=True)
    coords=torch.zeros(3,3,dtype=torch.long)
    parents=torch.tensor([-1,0,1])
    out=graph(x)
    prior,a=graph.objective(out,coords,parents)
    loss,b=graph.objective(out,coords,parents,parent_margin_v94=True)
    assert set(b)==set(a)|{"parent_margin_v94"}
    assert torch.allclose(loss,prior+b["parent_margin_v94"])
    b["parent_margin_v94"].backward()
    assert x.grad is not None and bool(torch.isfinite(x.grad).all()) and x.grad.abs().sum()>0
    assert graph.query.weight.grad is not None and graph.key.weight.grad is not None
    low=torch.tensor([[-torch.inf,0.,.1],[.1,-torch.inf,0.]])
    high=torch.tensor([[-torch.inf,0.,4.],[4.,-torch.inf,0.]])
    p=torch.tensor([-1,0])
    assert native_parent_margin_loss_v94(high,p)<native_parent_margin_loss_v94(low,p)
    assert native_parent_margin_loss_v94(torch.tensor([[-torch.inf,0.]]),torch.tensor([-1]))==0


def test_free_chart_proposal_exact_actual_mira_and_compiler_replay():
    torch.manual_seed(1348)
    cfg=make_busted_native_capacity_config_v8(native_dual_skin=True)
    mira=RSSvNextSkinCoupler(cfg).eval().requires_grad_(False)
    v,j=5,3
    chart=dict(context=torch.randn(v,cfg.iris.local_feature_dim),xyz=torch.randn(v,3),
        faces=torch.tensor([[0,1,2],[2,3,4]]),joint_hidden=torch.randn(j,cfg.control_hidden_dim),
        pivots=torch.randn(j,3),parents=torch.tensor([-1,0,0]),joint_order=torch.tensor([1,0,2]),
        adapter_sha256="a"*64)
    proposal=bind_native_dual_free_chart_proposal_v1(mira,chart,checkpoint_sha256="b"*64,
        token_ids=torch.randint(len(mira.codebook),(j,4)),vertex_latent=torch.randn(v,16),
        joint_latent=torch.randn(j,16),max_weights=v*j)
    w=decode_native_dual_free_chart_proposal_v1(mira,chart,proposal,
        trusted_checkpoint_sha256="b"*64,max_weights=v*j)
    kw=dict(decoder=mira,chart=chart,proposal=proposal,trusted_proposal_sha256=proposal.sha256(),
        trusted_checkpoint_sha256="b"*64,claimed_skin=w,max_weights=v*j)
    receipt,replay=replay_rss_vnext_native_dual_free_chart_proposal_v1(**kw)
    assert torch.equal(replay,w) and not receipt["skin_admission"] and not receipt["generated_latents"]
    with pytest.raises(QualificationError,match="PIN_DRIFT"):
        replay_rss_vnext_native_dual_free_chart_proposal_v1(**{**kw,"chart":{**chart,"joint_order":torch.arange(j)}})
    with pytest.raises(QualificationError,match="PIN_DRIFT"):
        replay_rss_vnext_native_dual_free_chart_proposal_v1(**{**kw,"trusted_checkpoint_sha256":"c"*64})
    with pytest.raises(QualificationError,match="REPLAY_DRIFT"):
        replay_rss_vnext_native_dual_free_chart_proposal_v1(**{**kw,"claimed_skin":w+.01})
