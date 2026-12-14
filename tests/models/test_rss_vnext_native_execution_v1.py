"""Execution parity, not learned accuracy or admission."""
import math
import pytest
import torch
from models.rss_vnext.native_execution_v1 import (
    native_execution_v1, native_execution_mode_v1, native_gradient_norms_v1,
    native_gradients_finite_v1,
)
from models.rss_vnext.skin_query_field import RSSvNextJointSkinQueryField
from models.rss_vnext.humanoid_reciprocal_skin_v1 import HumanoidReciprocalChainBoneSkinV1
from tests.models import test_rss_vnext_native_trs_codec_objective_v1 as trs

def test_context_and_grouped_checks():
    assert native_execution_mode_v1() == "baseline"
    with pytest.raises(ValueError, match="NATIVE_EXECUTION"):
        with native_execution_v1("auto"): pass
    with native_execution_v1("reuse"):
        with pytest.raises(ZeroDivisionError), native_execution_v1("compact"):
            raise ZeroDivisionError
        assert native_execution_mode_v1() == "reuse"
    assert native_execution_mode_v1() == "baseline"
    grads = dict(a=torch.zeros(2), b=torch.tensor([4.,5.],dtype=torch.float64), c=torch.tensor([3., -4.]))
    assert native_gradients_finite_v1(grads)
    assert list(native_gradient_norms_v1(grads).items()) == [
        (k,float(torch.linalg.vector_norm(t))) for k,t in grads.items()]
    for bad in [float("nan"), -math.inf, math.inf]:
        grads["c"][0]=bad
        assert not native_gradients_finite_v1(grads)

@pytest.mark.parametrize("padded",[True,False])
def test_spatial_live_support_and_local_projection(monkeypatch,padded):
    from models.rss_vnext import material_component_bank_v1 as bank
    torch.manual_seed(91)
    m=RSSvNextJointSkinQueryField(12,8,4,tokens_per_joint=4,hidden_dim=16,heads=4,max_query_chunk=3)
    p=bank.project_full_bank_kv_v1
    calls=[]
    def project(*args):
        calls.append(True)
        return p(*args)
    monkeypatch.setattr(bank,"project_full_bank_kv_v1",project)
    x=[torch.randn(*shape, requires_grad=True) for shape in ((1,13,12),(1,13,3),(1,4,8),(1,4,4,4))]
    mask=torch.tensor([[True,not padded,True,True]])
    def run(mode):
        with native_execution_v1(mode):
            y=m(*x,mask).weights
            g=torch.autograd.grad(y.square().sum(),x+list(m.parameters()))
            return [y.detach(),*g]
    for _ in range(2):
        a=run('baseline');b=run('reuse')
        for i,j in zip(a,b,strict=True):
            torch.testing.assert_close(i,j,atol=3e-6,rtol=2e-5)
        assert torch.equal(a[0].argmax(-1),b[0].argmax(-1))
        with torch.no_grad(): x[-1].add_(0.1)
    assert len(calls)==(0 if padded else 2)

def test_reciprocal_compact_all_input_and_parameter_gradients():
    torch.manual_seed(125)
    m=HumanoidReciprocalChainBoneSkinV1(vertex_feature_dim=8,joint_feature_dim=6,
        hidden_dim=16,coarse_rounds=2,fine_rounds=2,chunk=3).double().train()
    x=[torch.randn(13,4,dtype=torch.float64,requires_grad=True),
       torch.randn(13,8,dtype=torch.float64,requires_grad=True),
       torch.randn(4,6,dtype=torch.float64,requires_grad=True),
       torch.rand(13,4,dtype=torch.float64,requires_grad=True)]
    group=torch.tensor([0,0,1,1]);comp=torch.tensor([0]*6+[1]*7)
    mass=torch.rand(13,dtype=torch.float64)+.1
    probe=torch.randn(13,4,dtype=torch.float64)
    def run(mode):
        with native_execution_v1(mode):
            y=m(joint_logits=x[0],vertex_features=x[1],joint_features=x[2],
                bone_geodesic=x[3],joint_group_ids=group,vertex_component_ids=comp,vertex_mass=mass)
            grads=torch.autograd.grad((y*probe).sum(),x+list(m.parameters()),allow_unused=True)
            return y.detach(),grads
    a,g=run("baseline");b,h=run("compact")
    torch.testing.assert_close(a,b,atol=1e-12,rtol=1e-12)
    for u,v in zip(g,h,strict=True):
        assert (u is None)==(v is None)
        if u is not None:torch.testing.assert_close(u,v,atol=1e-10,rtol=1e-9)

@pytest.mark.parametrize('appearance,graph_structure',[(None,False),('BASE',False),
    ('DIFFUSE',False),('BASE',True)])
def test_trs_candidate_compact(tmp_path,appearance,graph_structure):
    with native_execution_v1('compact'):
        trs.test_actual_native_trs_core_objective_and_backward(tmp_path,True,appearance,graph_structure)
