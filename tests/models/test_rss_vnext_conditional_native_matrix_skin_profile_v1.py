from __future__ import annotations

import pytest
import torch

from models.rss_vnext.conditional_native_matrix_skin_profile_v1 import (
    ANCHOR, conditional_native_matrix_skin_profile_v1,
)
from models.rss_vnext.product_axis_mira_seeded_training_v1 import ProductSeededAXISMIRAWeightsV1


def _case():
    x=torch.tensor([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]],dtype=torch.double,requires_grad=True)
    f=torch.tensor([[0,1,2]])
    w=torch.tensor([[[.8,.2],[.8,.2],[.8,.2]]],dtype=torch.double,requires_grad=True)
    native=torch.tensor([[[.2,.8],[.2,.8],[.2,.8]]],dtype=torch.double)
    m=torch.eye(4,dtype=torch.double).expand(1,2,2,4,4).clone().requires_grad_()
    with torch.no_grad():
        m[0,0,1,0,3]=1.
        m[0,1,1,1,3]=1.
    y=x.detach()[:,None].repeat(1,2,1,1)
    y[0,0,:,0]+=.8
    y[0,1,:,1]+=.8
    mask=torch.ones(1,2,3,dtype=torch.bool)
    return dict(rest=x,faces=f,predicted_skin=w,native_skin=native,matrices=m,target=y,mask=mask)


def test_profile_known_optimum_and_gradient_ownership():
    args=_case()
    result=conditional_native_matrix_skin_profile_v1(**args)
    assert result.optimum_lower<=1.e-10
    assert result.optimum_upper<1.e-10
    assert result.solver_gap<1.e-8
    assert result.prediction_value>0
    assert result.sampled_vertices==3
    torch.testing.assert_close(result.sampled_area_fraction,torch.ones_like(result.sampled_area_fraction))
    result.prediction_gap_loss.backward()
    assert args["predicted_skin"].grad.abs().sum()>0
    assert args["rest"].grad is None
    assert args["matrices"].grad is None


def test_impossible_target_has_nonzero_certified_lower_bound():
    args=_case()
    args["target"][...,2]+=2.
    result=conditional_native_matrix_skin_profile_v1(**args)
    # Scale is sqrt(2); all joint transforms leave Z unchanged.
    assert float(result.optimum_lower)==pytest.approx(2.,abs=1.e-7)
    assert result.optimum_lower<=result.optimum_upper
    assert result.optimum_upper<=result.prediction_value+1.e-10


def test_profile_requires_pose_and_skin_policy():
    with pytest.raises(ValueError,match="PHASE_ORDER"):
        ProductSeededAXISMIRAWeightsV1(axis_program=1.,profiled_skin=1.).validate()
    ProductSeededAXISMIRAWeightsV1(axis_program=1.,source_skin=1.,posed_surface=1.,profiled_skin=.1).validate()
    args=_case()
    args["mask"].zero_()
    with pytest.raises(ValueError,match="NO_QUALIFIED_AREA"):
        conditional_native_matrix_skin_profile_v1(**args)


def test_profile_optimizes_a_nontrivial_anchored_target():
    args=_case()
    # Teacher weight anchor prefers joint 1=.8; target translation .4.
    # With x-span sqrt(2), objective = .5*(w-.4)^2 + 2*ANCHOR*(w-.8)^2.
    args["target"][0,0,:,0]-=.4
    args["target"][0,1,:,1]-=.4
    result=conditional_native_matrix_skin_profile_v1(**args)
    optimum=(.5*.4+2*ANCHOR*.8)/(.5+2*ANCHOR)
    expected=.5*(optimum-.4)**2+2*ANCHOR*(optimum-.8)**2
    assert float(result.optimum_lower)<=expected+1.e-8
    assert float(result.optimum_upper)==pytest.approx(expected,abs=1.e-8)
    assert result.solver_gap<1.e-8
    assert result.optimum_upper<result.prediction_value
