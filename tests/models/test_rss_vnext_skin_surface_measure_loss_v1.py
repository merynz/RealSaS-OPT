import pytest
import torch
from models.rss_vnext.skin_surface_measure_loss_v1 import (
    surface_skin_smooth_l1_v1, surface_distribution_reduce_v1,
)
from models.rss_vnext.seeded_surface_sampling_v1 import component_spatial_sample_indices_v1


def test_joint_padding_and_surface_resampling_do_not_change_loss():
    pred=torch.tensor([[[.8,.2],[.1,.9]]],requires_grad=True)
    target=torch.tensor([[[1.,0.],[0.,1.]]],requires_grad=True)
    mass=torch.tensor([[.75,.25]],requires_grad=True)
    loss=surface_skin_smooth_l1_v1(pred,target,mass)
    padded=surface_skin_smooth_l1_v1(
        torch.nn.functional.pad(pred,(0,493)),
        torch.nn.functional.pad(target,(0,493)),mass,
    )
    torch.testing.assert_close(loss,padded)
    repeat=torch.tensor([0,0,0,1])
    repeated=surface_skin_smooth_l1_v1(
        pred[:,repeat],target[:,repeat],torch.full((1,4),.25),
    )
    torch.testing.assert_close(loss,repeated)
    loss.backward()
    assert pred.grad is not None and pred.grad.abs().sum()>0
    assert target.grad is None and mass.grad is None


def test_mask_renormalizes_qualified_surface_mass():
    values=torch.tensor([[2.,10.]])
    mass=torch.tensor([[.1,.9]])
    torch.testing.assert_close(surface_distribution_reduce_v1(
        values,mass,torch.tensor([True,False])),torch.tensor(2.))
    with pytest.raises(ValueError,match="NO_QUALIFIED_AREA"):
        surface_distribution_reduce_v1(values,mass,torch.tensor([False,False]))


def test_native_component_sampling_keeps_rare_component_and_rotates():
    points=torch.arange(303,dtype=torch.float32).reshape(101,3)
    components=torch.zeros(101,dtype=torch.long)
    components[-1]=1
    a=component_spatial_sample_indices_v1(points,components,budget=8,step=0,minimum=1)
    b=component_spatial_sample_indices_v1(points,components,budget=8,step=1,minimum=1)
    assert 100 in a.tolist() and 100 in b.tolist()
    assert not torch.equal(a,b)
