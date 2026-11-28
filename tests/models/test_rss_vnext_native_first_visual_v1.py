import pytest
import torch

from models.rss_vnext.native_first_visual_v1 import (
    add_native_visual_losses_v1,native_visual_gradient_norms_v1,
)
from models.rss_vnext.native_first_realization_v1 import combine_native_first_v1


def test_visual_and_native_survive_extraction_abstention():
    n,s,r,y=[torch.nn.Parameter(torch.tensor(float(x))) for x in (2,3,4,5)]
    total=add_native_visual_losses_v1(native_total=n.square(),semantic=s.square(),
        rgb=r.square(),ray=y.square(),rgb_weight=1.,ray_weight=1.)
    def fail():
        raise ValueError("RSS_VNEXT_AUTO_COMPONENT_INVENTORY_UNCERTAIN")
    out=combine_native_first_v1(native_total=total,realize=fail,native_skin_weight=1.)
    assert out.status=="EXTRACTION_ABSTAINED"
    assert out.total.item()==54.
    out.total.backward()
    assert [x.grad.item() for x in (n,s,r,y)]==[4.,6.,8.,10.]


def test_sparse_absence_does_not_invent_targets():
    n=torch.tensor(2.,requires_grad=True)
    assert add_native_visual_losses_v1(native_total=n,semantic=None,rgb=None,
        ray=None,rgb_weight=1.,ray_weight=1.) is n


@pytest.mark.parametrize("rgb,weight",[(float("nan"),1.),(1.,0.)])
def test_invalid_supplied_visual_loss_fails(rgb,weight):
    with pytest.raises(ValueError,match="NATIVE_VISUAL_LOSS_DOMAIN:RGB"):
        add_native_visual_losses_v1(native_total=torch.tensor(2.),semantic=None,
            rgb=torch.tensor(rgb),ray=None,rgb_weight=weight,ray_weight=1.)


def test_visual_gradient_probe_is_disjoint_and_read_only():
    p=torch.nn.Parameter(torch.tensor(2.))
    q=torch.nn.Parameter(torch.tensor(3.))
    named=(("rgb.p",p),("ray.q",q))
    tasks={"rgb":(p.square(),("rgb.",)),"ray":(q.square(),("ray.",))}
    out=native_visual_gradient_norms_v1(named_parameters=named,tasks=tasks)
    assert out=={"rgb:rgb.":4.,"ray:ray.":6.}
    assert p.grad is None and q.grad is None
    (tasks["rgb"][0]+tasks["ray"][0]).backward()
    assert p.grad.item()==4. and q.grad.item()==6.


def test_disconnected_head_cannot_hide_behind_another_loss():
    p=torch.nn.Parameter(torch.tensor(2.))
    q=torch.nn.Parameter(torch.tensor(3.))
    with pytest.raises(RuntimeError,match="GRADIENT_DISCONNECTED:rgb:rgb"):
        native_visual_gradient_norms_v1(named_parameters=(("rgb.p",p),("ray.q",q)),
            tasks={"rgb":(q.square(),("rgb.",))})


def test_real_zero_gradient_is_not_a_detached_loss():
    p=torch.nn.Parameter(torch.tensor(2.))
    out=native_visual_gradient_norms_v1(named_parameters=(("rgb.p",p),),
        tasks={"rgb":((p-2).square(),("rgb.",))})
    assert out=={"rgb:rgb.":0.}
