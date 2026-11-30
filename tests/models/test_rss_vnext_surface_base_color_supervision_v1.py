from dataclasses import replace

import pytest
import torch
from torch import nn

try:
    from models.rss_vnext.surface_base_color_supervision_v1 import (
        SCHEMA, BaseColorBindingV1, NativeBaseColorTargetV1,
        SurfaceBaseColorProjectionV1, assert_base_color_optimizer_owner_v1,
        surface_base_color_loss_v1,
    )
except ModuleNotFoundError as e:
    if e.name != 'models':
        raise
    from surface_base_color_supervision_v1 import (
        SCHEMA, BaseColorBindingV1, NativeBaseColorTargetV1,
        SurfaceBaseColorProjectionV1, assert_base_color_optimizer_owner_v1,
        surface_base_color_loss_v1,
    )


class MockIris(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = nn.Linear(3, 8)
        self.queries = []

    def query(self, planes, xyz):
        self.queries.append(xyz.detach().clone())
        return {'H': self.shared(xyz) + planes}


def fixture(stage='C_SLRM'):
    torch.manual_seed(4)
    iris = MockIris()
    projection = SurfaceBaseColorProjectionV1(8)
    planes = nn.Parameter(torch.randn(1,1,8))
    target = NativeBaseColorTargetV1(
        torch.tensor([[[.1,.2,.3],[.2,.3,.4],[.6,.7,.8]]]),
        torch.tensor([[0,1,-1]]),
        torch.tensor([[[1.,0,0],[.2,.3,.5],[0.,0,0]]]),
        torch.tensor([[1,2,-1]]),
        torch.tensor([[[.1,.2,.9],[.8,.3,.2],[.5,.5,.5]]]),
        torch.tensor([[True,True,False]]),
    )
    binding = BaseColorBindingV1(stage, 'scope', *(['a'*64]*9))
    receipt = dict(schema=SCHEMA, admission_status='QUALIFIED_NATIVE_BASE_COLOR',
                   color_space='LINEAR_RGB', coordinate_authority='QUALIFIED_CANONICAL_REST',
                   address_policy='COORDINATE_FIELD_COMPATIBILITY_QUALIFIED',
                   teacher_role='LOSS_ONLY', query_dtype='torch.float32', **binding.fields(), **target.tensor_hashes())
    args = dict(iris=iris,scene_triplanes=planes,projection=projection,target=target,
                binding=binding,admission_key='r',receipt_registry={'r':receipt},weight=.25)
    return args


@pytest.mark.parametrize('stage',['C_SLRM','E_STRUCTURAL'])
def test_gradient_partition_and_mask(stage):
    a = fixture(stage)
    beauty, axis, mira = (nn.Linear(8,5), nn.Linear(8,2), nn.Linear(8,3))
    optimizer = torch.optim.SGD([*a['iris'].parameters(),*a['projection'].parameters(),a['scene_triplanes'],*beauty.parameters(),*axis.parameters(),*mira.parameters()],lr=.1)
    assert_base_color_optimizer_owner_v1(a['projection'],optimizer)
    loss,n = surface_base_color_loss_v1(**a)
    assert n == 2 and loss.item() > 0
    assert torch.equal(a['iris'].queries[0],a['target'].query_xyz[:,:2])
    loss.backward()
    for p in [*a['iris'].parameters(),*a['projection'].parameters(),a['scene_triplanes']]:
        assert p.grad is not None and p.grad.abs().sum() > 0
    assert all(p.grad is None for m in (beauty,axis,mira) for p in m.parameters())
    before = a['projection'][-1].weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before,a['projection'][-1].weight)


def test_missing_and_zero_weight_are_not_zero_labels():
    a=fixture()
    assert surface_base_color_loss_v1(**(a|dict(target=None,admission_key=''))) == (None,0)
    assert surface_base_color_loss_v1(**(a|dict(weight=0))) == (None,0)
    assert not a['iris'].queries
    t=replace(a['target'],valid=torch.zeros_like(a['target'].valid))
    a['receipt_registry']['r'].update(t.tensor_hashes())
    assert surface_base_color_loss_v1(**(a|dict(target=t))) == (None,0)


@pytest.mark.parametrize('change',['rgb','stage','receipt','frame','target_grad'])
def test_receipt_and_target_fail_closed(change):
    a=fixture()
    if change=='rgb': a['target']=replace(a['target'],rgb_linear=a['target'].rgb_linear+.01)
    if change=='stage': a['binding']=replace(a['binding'],stage='E_STRUCTURAL')
    if change=='receipt': a['receipt_registry']={}
    if change=='frame': a['binding']=replace(a['binding'],frame_qualification_sha256='b'*64)
    if change=='target_grad': a['target']=replace(a['target'],rgb_linear=a['target'].rgb_linear.requires_grad_())
    with pytest.raises(ValueError,match='RSS_BASE_COLOR_'):
        surface_base_color_loss_v1(**a)
    assert not a['iris'].queries


def test_unowned_projection_fails():
    a=fixture()
    with pytest.raises(ValueError,match='OPTIMIZER_OWNER'):
        assert_base_color_optimizer_owner_v1(a['projection'],torch.optim.SGD(a['iris'].parameters(),lr=.1))


def test_low_precision_carrier_preserves_fp32_query_coordinates():
    a = fixture()
    a['scene_triplanes'] = nn.Parameter(a['scene_triplanes'].detach().bfloat16())
    loss,n = surface_base_color_loss_v1(**a)
    assert n == 2
    assert a['iris'].queries[0].dtype == torch.float32
    assert torch.equal(a['iris'].queries[0],a['target'].query_xyz[:,:2])
    loss.backward()
    assert a['scene_triplanes'].grad is not None
