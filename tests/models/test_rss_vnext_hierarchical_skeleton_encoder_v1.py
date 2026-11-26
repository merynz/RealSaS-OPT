import pytest
import torch
from models.rss_vnext.skeleton_topological_chains_v1 import skeleton_topological_chains_v1
from models.rss_vnext.hierarchical_skeleton_encoder_v1 import HierarchicalSkeletonEncoderV1


def test_topological_chains_and_junctions():
    parents=(-1,0,1,2,3,2,5,2,7)
    graph=skeleton_topological_chains_v1(parents)
    assert set(graph.paths)=={(0,1,2),(2,3,4),(2,5,6),(2,7,8)}
    assert len(graph.joint_memberships[2])==4
    assert skeleton_topological_chains_v1((-1,)).paths==((0,),)
    with pytest.raises(ValueError):
        skeleton_topological_chains_v1((-1,2,1))


def test_encoder_reindex_and_gradients():
    torch.manual_seed(71)
    parents=(-1,0,1,2,3,2,5,2,7)
    groups=torch.tensor([-1,-1,0,0,0,0,0,0,0])
    net=HierarchicalSkeletonEncoderV1(8).double()
    x=torch.randn(2,9,8,dtype=torch.float64,requires_grad=True)
    y=net(x,parents,groups)
    perm=torch.tensor([6,2,4,0,8,1,3,5,7])
    inv=torch.argsort(perm)
    new_parents=tuple(-1 if parents[i]<0 else int(inv[parents[i]]) for i in perm.tolist())
    z=net(x[:,perm],new_parents,groups[perm])
    torch.testing.assert_close(y,z[:,inv],atol=1e-10,rtol=1e-10)
    y.square().mean().backward()
    assert x.grad is not None
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


def test_unknown_group_is_not_a_part():
    torch.manual_seed(17)
    net=HierarchicalSkeletonEncoderV1(8)
    x=torch.randn(1,3,8)
    parents=(-1,0,0)
    torch.testing.assert_close(net(x,parents),net(x,parents,torch.full((3,),-1,dtype=torch.long)))


def test_body_only_encoder_has_no_unreachable_group_parameters():
    net=HierarchicalSkeletonEncoderV1(8,include_groups=False)
    assert not any(name.startswith("group_map.") for name,_ in net.named_parameters())
    x=torch.randn(1,4,8,requires_grad=True)
    y=net(x,(-1,0,1,1))
    y.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    with pytest.raises(ValueError,match="GROUP_CONTEXT_DISABLED"):
        net(x,(-1,0,1,1),torch.zeros(4,dtype=torch.long))


@pytest.mark.parametrize("dtype",[torch.float16,torch.bfloat16])
@pytest.mark.parametrize("groups",[False,True])
def test_hierarchy_autocast_keeps_incidence_accumulators_dtype_safe(dtype,groups):
    torch.manual_seed(73)
    net=HierarchicalSkeletonEncoderV1(8,include_groups=groups)
    x=torch.randn(1,4,8,requires_grad=True)
    group_ids=torch.tensor([-1,0,0,0]) if groups else None
    reference=net(x,(-1,0,1,1),group_ids)
    with torch.autocast(device_type="cpu",dtype=dtype):
        y=net(x,(-1,0,1,1),group_ids)
    assert y.dtype==x.dtype and torch.isfinite(y).all()
    torch.testing.assert_close(y,reference,rtol=.02,atol=.003)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
