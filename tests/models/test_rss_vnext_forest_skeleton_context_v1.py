import pytest
import torch
from models.rss_vnext.skeleton_topological_chains_v1 import skeleton_topological_chains_v1
from models.rss_vnext.hierarchical_skeleton_encoder_v1 import HierarchicalSkeletonEncoderV1

def test_forest_chains_cover_edges_and_isolated_roots():
    p=(-1,0,1,-1,3,-1)
    with pytest.raises(ValueError,match="ROOT_COUNT"):
        skeleton_topological_chains_v1(p)
    graph=skeleton_topological_chains_v1(p,allow_forest=True)
    assert set(graph.paths)=={(0,1,2),(3,4),(5,)}
    assert all(graph.joint_memberships)
    assert sum(len(x)-1 for x in graph.paths)==3
    with pytest.raises(ValueError,match="DISCONNECTED_CYCLE"):
        skeleton_topological_chains_v1((-1,-1,3,2),allow_forest=True)

def test_forest_context_group_ids_are_root_local():
    torch.manual_seed(7)
    model=HierarchicalSkeletonEncoderV1(8).eval()
    p=(-1,0,-1,2,-1)
    groups=torch.zeros(5,dtype=torch.long)
    x=torch.randn(1,5,8,requires_grad=True)
    y=model(x,p,groups,allow_forest=True)
    changed=x.detach().clone()
    changed[:,2:]+=torch.randn_like(changed[:,2:])*10
    z=model(changed,p,groups,allow_forest=True)
    torch.testing.assert_close(y[:,:2],z[:,:2],rtol=0,atol=1e-6)
    y[:,:2].square().sum().backward()
    assert torch.count_nonzero(x.grad[:,2:])==0
    assert torch.count_nonzero(x.grad[:,:2])>0
