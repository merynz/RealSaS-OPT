from __future__ import annotations

import pytest
import torch

from models.rss_vnext.humanoid_tailorrig_geodesic_skin_v1 import (
    HumanoidReciprocalChainBoneSkinV1,
    surface_bone_segment_geodesic_v1,
)


@pytest.fixture(autouse=True)
def cpu_seed():
    torch.manual_seed(651)
    torch.set_num_threads(1)


def _mesh():
    xyz=torch.tensor([
        [0.,0.,0.],[1.,0.,0.],[1.,1.,0.],[0.,1.,0.],
        [0.,0.,4.],[1.,0.,4.],[1.,1.,4.],[0.,1.,4.],
    ])
    faces=torch.tensor([
        [0,1,2],[0,2,3],[4,5,6],[4,6,7],
    ],dtype=torch.long)
    bones=torch.tensor([
        [0.1,0.1,0.],[0.1,0.1,4.],
    ])
    return xyz,faces,bones


def test_bone_geodesic_and_soft_hard_support_share_same_mstar_components():
    xyz,faces,bones=_mesh()
    geo,components=surface_bone_segment_geodesic_v1(
        vertex_xyz=xyz,faces=faces,joint_xyz=bones,
        joint_parents=(-1,0),return_component_ids=True,
    )
    assert geo.shape==(8,2)
    assert tuple(components.tolist())==(0,0,0,0,1,1,1,1)
    assert torch.equal(geo,surface_bone_segment_geodesic_v1(
        vertex_xyz=xyz,faces=faces,joint_xyz=bones,
        joint_parents=(-1,0),
    ))
    net=HumanoidReciprocalChainBoneSkinV1(
        vertex_feature_dim=8,joint_feature_dim=8,hidden_dim=8,
        coarse_rounds=1,fine_rounds=1,chunk=3,
    )
    scores=torch.zeros(8,2)
    v=torch.randn(8,8,requires_grad=True)
    j=torch.randn(2,8)
    result=net(
        joint_logits=scores,vertex_features=v,
        joint_features=j,joint_group_ids=torch.tensor([0,1]),
        bone_geodesic=geo,vertex_component_ids=components,
    )
    assert result.shape==(8,2)
    assert torch.allclose(result.sum(dim=1),torch.ones(8),atol=1e-5)
    result[:4,0].sum().backward()
    assert net.component_query.weight.grad is not None
    assert torch.isfinite(net.component_query.weight.grad).all()
    assert net.component_query.weight.grad.abs().sum()>0.


def test_component_abi_rejects_wrong_indices_and_missing_faces():
    xyz,faces,bones=_mesh()
    geo,components=surface_bone_segment_geodesic_v1(
        vertex_xyz=xyz,faces=faces,joint_xyz=bones,
        joint_parents=(-1,0),return_component_ids=True,
    )
    net=HumanoidReciprocalChainBoneSkinV1(
        vertex_feature_dim=8,joint_feature_dim=8,hidden_dim=8,
        coarse_rounds=1,fine_rounds=1,
    )
    with pytest.raises(ValueError,match="MSTAR_DOMAIN_INVALID"):
        net(
            joint_logits=torch.zeros(8,2),
            vertex_features=torch.zeros(8,8),
            joint_features=torch.zeros(2,8),
            joint_group_ids=torch.tensor([0,1]),
            bone_geodesic=geo,
            vertex_component_ids=components[:4],
        )
