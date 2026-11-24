from __future__ import annotations

import torch
from models.rss_vnext.animation_ready_mesh import posed_lbs_from_joint_matrices


def test_blended_transform_lbs_matches_original_values_and_all_gradients():
    torch.manual_seed(183)
    xyz=torch.randn(2,13,3,dtype=torch.double,requires_grad=True)
    weights=torch.randn(2,13,7,dtype=torch.double).softmax(-1).requires_grad_()
    matrices=torch.randn(2,5,7,4,4,dtype=torch.double,requires_grad=True)
    actual=posed_lbs_from_joint_matrices(xyz,weights,matrices)
    homogeneous=torch.cat((xyz,torch.ones_like(xyz[...,:1])),dim=-1)
    moved=torch.einsum("bpjkc,bvc->bpvjk",matrices,homogeneous)[...,:3]
    expected=torch.einsum("bvj,bpvjk->bpvk",weights,moved)
    torch.testing.assert_close(actual,expected,atol=1.e-12,rtol=1.e-12)
    inputs=(xyz,weights,matrices)
    a=torch.autograd.grad(actual.square().sum(),inputs)
    b=torch.autograd.grad(expected.square().sum(),inputs)
    for x,y in zip(a,b):
        torch.testing.assert_close(x,y,atol=1.e-10,rtol=1.e-10)


def test_native_dense_pose_domain_preserves_every_joint_and_vertex():
    # Sized regression, not a real-asset quality or GPU throughput proof.
    vertices=torch.randn(1,2049,3)
    weights=torch.zeros(1,2049,495)
    weights[...,494]=1.
    matrices=torch.eye(4).expand(1,7,495,4,4).clone()
    matrices[:,:,494,0,3]=torch.arange(7)
    result=posed_lbs_from_joint_matrices(vertices,weights,matrices)
    expected=vertices[:,None].expand(-1,7,-1,-1).clone()
    expected[...,0]+=torch.arange(7)[None,:,None]
    torch.testing.assert_close(result,expected,atol=0.,rtol=0.)
