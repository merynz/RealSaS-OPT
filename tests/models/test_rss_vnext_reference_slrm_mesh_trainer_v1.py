import pytest
import torch
from models.rss_vnext.reference_slrm_field_v1 import ReferenceMeshFieldV1, ReferenceNeRFFieldV1
from models.rss_vnext.reference_slrm_mesh_trainer_v1 import (
    initialize_mesh_field_from_nerf_v1, perspective_clip_v1,
    correct_perspective_barycentrics_v1, NativeMeshConfigV1, ReferenceGridV1,
    DENSITY_THRESHOLD,
)


def test_instantmesh_density_transfer_preserves_iso_and_color():
    torch.manual_seed(8)
    nerf=ReferenceNeRFFieldV1()
    mesh=ReferenceMeshFieldV1()
    old_deform={k:v.clone() for k,v in mesh.net_deformation.state_dict().items()}
    initialize_mesh_field_from_nerf_v1(mesh,nerf.state_dict())
    planes=torch.randn(1,3,80,8,8,requires_grad=True)
    xyz=torch.rand(1,31,3)*2-1
    a,b=nerf(planes,xyz),mesh(planes,xyz)
    torch.testing.assert_close(b["field"],DENSITY_THRESHOLD-a["sigma"][...,0])
    torch.testing.assert_close(b["rgb"],a["rgb"])
    torch.testing.assert_close(b["semantic"],a["semantic"])
    for k,v in mesh.net_deformation.state_dict().items():
        torch.testing.assert_close(v,old_deform[k])
    b["field"].mean().backward()
    assert mesh.net_sdf[6].weight.grad is not None
    assert planes.grad is not None
    broken=dict(nerf.state_dict())
    broken.pop("net.6.bias")
    with pytest.raises(ValueError,match="SOURCE_KEYS"):
        initialize_mesh_field_from_nerf_v1(mesh,broken)


def test_perspective_projection_depth_and_barycentrics():
    verts=torch.tensor([[-.4,0.,-1.],[.8,0.,-2.],[0.,1.2,-3.]],requires_grad=True)
    c=torch.eye(4)
    k=torch.tensor([[1.,0.,.5],[0.,1.,.5],[0.,0.,1.]])
    clip,depth=perspective_clip_v1(verts,c,k)
    torch.testing.assert_close(clip[0,:,:2],torch.tensor([[-.8,0.],[.8,0.],[0.,.8]]))
    assert bool((clip[0,1:,2]>clip[0,:-1,2]).all())
    rast=torch.tensor([[[[1/3,1/3,1.,1.]]]])
    faces=torch.tensor([[0,1,2]])
    out=correct_perspective_barycentrics_v1(rast,faces,depth)
    torch.testing.assert_close(out[...,0],torch.full((1,1,1),6/11))
    torch.testing.assert_close(out[...,1],torch.full((1,1,1),3/11))
    out[...,0].sum().backward()
    assert verts.grad is not None and verts.grad.abs().sum()>0


def test_hole_policy_is_independent_semantic_subset():
    assert NativeMeshConfigV1(ReferenceGridV1((4,4,4)),(("cloth",),)).validate()
    with pytest.raises(ValueError,match="MESH_CONFIG"):
        NativeMeshConfigV1(ReferenceGridV1((4,4,4)),(("cloth","hair"),)).validate()
