import pytest
import torch
from models.rss_vnext.surface_incidence_v2 import (
    split_interface_incidence_v2,require_resolved_mechanical_incidence_v2,
)


def test_three_interface_fan_preserves_geometry_and_gradients():
    xyz=torch.tensor([[[0.,0,0],[1.,0,0],[0.,1,0],[0.,0,1],[0.,-1,0]]],requires_grad=True)
    faces=torch.tensor([[0,1,2],[1,0,3],[0,1,4]])
    pairs=torch.tensor([[1,2],[2,3],[1,3]])
    c=split_interface_incidence_v2(xyz=xyz,faces=faces,face_region_pairs=pairs)
    assert torch.equal(c.parent_vertex[c.faces],faces)
    assert torch.equal(c.raw_face_region_pairs,pairs)
    assert c.xyz.shape[1]==9
    assert c.unresolved_raw_edges.tolist()==[[0,1]]
    assert c.unresolved_raw_vertices.tolist()==[0,1]
    assert c.face_component_ids.tolist()==[0,1,2]
    c.xyz.sum().backward()
    torch.testing.assert_close(xyz.grad[0,:,0],torch.tensor([3.,3.,1.,1.,1.]))
    with pytest.raises(ValueError,match="MECHANICAL_JUNCTION_AUTHORITY_HOLD"):
        require_resolved_mechanical_incidence_v2(c)


def test_same_pair_manifold_fan_remains_connected():
    xyz=torch.tensor([[[0.,0,0],[1.,0,0],[0.,1,0],[1.,1,0]]])
    faces=torch.tensor([[0,1,2],[2,1,3]])
    c=split_interface_incidence_v2(xyz=xyz,faces=faces,face_region_pairs=torch.tensor([[1,2],[2,1]]))
    assert c.xyz.shape[1]==4 and c.face_component_ids.tolist()==[0,0]
    assert not c.unresolved_raw_vertices.numel()
    assert require_resolved_mechanical_incidence_v2(c) is c


def test_same_pair_branch_rejected_not_silently_split():
    xyz=torch.tensor([[[0.,0,0],[1.,0,0],[0.,1,0],[0.,0,1],[0.,-1,0]]])
    with pytest.raises(ValueError,match="SAME_PAIR_BRANCH_HOLD"):
        split_interface_incidence_v2(xyz=xyz,faces=torch.tensor([[0,1,2],[1,0,3],[0,1,4]]),
                                    face_region_pairs=torch.tensor([[1,2],[1,2],[1,2]]))


def test_vertex_only_contact_is_not_automatic_mechanical_join():
    xyz=torch.tensor([[[0.,0,0],[1.,0,0],[0.,1,0],[-1.,0,0],[0.,-1,0]]])
    c=split_interface_incidence_v2(xyz=xyz,faces=torch.tensor([[0,1,2],[0,3,4]]),
                                face_region_pairs=torch.tensor([[1,2],[1,2]]))
    assert c.xyz.shape[1]==6 and c.unresolved_raw_vertices.tolist()==[0]
    assert c.face_component_ids.tolist()==[0,1]


def test_no_coordinate_weld_for_coincident_opposite_faces():
    xyz=torch.tensor([[[0.,0,0],[1.,0,0],[0.,1,0],[0.,0,0],[1.,0,0],[0.,1,0]]])
    faces=torch.tensor([[0,1,2],[3,5,4]])
    c=split_interface_incidence_v2(xyz=xyz,faces=faces,face_region_pairs=torch.tensor([[1,2],[1,2]]))
    assert c.xyz.shape[1]==6 and c.face_component_ids.tolist()==[0,1]
    assert torch.equal(c.parent_vertex[c.faces],faces)
    assert not c.mechanical_ownership_authority
