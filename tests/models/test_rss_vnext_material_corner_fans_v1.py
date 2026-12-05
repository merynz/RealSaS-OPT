import pytest
import torch

from models.rss_vnext.material_corner_fans_v1 import material_corner_fans_v1


def test_multi_fan_without_splitting_vertex_or_welding():
    f = torch.tensor([[0,1,2],[2,1,3],[0,4,5]])
    original = f.clone()
    r = material_corner_fans_v1(f,7)
    assert torch.equal(f,original)
    assert r.vertex_fan_counts.tolist() == [2,1,1,1,1,1,0]
    assert r.corner_fan_ids[0,0] != r.corner_fan_ids[2,0]
    assert r.corner_fan_ids[0,1] == r.corner_fan_ids[1,1]
    assert r.corner_fan_ids[0,2] == r.corner_fan_ids[1,0]
    assert r.summary()['extra_corner_fan_count'] == 1
    assert r.summary()['isolated_vertex_count'] == 1
    assert not len(r.ambiguous_edges)
    # Readdressing cannot change vertex fan multiplicity.
    p = torch.tensor([5,0,3,2,1,4,6]); inv=p.argsort()
    other=material_corner_fans_v1(inv[f[[2,0,1]]],7)
    assert torch.equal(other.vertex_fan_counts,r.vertex_fan_counts[p])


def test_ambiguous_incidence_not_silently_paired():
    f=torch.tensor([[0,1,2],[1,0,3],[0,1,4],[2,3,4],[2,3,5]])
    r=material_corner_fans_v1(f,6)
    assert r.ambiguous_edges.tolist()==[[0,1],[2,3]]
    assert r.vertex_fan_counts[0]==3
    assert r.vertex_fan_counts[1]==3
    assert r.corner_fan_ids[0,0]!=r.corner_fan_ids[1,1]
    assert r.corner_fan_ids[3,0]!=r.corner_fan_ids[4,0]


def test_duplicates_preserved_empty_and_invalid():
    f=torch.tensor([[0,1,2],[0,1,2]])
    r=material_corner_fans_v1(f,4)
    assert r.duplicate_unordered_face_count==1
    assert len(r.ambiguous_edges)==3
    assert r.vertex_fan_counts.tolist()==[2,2,2,0]
    empty=material_corner_fans_v1(torch.empty(0,3,dtype=torch.long),3)
    assert empty.vertex_fan_counts.tolist()==[0,0,0]
    with pytest.raises(ValueError,match='DOMAIN'):
        material_corner_fans_v1(torch.tensor([[0,0,2]]),3)


def test_legacy_strict_and_explicit_multifan_proposal_policy():
    from models.rss_vnext.surface_topology_context_v1 import validate_material_surface_fans_v1
    quad=torch.tensor([[0,1,2],[2,1,3]])
    assert validate_material_surface_fans_v1(quad,4)==dict(vertex_count=4,face_count=2,
        edge_count=5,boundary_edge_count=4,vertex_fan_count=4)
    f=torch.tensor([[0,1,2],[0,3,4]])
    with pytest.raises(ValueError,match='DISCONNECTED_VERTEX_FAN_HOLD'):
        validate_material_surface_fans_v1(f,5)
    assert validate_material_surface_fans_v1(f,5,allow_multiple_fans=True)['vertex_fan_count']==6
    with pytest.raises(ValueError,match='WINDING_CONFLICT_HOLD'):
        validate_material_surface_fans_v1(torch.tensor([[0,1,2],[0,1,3]]),4,allow_multiple_fans=True)


@pytest.mark.parametrize("rows,n,eligible",[
    ([[0,1,2],[2,1,3]],4,True),
    ([[0,1,2],[0,3,4]],5,True),
    ([[0,1,2],[0,3,4]],6,False),
    ([[0,1,2],[0,1,3]],4,False),
    ([[0,1,2],[2,1,0]],3,False),
    ([[0,1,2],[1,0,3],[0,1,4]],5,False),
])
def test_model_static_carrier_matches_independent_compiler(rows,n,eligible):
    from models.rss_vnext.material_corner_fans_v1 import measure_material_static_carrier_v1
    from compiler.realsas_compiler_core.canonical_component_surface_topology_v1 import measure_indexed_carrier_corner_topology_v1
    f=torch.tensor(rows);before=f.clone()
    got=measure_material_static_carrier_v1(f,n)
    independent=measure_indexed_carrier_corner_topology_v1(rows,n)
    assert got["summary"]==independent["summary"]
    assert got["noncycle_boundary_fan_count"]==independent["noncycle_boundary_fan_count"]
    assert got["static_topology_eligible"] is eligible
    assert torch.equal(f,before) and not got["product_admission"]


def test_empty_model_carrier_reports_hold():
    from models.rss_vnext.material_corner_fans_v1 import measure_material_static_carrier_v1
    got=measure_material_static_carrier_v1(torch.empty(0,3,dtype=torch.long),3)
    assert not got["static_topology_eligible"]
    assert "empty_face_carrier" in got["failures"]
