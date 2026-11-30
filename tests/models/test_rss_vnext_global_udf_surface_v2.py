import pytest
import torch
from models.rss_vnext.global_udf_surface_candidate_v2 import (
    extract_global_udf_surface_v2,classify_indexed_surfaces_v2,OPEN,CLOSED,
)
from models.rss_vnext.open_udf_surface_v1 import _components

def test_global_udf_two_separate_sheets_no_count_or_slots():
    scene=torch.ones((1,3,4,4,4))
    shift=torch.tensor(.02,requires_grad=True)
    def field(x):
        return torch.minimum((x[:,2]-.5-shift).abs(),(x[:,2]+.5-shift).abs())
    candidate=extract_global_udf_surface_v2(scene_triplanes=scene,query_unsigned_distance=field,
         resolution=(12,12,12),query_chunk=256)
    candidate.validate()
    assert candidate.component_topology==(OPEN,OPEN)
    assert not candidate.inventory_complete and not candidate.signed_field_admission
    seed=candidate.tessa_seed()
    assert torch.equal(seed.faces,candidate.faces)
    assert len(seed.vertex_component_ids.unique())==2
    seed.xyz[:,:,2].mean().backward()
    assert shift.grad is not None and shift.grad.abs()>.001

def test_mixed_topology_452_closed_1_open_no_component_budget():
    base=torch.tensor([[0,2,1],[0,1,3],[1,2,3],[2,0,3]],dtype=torch.long)
    faces=torch.cat([base+4*i for i in range(452)]+[torch.tensor([[1808,1809,1810]])])
    ids=_components(1811,faces)
    kinds=classify_indexed_surfaces_v2(faces,ids)
    assert kinds==(CLOSED,)*452+(OPEN,)

def test_touching_only_at_vertex_is_not_manifold():
    faces=torch.tensor([[0,1,2],[0,3,4]])
    with pytest.raises(ValueError):
        classify_indexed_surfaces_v2(faces,_components(5,faces))
