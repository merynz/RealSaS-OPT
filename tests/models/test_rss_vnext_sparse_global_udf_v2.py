import numpy as np
import pytest
import torch
from models.rss_vnext.adaptive_udf_band_v2 import adaptive_udf_band_v2
from models.rss_vnext.sparse_global_udf_surface_v2 import extract_sparse_global_udf_v2
from models.rss_vnext.global_udf_surface_candidate_v2 import OPEN

def test_exact_sphere_band_matches_exhaustive_grid():
    f=lambda p:abs(np.linalg.norm(p,axis=1)-.45)
    c,r=adaptive_udf_band_v2(f,depth=5,halo_cells=0)
    x=np.indices((32,32,32)).reshape(3,-1).T
    expected=x[f(-1+(x+.5)*2/32)<=np.sqrt(3)/32]
    assert set(map(tuple,c))==set(map(tuple,expected))
    assert r["center_queries"]==3145 and len(c)==1208
    assert not r["inventory_complete"]

def test_sparse_two_sheets_and_live_field_gradient():
    scene=torch.ones((1,3,4,4,4))
    shift=torch.tensor(.02,requires_grad=True)
    # Offset both sheets away from grid vertices; no source component labels.
    def field(x):return torch.minimum((x[:,2]-.45-shift).abs(),(x[:,2]+.45-shift).abs())
    cand,report=extract_sparse_global_udf_v2(scene_triplanes=scene,query_unsigned_distance=field,
        depth=4,max_queries=100000,query_chunk=256)
    assert cand.component_topology==(OPEN,OPEN)
    assert not report["inventory_complete"]
    seed=cand.tessa_seed()
    assert torch.equal(seed.faces,cand.faces)
    seed.xyz[:,:,2].mean().backward()
    assert shift.grad is not None and shift.grad.abs()>.001

def test_resource_abstain_does_not_return_partial_inventory():
    with pytest.raises(ValueError,match="RESOURCE_ABSTAIN"):
        adaptive_udf_band_v2(lambda p:abs(p[:,2]),depth=8,max_queries=100)
