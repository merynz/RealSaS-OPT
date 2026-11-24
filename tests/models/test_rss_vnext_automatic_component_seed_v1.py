import pytest
import torch
import numpy as np
from models.rss_vnext.automatic_component_seed_v1 import select_component_inventory_v1,CLOSED,OPEN
from compiler.rss_vnext.workers.rss_vnext_mesh_executor_v3 import _validate_model_hybrid_m0_boundary_v1

def test_automatic_inventory_uses_only_confident_predicted_kind():
    logits=torch.tensor([[[9.,-9.,-9.],[-9.,9.,-9.],[-9.,-9.,9.]]])
    assert select_component_inventory_v1(logits)==((0,),(1,))
    assert select_component_inventory_v1(logits[:,[0,2]])==((0,),())
    assert select_component_inventory_v1(logits[:,[1,2]])==((),(0,))
    with pytest.raises(ValueError,match="UNCERTAIN"):
        select_component_inventory_v1(torch.zeros(1,2,3))
    with pytest.raises(ValueError,match="EMPTY"):
        select_component_inventory_v1(logits[:,2:])
    with pytest.raises(ValueError,match="CAPACITY"):
        select_component_inventory_v1(logits[:,1:2].expand(1,16,3))

def test_component_court_rechecks_closed_and_open_without_semantic_layers():
    tetra=np.array([[0,2,1],[0,3,2],[0,1,3],[1,2,3]])
    faces=np.concatenate([tetra,np.array([[4,5,6]])])
    ids=np.array([0,0,0,0,1,1,1])
    args=dict(original_faces=faces,original_vertex_components=ids,
        original_vertex_layers=ids,layer_count=2,component_inventory_mode=True)
    assert _validate_model_hybrid_m0_boundary_v1(**args,component_kinds=[CLOSED,OPEN])=={
        "closed":1,"open":1,"open_boundary_edges":3}
    with pytest.raises(RuntimeError,match="SIGNED_SHELL_OPEN"):
        _validate_model_hybrid_m0_boundary_v1(**args,component_kinds=[CLOSED,CLOSED])
    assert _validate_model_hybrid_m0_boundary_v1(
        original_faces=tetra,original_vertex_components=ids[:4],
        original_vertex_layers=ids[:4],layer_count=1,
        component_kinds=[CLOSED],component_inventory_mode=True,
    )["closed"]==1
