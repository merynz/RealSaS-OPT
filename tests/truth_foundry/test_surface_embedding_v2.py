import numpy as np
import pytest
import trimesh
from tools.truth_foundry.surface_embedding_v2 import inspect_embedding,winding_diagnostic
from tools.truth_foundry.global_udf_target_v2 import reduce_global_udf_v2

def test_embedding_box_winding_and_budget():
    m=trimesh.creation.box()
    r=inspect_embedding(m.vertices,m.faces)
    assert r["status"]=="EMBEDDING_DIAGNOSTIC_CLEAR" and not r["signed_field_admission"]
    assert inspect_embedding(m.vertices,m.faces,pair_budget=1)["status"]=="RESOURCE_HOLD"
    w=winding_diagnostic(np.array([[0.,0,0],[3.,0,0]]),m.vertices[m.faces])
    np.testing.assert_allclose(abs(w),[1,0],atol=1e-9)

def test_closed_topology_is_not_embedding():
    a=trimesh.creation.box(); b=trimesh.creation.box();b.apply_translation([.25,.25,.25])
    m=trimesh.util.concatenate([a,b])
    r=inspect_embedding(m.vertices,m.faces)
    assert r["status"]=="EMBEDDING_CONTACT_OR_UNCERTAINTY_HOLD"
    assert not r["signed_field_admission"]

def test_global_udf_reduction_mask_and_cardinality():
    d=np.arange(452*3,dtype=float).reshape(452,3)
    m=np.ones_like(d,dtype=bool);m[-1,1]=False
    v,ok=reduce_global_udf_v2(d,m,complete_inventory=True)
    assert ok.tolist()==[True,False,True] and v.tolist()==[0,0,2]
    with pytest.raises(ValueError,match="COMPLETE_INVENTORY"):
        reduce_global_udf_v2(d,m,complete_inventory=False)
