import numpy as np
import pytest
import trimesh
from tools.truth_foundry.native_geometry_queries_v8 import measure_native_geometry_queries_v8 as measure


def test_distinct_coincident_faces_keep_distance_but_not_address():
    v=np.array([[0,0,0],[2,0,0],[0,2,0]],float);q=np.array([[.5,.5,1]])
    r=measure(np.concatenate([v,v]),np.array([[0,1,2],[3,4,5]]),q)
    assert r['udf'][0]==1 and r['tie_count'][0]==2
    assert not r['address_valid'][0] and not r['normal_valid'][0] and not r['sdf_valid'][0]
    r=measure(v,np.array([[0,1,2]]),q)
    assert np.allclose(r['barycentric'][0],[.5,.25,.25]) and r['normal_valid'][0]
    assert np.allclose(r['normal'][0],[0,0,1])


def test_closed_winding_is_negative_inside_only_when_requested():
    m=trimesh.creation.box(extents=[2,2,2]);q=np.array([[0,0,0],[3,.2,.3],[1,.2,.3]])
    r=measure(m.vertices,m.faces,q,sign=True)
    assert np.allclose(r['sdf'][:2],[-1,2]) and r['sdf_valid'].tolist()==[True,True,False]
    assert not measure(m.vertices,m.faces,q)['sdf_valid'].any()
    with pytest.raises(ValueError,match='CLOSED_SINGLE_SHELL'):
        measure(m.vertices,m.faces[:-1],q,sign=True)


def test_distance_matches_exhaustive_and_budget_holds():
    m=trimesh.creation.icosphere(subdivisions=2);q=np.random.default_rng(41).uniform(-2,2,(40,3))
    r=measure(m.vertices,m.faces,q,chunk=31)
    _,d,_=trimesh.proximity.closest_point_naive(m,q)
    assert np.max(abs(r['udf']-d))<1e-12
    with pytest.raises(ValueError,match='BOX_BUDGET'):measure(m.vertices,m.faces,q,max_box_tests=1)
    with pytest.raises(ValueError,match='TRIANGLE_BUDGET'):measure(m.vertices,m.faces,q,max_triangle_tests=1)
