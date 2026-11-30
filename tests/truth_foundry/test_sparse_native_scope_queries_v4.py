import numpy as np
import pytest
from tools.truth_foundry.sparse_native_scope_queries_v4 import query_scope_distances_v4

def test_sparse_coincident_scopes_are_not_collapsed_or_top_k_pruned():
    v=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,0.],[0.,1.,0.],[1.,0.,0.]])
    f=np.array([[0,1,2],[3,4,5]])
    s=dict(triangles=f,scope_indptr=np.array([0,1,2]),scope_face_rows=np.array([0,1]),
           scope_aabb_min=np.zeros((2,3)),scope_aabb_max=np.array([[1.,1.,0.],[1.,1.,0.]]))
    q=np.array([[.2,.2,.01],[.2,.2,2.]])
    out=query_scope_distances_v4(v,s,q,band=.1,candidate_budget=1)
    assert out['query_indptr'].tolist()==[0,2,2]
    assert out['scope_ids'].tolist()==[0,1]
    np.testing.assert_allclose(out['udf_reference_units'],[.01,.01])
    assert out['evaluated_pairs']==2 and not out['teacher_admission']
    s['scope_aabb_min'][0,0]=.5
    with pytest.raises(ValueError,match='BOUNDS_DRIFT'):
        query_scope_distances_v4(v,s,q,band=.1)
