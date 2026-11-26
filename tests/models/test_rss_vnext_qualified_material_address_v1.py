import numpy as np
from models.rss_vnext.qualified_material_address_v1 import (
    infer_material_addresses_v1, MaterialAddressStatusV1 as S, MaterialProjectionBudgetV1,
)


def infer(v, f, x, scope='SURFACE', n=None, budget=None):
    v, f, x = np.asarray(v, float), np.asarray(f, int), np.asarray(x, float)
    return infer_material_addresses_v1(vertices=v, faces=f, points=x,
        normals=np.tile([0.,0.,1.], (len(x),1)) if n is None else np.asarray(n,float),
        distance_limit=.02,min_normal_dot=.5,source_span=1.,scope=scope,
        budget=MaterialProjectionBudgetV1() if budget is None else budget)


def test_overlapping_distinct_material_addresses_rejected():
    v=[[0,0,0],[1,0,0],[0,1,0],[0,0,0],[1,0,0],[0,1,0]]
    f=[[0,1,2],[3,4,5]]
    for order in (f,f[::-1]):
        ids,bc,s=infer(v,order,[[.2,.2,0.]])
        assert ids.tolist()==[-1] and s.tolist()==[S.AMBIGUOUS]
        assert not bc.any()


def test_near_fold_rejected_far_fold_separated():
    v=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,.001],[1,0,.001],[0,1,.001]])
    f=[[0,1,2],[3,4,5]]
    ids,_,s=infer(v,f,[[.2,.2,.0005]])
    assert ids[0]==-1 and s[0]==S.AMBIGUOUS
    v[3:,2]=.01
    ids,_,s=infer(v,f,[[.2,.2,0.]])
    assert ids[0]==0 and s[0]==S.INFERRED_LOCAL


def test_same_edge_address_is_local_for_skin_but_not_categorical_face():
    v=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0]])
    f=np.array([[0,1,2],[0,2,3]])
    p=[[.5,.5,0.]]
    for order in (f,f[::-1]):
        ids,bc,s=infer(v,order,p)
        assert s[0]==S.INFERRED_LOCAL
        np.testing.assert_allclose(bc[0] @ v[order[ids[0]]],p[0],atol=1e-12)
        ids,_,s=infer(v,order,p,scope='FACE')
        assert ids[0]==-1 and s[0]==S.AMBIGUOUS


def test_normal_missing_and_budget_are_not_negatives():
    v=[[0,0,0],[1,0,0],[0,1,0]]; f=[[0,1,2]]
    ids,_,s=infer(v,f,[[.2,.2,0.],[.2,.2,.2]],n=[[0,0,-1],[0,0,1]])
    assert ids.tolist()==[-1,-1] and s.tolist()==[S.NORMAL_MISMATCH,S.NO_SUPPORT]
    b=MaterialProjectionBudgetV1(); b.remaining=0
    ids,_,s=infer(v,f,[[.2,.2,0.]],budget=b)
    assert ids[0]==-1 and s[0]==S.RESOURCE_LIMIT


def test_unique_projection_has_valid_barycentrics():
    v=np.array([[0,0,0],[1,0,0],[0,1,0]])
    ids,bc,s=infer(v,[[0,1,2]],[[.2,.3,.001]])
    assert ids[0]==0 and s[0]==S.INFERRED_LOCAL
    np.testing.assert_allclose(bc[0],[.5,.2,.3],atol=1e-12)


def test_conflicting_exact_normal_tie_is_order_independent():
    v=[[0,0,0],[1,0,0],[0,1,0]]
    f=[[0,1,2],[0,2,1]]
    for order in (f,f[::-1]):
        ids,_,s=infer(v,order,[[.2,.2,0.]])
        assert ids[0]==-1 and s[0]==S.NORMAL_MISMATCH


def test_nearby_opposite_normal_is_ambiguous_not_unique():
    v=np.array([[0,0,0],[1,0,0],[0,1,0],
                [0,0,.0005],[1,0,.0005],[0,1,.0005]])
    f=[[0,1,2],[3,5,4]]
    for order in (f,f[::-1]):
        ids,bc,s=infer(v,order,[[.2,.2,0.]])
        assert ids[0]==-1 and s[0]==S.AMBIGUOUS and not bc.any()
    v[3:,2]=.01
    ids,_,s=infer(v,f,[[.2,.2,0.]])
    assert ids[0]==0 and s[0]==S.INFERRED_LOCAL
