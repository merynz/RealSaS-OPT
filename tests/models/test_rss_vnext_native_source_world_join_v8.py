import numpy as np
import pytest
from tools.truth_foundry.native_source_world_probe_v8 import (
    evaluate_source_document, local_matrix, transport_world, compare_worlds)
from tools.truth_foundry.native_source_world_join_v8 import audit_default_world_surface_v8


def test_world_trs_and_column_major():
    a=local_matrix(dict(translation=[3,4,5],rotation=[0,0,2**-.5,2**-.5],scale=[2,3,4]))
    np.testing.assert_allclose(a,[[0,-3,0,3],[2,0,0,4],[0,0,4,5],[0,0,0,1]],atol=1e-14)
    a=np.eye(4);a[0,1]=.3;a[2,3]=7
    np.testing.assert_array_equal(local_matrix({'matrix':a.T.ravel().tolist()}),a)


def test_non_topological_forest_and_bad_graph():
    x=evaluate_source_document({'nodes':[{'translation':[1,0,0]},{'children':[0],'translation':[0,2,0]},{}]})
    np.testing.assert_array_equal(x['world'][0,:3,3],[1,2,0])
    np.testing.assert_array_equal(x['parent_ids'],[1,-1,-1])
    with pytest.raises(ValueError,match='CYCLE'):
        evaluate_source_document({'nodes':[{'children':[1]},{'children':[0]}]})
    with pytest.raises(ValueError,match='PARENT'):
        evaluate_source_document({'nodes':[{}, {'children':[0]},{'children':[0]}]})
    with pytest.raises(ValueError,match='AMBIGUOUS'):
        local_matrix({'matrix':np.eye(4).ravel().tolist(),'scale':[1,1,1]})


def test_transport_and_explicit_world_ids():
    w=np.repeat(np.eye(4)[None],2,axis=0);w[1,0,3]=1;p=np.array([-1,0])
    z=w.copy();z[:,:3,:3]*=3
    np.testing.assert_array_equal(transport_world(z,[3,3]),w)
    def check(ids,parents,world):
        return compare_worlds(measured_ids=ids,measured_parents=parents,measured_world=world,
            expected_parents=p,expected_world=w,tolerance=1e-8)[0]
    assert check([1,0],[0,-1],w[::-1])['within_tolerance']
    with pytest.raises(ValueError,match='NODE_BIJECTION'):check([0,0],p,w)
    with pytest.raises(ValueError,match='PARENT_DRIFT'):check([0,1],p[::-1],w)


def _fixture():
    m=evaluate_source_document({'nodes':[{'translation':[0,1,2]}]})
    x=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]])
    f=np.array([[0,1,2]])
    a=dict(default_world_raw=m['world'],source_local=m['local'],parent_ids=m['parent_ids'],
        palette_node_ids=np.array([0]),inverse_bind=np.eye(4)[None],bind_vertices=x,faces=f,
        indptr=np.arange(4),columns=np.zeros(3,dtype=np.int64),weights=np.ones(3))
    b={k:v.copy() for k,v in m.items()}
    report=dict(tagged=True,teacher_admission=False,objects=[dict(key='a',vertices=3,faces=1)])
    order=np.array([2,0,1]);y=x+[0,1,2]
    z=dict(a_rows=order+1,a_xyz=y[order][:,[0,2,1]]*[1,-1,1],a_faces=np.argsort(order)[f])
    return a,m,b,report,z,y


def test_real_join_basis_and_address_policy_fixture():
    a,m,b,r,z,y=_fixture()
    audit,w,ordered=audit_default_world_surface_v8(a,m,b,r,z)
    np.testing.assert_array_equal(ordered,y)
    np.testing.assert_array_equal(w,m['world'])
    assert audit['surface']['explicit_row_bijection']
    assert not audit['teacher_admission']


@pytest.mark.parametrize('mode,code',[('world','BLENDER_WORLD_HOLD'),('local','BLENDER_LOCAL_HOLD'),
    ('row','ROW_BIJECTION'),('axis','SURFACE_REPLAY_HOLD')])
def test_join_rejects_drift(mode,code):
    a,m,b,r,z,_=_fixture()
    if mode=='world':b['world'][0,0,3]+=.1
    if mode=='local':b['local'][0,0,3]+=.1
    if mode=='row':z['a_rows'][0]=z['a_rows'][1]
    if mode=='axis':z['a_xyz'][:,1]*=-1
    with pytest.raises(ValueError,match=code):audit_default_world_surface_v8(a,m,b,r,z)
