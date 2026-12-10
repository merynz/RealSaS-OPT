import numpy as np
import pytest
from tools.truth_foundry.native_rigid_node_chart_v1 import plan_native_rigid_node_charts_v1 as plan


def fixture():
    local=np.tile(np.eye(4),(4,1,1));local[1,:3,3]=[1,2,3];local[2,0,0]=2;local[3,:3,3]=[3,-4,1]
    ib=np.eye(4)[None];ib[0,:3,:3]*=.1
    return [0],ib,[-1,0,1,2],local


def test_exact_nested_independent_action():
    pal,ib,par,l=fixture();p=plan(pal,ib,par,l,[3,2]);assert p['palette'].tolist()==[0,2,3]
    np.testing.assert_array_equal(p['inverse_bind'][:1],ib)
    rng=np.random.default_rng(15);x=np.r_[rng.normal(size=3),1.]
    for n,r in p['records'].items():
        assert r['source_host']==0 and r['derived_inverse_bind'] and not r['anatomical_bind_qualified']
        for _ in range(50):
            w=np.eye(4);w[:3,:]=rng.normal(size=(3,4))
            np.testing.assert_allclose(w@p['inverse_bind'][r['palette_column']]@r['chart']@x,w@x,atol=1e-12)
    assert not p['teacher_admission']


def test_reuse_existing_source_palette():
    pal,ib,par,l=fixture();p=plan(pal,ib,par,l,[0]);assert p['palette'].tolist()==[0];assert not p['records'][0]['derived_inverse_bind']


def test_no_invented_root():
    pal,ib,par,l=fixture();par[3]=-1
    with pytest.raises(ValueError,match='HOST_HOLD'):plan(pal,ib,par,l,[3])


def test_path_cycle():
    pal,ib,par,l=fixture();par[2]=3
    with pytest.raises(ValueError,match='CYCLE_HOLD'):plan(pal,ib,par,l,[3])


def test_singular_rejected():
    pal,ib,par,l=fixture();l[2,0,0]=0
    with pytest.raises(ValueError,match='AFFINE_HOLD'):plan(pal,ib,par,l,[3])
