import numpy as np
import pytest
from tools.truth_foundry.native_reference_relative_motion_v1 import measure_reference_relative_motion_v1 as measure

def test_fixed_basis_invariance():
    b=np.tile(np.eye(4),(2,1,1));b[1,:3,3]=[0.,2.,0.];w=np.tile(b,(2,1,1,1));w[1,0,0,0]=1.2;w[1,1,0,3]=.4
    d=np.tile(np.eye(4),(2,1,1));d[0,0,0]=2;d[1,1,1]=3
    r=measure(b,w,[-1,0],scale=2.);q=measure(b@d,w@d,[-1,0],scale=2.)
    for k in ('actions','gram_error','edge_translation'):np.testing.assert_allclose(r[k],q[k],atol=1e-12)
    assert r['gram_error'][1,0]>.4 and r['edge_translation'][1,0]==.2
    assert not r['teacher_admission'] and not r['continuous_time_qualified']

def test_parent_motion_not_child_translation():
    b=np.tile(np.eye(4),(2,1,1));b[1,1,3]=2.;T=np.eye(4);T[:2,:2]=[[0.,-1.],[1.,0.]];T[:3,3]=[5.,2.,3.];r=measure(b,(T@b)[None],[-1,0],scale=1.)
    np.testing.assert_allclose(r['edge_translation'],0,atol=1e-12)
    np.testing.assert_allclose(r['gram_error'],0,atol=1e-12)

def test_bad_graph():
    b=np.tile(np.eye(4),(2,1,1))
    with pytest.raises(ValueError,match='CYCLE_HOLD'):measure(b,b[None],[1,0],scale=1.)

def test_invalid_affine():
    b=np.eye(4)[None];w=b[None].copy();w[0,0,0,0]=-1.
    with pytest.raises(ValueError,match='AFFINE_HOLD'):measure(b,w,[-1],scale=1.)
