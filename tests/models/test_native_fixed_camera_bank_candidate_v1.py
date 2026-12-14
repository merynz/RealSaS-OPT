import numpy as np
import pytest
from tools.truth_foundry.native_fixed_camera_bank_candidate_v1 import build_fixed_camera_bank_candidate_v1 as build

def test_complete_actor_fixed_bank():
    x=np.array([[-2,0,0],[2,1,3],[0,8,-2]],float);r=build(x,np.eye(3));c=r['cameras'];assert len(c)==6
    assert len({q['ortho_width'] for q in c})==1 and not r['front_qualified']
    for q in c:
        d=x-q['origin'];assert np.max(abs(d@q['right']))<q['ortho_width']/2
        assert np.max(abs(d@q['up']))<q['ortho_height']/2
        assert np.min(d@q['forward'])>q['clip_start'] and np.max(d@q['forward'])<q['clip_end']

def test_similarity_equivariance():
    x=np.array([[-2,0,0],[2,1,3],[0,8,-2]],float);Q=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]);t=np.array([8.,-3.,5.]);a=build(x,np.eye(3));b=build(7*x@Q.T+t,Q)
    for c,d in zip(a['cameras'],b['cameras']):
        np.testing.assert_allclose(d['origin'],7*Q@c['origin']+t,atol=1e-12)
        np.testing.assert_allclose(d['forward'],Q@c['forward'],atol=1e-12)
        assert abs(d['ortho_width']-7*c['ortho_width'])<1e-12

@pytest.mark.parametrize('R',[np.diag([-1.,1.,1.]),np.diag([2.,1.,1.]),np.full((3,3),np.nan)])
def test_bad_basis(R):
    with pytest.raises(ValueError,match='DOMAIN_HOLD'):build(np.eye(3),R)

def test_degenerate_extent():
    with pytest.raises(ValueError,match='EXTENT_HOLD'):build(np.zeros((3,3)),np.eye(3))
