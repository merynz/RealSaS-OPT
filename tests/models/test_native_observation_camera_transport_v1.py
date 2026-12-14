import numpy as np
import pytest
from tools.truth_foundry.native_observation_camera_transport_v1 import transport_observation_cameras_v1 as transport

C=dict(view='front',origin=[0.,0.,4.],right=[1.,0.,0.],up=[0.,1.,0.],forward=[0.,0.,-1.],ortho_width=3.,ortho_height=3.,clip_start=.1,clip_end=10.)
def project(x,c):
    v=x-c['origin'];return np.stack([v@c['right']/c['ortho_width'],v@c['up']/c['ortho_height'],(v@c['forward']-c['clip_start'])/(c['clip_end']-c['clip_start'])],1)
def test_arbitrary_observation_preserved():
    x=np.random.default_rng(42).normal(size=(100,3));R=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]]);o=np.array([3.,-8.,2.]);s=17.3
    q=transport([C],o,R,s)[0];np.testing.assert_allclose(project(x,C),project((x-o)@R/s,q),atol=1e-14,rtol=0)
    assert q['ortho_width']==C['ortho_width']/s and q['clip_start']==C['clip_start']/s
    assert C['origin']==[0.,0.,4.]
@pytest.mark.parametrize('R,s',[(np.diag([-1.,1.,1.]),1.),(np.diag([2.,1.,1.]),1.),(np.eye(3),0.)])
def test_bad_frame(R,s):
    with pytest.raises(ValueError,match='FRAME_HOLD'):transport([C],[0,0,0],R,s)
@pytest.mark.parametrize('c,code',[(dict(C,right=[-1.,0.,0.]),'BASIS_HOLD'),(dict(C,clip_end=.01),'FRUSTUM_HOLD'),(dict(C,extra=True),'ADDRESS_HOLD')])
def test_bad_camera(c,code):
    with pytest.raises(ValueError,match=code):transport([c],[0,0,0],np.eye(3),1.)
def test_duplicate_view():
    with pytest.raises(ValueError,match='ADDRESS_HOLD'):transport([C,C],[0,0,0],np.eye(3),1.)
