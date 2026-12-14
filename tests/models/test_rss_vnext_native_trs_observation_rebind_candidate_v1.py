import numpy as np
import pytest
from tools.truth_foundry.native_fixed_camera_bank_candidate_v1 import build_fixed_camera_bank_candidate_v1
from tools.truth_foundry.native_observation_camera_transport_v1 import transport_observation_cameras_v1
from tools.truth_foundry.native_trs_observation_rebind_candidate_v1 import transport_retained_observation_v1


def fixture():
    t=.42
    R=np.array([[np.cos(t),-np.sin(t),0.],[np.sin(t),np.cos(t),0.],[0.,0.,1.]])
    o=np.array([.5,1.,-.7]);scale=2.7
    y=np.array([[-1.,-.8,-.3],[.4,1.5,.8],[.2,.3,-.6],[-.4,.2,.9]])
    x=y@R.T*scale+o
    c=build_fixed_camera_bank_candidate_v1(y,np.eye(3))["cameras"]
    source=transport_observation_cameras_v1(c,-o@R/scale,R.T,1./scale)
    return x,y,source,c,dict(origin=o,rotation=R,scale=scale,height=512,width=512)


def test_retained_observation_similarity_exact_projection():
    x,y,old,new,kw=fixture()
    result=transport_retained_observation_v1(x,y,old,new,**kw)
    assert result["chart_max_l2"]<1e-12
    assert result["pixel_projection_max_abs"]<1e-10
    assert result["normal_basis_max_abs"]<1e-12
    assert result["depth_max_abs"]<1e-12
    assert result["camera_max_abs"]<1e-12


def test_camera_shift_and_pose_drift_hold():
    x,y,old,new,kw=fixture()
    import copy
    bad=copy.deepcopy(new);bad[0]["origin"][0]+=.0001
    with pytest.raises(ValueError,match="CAMERA_DRIFT"):
        transport_retained_observation_v1(x,y,old,bad,**kw)
    bad=y.copy();bad[0,0]+=.0001
    with pytest.raises(ValueError,match="CHART_GEOMETRY"):
        transport_retained_observation_v1(x,bad,old,new,**kw)


def test_camera_order_must_not_be_relabelled():
    x,y,old,new,kw=fixture()
    with pytest.raises(ValueError,match="CAMERA_ORDER"):
        transport_retained_observation_v1(x,y,old,new[::-1],**kw)
