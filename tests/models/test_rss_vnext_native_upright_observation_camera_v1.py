import numpy as np
import pytest
from tools.truth_foundry.native_upright_observation_camera_v1 import (
    source_upright_basis_v1,build_source_upright_camera_bank_candidate_v1)


def test_source_up_preserves_yaw_pose_and_six_view_frustum():
    t=.41
    R=np.array([[1.,0.,0.],[0.,np.cos(t),-np.sin(t)],[0.,np.sin(t),np.cos(t)]])
    x=np.array([[-1.,0.,0.],[1.,0.,0.],[.3,1.5,.5],[.1,2.,.7]])
    original=x.copy()
    result=build_source_upright_camera_bank_candidate_v1(x,R,source_axes="RH_Y_UP")
    Q=np.array(result["observation_basis"])
    np.testing.assert_allclose(Q,np.eye(3),atol=1e-12)
    assert len(result["cameras"])==6
    for cam in result["cameras"]:
        np.testing.assert_array_equal(cam["up"],[0.,1.,0.])
        delta=x-np.array(cam["origin"])
        assert (abs(delta@cam["right"])<cam["ortho_width"]/2).all()
        assert (abs(delta@cam["up"])<cam["ortho_height"]/2).all()
    np.testing.assert_array_equal(x,original)
    assert not result["ground_contact_qualified"] and not result["teacher_admission"]
    yaw=.7
    Y=np.array([[np.cos(yaw),0,np.sin(yaw)],[0,1,0],[-np.sin(yaw),0,np.cos(yaw)]])
    np.testing.assert_allclose(source_upright_basis_v1(Y@R,source_axes="RH_Y_UP"),Y,atol=1e-12)


def test_reject_unknown_up_reflection_and_vertical_heading():
    with pytest.raises(ValueError,match="SOURCE_FRAME_HOLD"):
        source_upright_basis_v1(np.eye(3),source_axes="UNKNOWN")
    with pytest.raises(ValueError,match="SOURCE_FRAME_HOLD"):
        source_upright_basis_v1(np.diag([-1.,1.,1.]),source_axes="RH_Y_UP")
    R=np.array([[1.,0.,0.],[0.,0.,-1.],[0.,1.,0.]])
    with pytest.raises(ValueError,match="HEADING_HOLD"):
        source_upright_basis_v1(R,source_axes="RH_Y_UP")
