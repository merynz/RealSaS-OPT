import numpy as np
import pytest
from tools.truth_foundry.native_trs_reveal_support_candidate_v1 import (
    classify_reveal_centres_v1,STATES)


def fixture():
    # Eight rays: empty, retained, unresolved foreground, guaranteed reveal,
    # unresolved nearer retained candidate, no retained hit, tie, parallel.
    rays=[[],[2],[1,2],[0,2],[0,1,2],[0],[0,2],[0,2]]
    ip=np.r_[0,np.cumsum([len(r) for r in rays])]
    ids=np.array(sum(rays,[]),np.int64)
    z=np.concatenate([np.arange(1,len(r)+1,dtype=float) for r in rays])
    z[ip[6]+1]=z[ip[6]]
    return dict(height=1,width=8,indptr=ip,face_ids=ids,depth=z,
        depth_tie=np.array([[False]*6+[True,False]]),
        parallel_uncertain=np.array([[False]*7+[True]]))


def test_reveal_support_never_skips_unresolved_nearer_hit():
    b=np.array([[0,0],[1,2],[2,2]],np.int64)
    r=classify_reveal_centres_v1(fixture(),b,level=2)
    assert r["state"].tolist()==[[0,1,2,3,4,5,6,6]]
    assert r["revealed_face_id"].tolist()==[[-1,-1,-1,2,-1,-1,-1,-1]]
    assert r["counts"][STATES[5]]==1
    assert sum(r["counts"].values())==8
    assert r["teacher_admission"] is False and r["pixel_footprint_qualified"] is False


def test_nested_levels_are_not_semantic_roles():
    b=np.array([[0,0],[1,2],[2,2]],np.int64)
    r=classify_reveal_centres_v1(fixture(),b,level=1)
    assert r["state"].tolist()==[[0,1,1,3,3,5,6,6]]
    assert r["revealed_face_id"][0,4]==1
    b[1]=[2,1]
    with pytest.raises(ValueError,match="RAY_DOMAIN"):
        classify_reveal_centres_v1(fixture(),b,level=1)


def test_ray_bank_out_of_order_rejected():
    b=np.array([[0,0],[1,2],[2,2]],np.int64)
    ray=fixture();ray["depth"][ray["indptr"][3]]=99.
    with pytest.raises(ValueError,match="RAY_ORDER"):
        classify_reveal_centres_v1(ray,b,level=2)


def test_reveal_camera_alternatives_not_orientation_truth():
    from tools.truth_foundry.native_trs_reveal_support_candidate_v1 import reveal_camera_bank_candidate_v1
    from tools.truth_foundry.native_upright_observation_camera_v1 import build_source_upright_camera_bank_candidate_v1
    from tools.truth_foundry.native_observation_camera_transport_v1 import transport_observation_cameras_v1
    t=np.deg2rad(23.)
    R=np.array([[np.cos(t),-np.sin(t),0.],[np.sin(t),np.cos(t),0.],[0.,0.,1.]])
    world=np.array([[-1.,0.,-.2],[1.,2.,.1],[.5,1.,.7],[-.2,.7,-1.]])
    origin=np.array([.3,.8,-.1]);scale=2.
    x=(world-origin)@R/scale
    args=dict(frame_rotation=R,source_axes="RH_Y_UP")
    actual=reveal_camera_bank_candidate_v1(x,**args,camera_mode="DECLARED_SOURCE_UP")
    source=build_source_upright_camera_bank_candidate_v1(world,R,source_axes="RH_Y_UP")
    expected=transport_observation_cameras_v1(source["cameras"],origin,R,scale)
    for got,want in zip(actual["cameras"],expected):
        for key in ("origin","right","up","forward","ortho_width","ortho_height","clip_start","clip_end"):
            np.testing.assert_allclose(got[key],want[key],atol=1e-10,rtol=0)
    np.testing.assert_allclose(actual["chart_up"],R.T@np.array([0.,1.,0.]),atol=1e-12)
    chart=reveal_camera_bank_candidate_v1(x,**args,camera_mode="ANATOMICAL_CHART_UP")
    assert chart["chart_up"]==[0.,1.,0.]
    assert chart["orientation_review_qualified"] is False and actual["orientation_review_qualified"] is False
    assert chart["ground_contact_qualified"] is False and actual["ground_contact_qualified"] is False
    with pytest.raises(ValueError,match="CAMERA_MODE_HOLD"):
        reveal_camera_bank_candidate_v1(x,**args,camera_mode="AUTO")
