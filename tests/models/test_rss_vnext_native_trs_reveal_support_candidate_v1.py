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
