import numpy as np
import pytest
from tools.truth_foundry.native_pose_replay_v8 import replay_native_pose_bank_v8


def fixture():
    x=np.array([[0,0,0],[1,0,0],[0,1,0]],float)
    w=np.array([[1,0],[.25,.75],[0,1]],float)
    m=np.broadcast_to(np.eye(4),(2,2,4,4)).copy()
    m[0,1,0,3]=2;m[1,1,1,1]=2
    y=np.array([[x[0],x[1]+[1.5,0,0],x[2]+[2,0,0]],
                [x[0],x[1],x[2]+[0,1,0]]])
    k=np.ones((2,3),bool)
    return x,w,m,y,k


def test_native_affine_replay_not_rigid_fk_claim():
    r=replay_native_pose_bank_v8(*fixture(),chunk=2)
    assert r['positive_influence_work']==8
    assert r['poses'][0]['maximum_l2_error']==0
    assert r['poses'][1]['rigid_linear_joint_count']==1
    assert not r['rigid_fk_qualified'] and not r['source_authority_qualified']


def test_unknown_is_not_negative_and_wrong_matrix_order_is_rejected():
    x,w,m,y,k=fixture();y[0,0]=100;k[0,0]=False
    assert replay_native_pose_bank_v8(x,w,m,y,k)['poses'][0]['known_vertices']==2
    with pytest.raises(ValueError,match='INDEPENDENT_LBS_HOLD'):
        replay_native_pose_bank_v8(x,w,m[:,::-1],y,k)


def test_work_budget_and_empty_pose_support_hold():
    x,w,m,y,k=fixture()
    with pytest.raises(ValueError,match='WORK_HOLD'):
        replay_native_pose_bank_v8(x,w,m,y,k,max_work=1)
    k[0]=False
    with pytest.raises(ValueError,match='DOMAIN'):
        replay_native_pose_bank_v8(x,w,m,y,k)
