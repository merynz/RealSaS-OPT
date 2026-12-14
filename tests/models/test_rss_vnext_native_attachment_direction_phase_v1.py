import numpy as np
import pytest
from tools.truth_foundry.native_attachment_direction_phase_v1 import directed_pair_support_v1,sampled_phase_gap_v1

def test_support_side_branch_and_zero_beta():
    w=np.zeros((1,2,3,4));w[0,0,:,2]=1;w[0,1,:,3]=1;w[0,1,2]=[0,0,1,0];b=np.array([[[.5,.5,0],[.5,.5,0]]]);r=directed_pair_support_v1((-1,0,1,0),w,b)
    assert r['category'].tolist()==[[3,1,1,2]]
    w[0,1,0]=[0,0,1e-20,1];assert directed_pair_support_v1((-1,0,1,0),w,b)['category'][0,2]==3

def test_holdout_no_cross_clip_and_affine_units():
    ids=['default','clip:0:t:0','clip:0:t:1','clip:0:t:3','clip:1:t:0','clip:1:t:1'];g=np.zeros((6,1,3));g[2,0,0]=1;g[3,0,0]=3;A=np.broadcast_to(np.diag([2.,1,1]),(6,1,3,3));r=sampled_phase_gap_v1(ids,g,A,0);assert len(r['rows'])==1;assert r['rows'][0]['fixed_reference_error'][0]==2;assert r['rows'][0]['heldout_linear_error'][0]<1e-14

def test_duplicate_time_and_invalid_support():
    with pytest.raises(ValueError,match='DUPLICATE'):sampled_phase_gap_v1(['clip:0:t:1','clip:0:t:1.0'],np.zeros((2,1,3)),np.broadcast_to(np.eye(3),(2,1,3,3)),0)
    with pytest.raises(ValueError,match='DOMAIN'):directed_pair_support_v1((-1,0),np.zeros((1,2,3,2)),np.ones((1,2,3))/3)
