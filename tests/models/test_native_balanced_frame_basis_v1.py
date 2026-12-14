import numpy as np
import pytest
from tools.truth_foundry.native_balanced_frame_basis_v1 import measure_balanced_frame_basis_v1 as fit

def test_balance_exact():
    b=np.eye(4)[None];b[0,0,0]=1+7.4e-6
    w=np.repeat(np.eye(4)[None,None],3,axis=0);w[:,0,0,0]=[1.,1-1e-7,1+1e-7];w[:,0,:3,3]=[[0,0,0],[1,2,3],[4,-2,1]]
    r=fit(np.linalg.inv(b),w)
    assert r['report']['all_sampled_frames_within_tolerance']
    assert r['report']['action_gram_max']>1e-5
    assert not r['report']['teacher_admission'] and not r['report']['continuous_time_qualified']
    np.testing.assert_allclose(r['worlds']@r['inverse_bind'],w@np.linalg.inv(b),atol=1e-12)

def test_large_affine_remains_reported():
    b=np.eye(4)[None];w=np.eye(4)[None,None];w[0,0,0,0]=1.1
    r=fit(np.linalg.inv(b),w)
    assert not r['report']['all_sampled_frames_within_tolerance']
    np.testing.assert_allclose(r['worlds']@r['inverse_bind'],w@np.linalg.inv(b),atol=1e-12)

@pytest.mark.parametrize('bad', ['reflection','singular','nonfinite','row'])
def test_reject_bad_affine(bad):
    w=np.eye(4)[None,None];b=np.eye(4)[None]
    if bad=='reflection':w[0,0,0,0]=-1
    if bad=='singular':w[0,0,0,0]=0
    if bad=='nonfinite':w[0,0,0,0]=np.nan
    if bad=='row':w[0,0,3,0]=1
    with pytest.raises(ValueError,match='BALANCED_FRAME_AFFINE_HOLD'):fit(b,w)
