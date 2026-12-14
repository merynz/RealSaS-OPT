import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from tools.truth_foundry.native_axis_clip_motion_candidate_v1 import sampled_clip_motion_v1


def _rot6(v):
    r=Rotation.from_rotvec(v).as_matrix()
    return np.concatenate((r[...,0],r[...,1]),axis=-1)[:,None,:]


def test_clip_offset_does_not_become_transition():
    r=_rot6([[0,0,0],[0,0,0],[.2,0,0],[0,1,0],[0,1,0]])
    q=sampled_clip_motion_v1(r,['default','clip:0:t:0','clip:0:t:1','clip:1:t:0','clip:1:t:1'])
    assert q['consecutive']['pairs']==[(1,2),(3,4)]
    assert q['reference']['summaries']['1.0']['spectrum'][0,1]>0
    assert np.allclose(q['consecutive']['summaries']['1.0']['spectrum'][0],[1,0,0])


def test_noncommuting_steps_preserved():
    a=Rotation.from_rotvec([.3,0,0]);b=Rotation.from_rotvec([0,.4,0])*a
    q=sampled_clip_motion_v1(_rot6([[0,0,0],[0,0,0],a.as_rotvec(),b.as_rotvec()]),['default','clip:0:t:0','clip:0:t:1','clip:0:t:2'])
    assert np.allclose(q['consecutive']['rotvec_parent'][:,0],[[.3,0,0],[0,.4,0]],atol=1e-10)
    assert q['consecutive']['summaries']['1.0']['spectrum'][0,1]>.1


def test_unexcited_is_unobserved_not_rank():
    q=sampled_clip_motion_v1(_rot6([[0,0,0]]),['default'])
    assert not q['consecutive']['summaries']['1.0']['observed'][0]
    assert q['consecutive']['pairs']==[]


def test_clip_reference_is_not_removed_from_clip():
    q=sampled_clip_motion_v1(_rot6([[0,0,0],[.1,0,0],[.2,0,0]]),['default','clip:0:t:0','clip:0:t:1'],1)
    assert q['consecutive']['pairs']==[(1,2)]


def test_duplicate_time_fails_closed():
    with pytest.raises(ValueError,match='TIME_DUPLICATE'):
        sampled_clip_motion_v1(_rot6([[0,0,0],[0,0,0],[0,0,0]]),['default','clip:0:t:0','clip:0:t:0.0'])
