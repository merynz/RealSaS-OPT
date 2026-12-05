import numpy as np
import pytest
from tools.truth_foundry.native_reference_ray_bank_v8 import measure_rectangular_ray_bank_v8,replay_ray_bank_v8,opaque_pixel_candidates_v8


def camera():
    return dict(origin=[0,0,5],right=[1,0,0],up=[0,1,0],forward=[0,0,-1],ortho_width=4.,ortho_height=2.,clip_start=.1,clip_end=10.)


def measure(v,f,ids,**kw):
    return measure_rectangular_ray_bank_v8(v,f,ids,camera(),height=8,width=16,max_pairs=kw.get('max_pairs',10000),max_hits=10000,tie_epsilon=1e-7,chunk_pairs=19)


def fixture():
    a=np.array([[-1.3,-.8,0],[1.4,-.8,0],[0,1.1,0]],float)
    v=np.concatenate([a,a+[0,0,1],a+[0,0,1]])
    return v,np.arange(9).reshape(3,3)


def test_sorted_stack_keeps_distinct_coincident_native_addresses_and_withheld_selection():
    v,f=fixture();bank=measure(v,f,[0,1,2]);ip=bank['indptr'];pixel=4*16+8;s=slice(ip[pixel],ip[pixel+1])
    assert bank['face_ids'][s].tolist()==[1,2,0]
    assert np.allclose(bank['depth'][s],[4,4,5]) and bank['depth_tie'][4,8]
    assert replay_ray_bank_v8(bank,v,f,camera())<1e-12
    reduced=measure(v,f,[0]);ip=reduced['indptr'];s=slice(ip[pixel],ip[pixel+1])
    assert reduced['face_ids'][s].tolist()==[0] and not reduced['depth_tie'][4,8]


def test_material_unknown_is_not_background_or_owner():
    v,f=fixture();bank=measure(v,f,[0,1]);alpha=np.zeros((8,16,4),np.uint8);alpha[4,8,3]=255
    result=opaque_pixel_candidates_v8(bank,rgba=alpha,face_opaque=np.array([True,False,True]),face_semantic=np.array([0,1,2]))
    assert result['pixel_owner'][4,8]==-1 and not result['centre_candidate_known'][4,8] and not result['background_candidate'][4,8]
    result=opaque_pixel_candidates_v8(bank,rgba=alpha,face_opaque=np.ones(3,bool),face_semantic=np.array([0,1,2]))
    assert result['pixel_owner'][4,8]==1 and result['depth'][4,8]==4
    assert result['background_candidate'][0,0]


def test_budget_fails_before_expansion():
    v,f=fixture()
    with pytest.raises(ValueError,match='PAIR_BUDGET_HOLD'):measure(v,f,[0,1,2],max_pairs=1)


def test_ray_replay_catches_native_address_drift():
    v,f=fixture();bank=measure(v,f,[0,1]);bank['depth'][0]+=.01
    with pytest.raises(ValueError,match='REPLAY_DRIFT'):replay_ray_bank_v8(bank,v,f,camera())
