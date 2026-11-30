import numpy as np
import pytest
from tools.truth_foundry.first97_base_color_surface_candidate_v1 import select_queries, read, sha


def test_conflicts_removed_before_budget():
    x=np.array([[0,0,0],[0,0,0],[1,0,0],[1,0,0],[0,1,0]],np.float32)
    rgb=np.array([[0,0,0],[1,1,1],[.2,.2,.2],[.2,.2,.2],[.3,.3,.3]],np.float32)
    ix,r=select_queries(x,rgb,np.arange(5),5)
    assert set(ix)=={2,4}
    assert r['exact_conflicting_groups']==1 and r['exact_conflicting_hits']==2


def test_face_coverage_before_density():
    x=np.arange(30,dtype=np.float32).reshape(-1,3)
    face=np.array([0]*8+[1,2]); rgb=np.zeros_like(x)
    ix,_=select_queries(x,rgb,face,3)
    assert set(face[ix])=={0,1,2}
    assert np.array_equal(ix,select_queries(x,rgb,face,3)[0])


def test_empty_is_not_negative_teacher():
    ix,r=select_queries(np.empty((0,3),np.float32),np.empty((0,3),np.float32),np.empty(0,np.int64),10)
    assert len(ix)==r['unique_compatible_points']==0


def test_hash_drift(tmp_path):
    p=tmp_path/'receipt.json'; p.write_text('{}'); h=sha(p)
    assert read(p,h)=={}
    p.write_text('{"changed":true}')
    with pytest.raises(ValueError,match='HASH_DRIFT'):
        read(p,h)
