import numpy as np
import pytest
try:
    from tools.truth_foundry.first97_direct_surface_color_candidate_v1 import sample_addresses, compatible, pinned
except ModuleNotFoundError as e:
    if e.name not in ('tools','tools.truth_foundry'): raise
    from first97_direct_surface_color_candidate_v1 import sample_addresses, compatible, pinned


def test_coverage_and_reproducibility():
    faces=np.arange(11); area=np.arange(1,12,dtype=float)
    f,b=sample_addresses(faces,area,64,7)
    f2,b2=sample_addresses(faces,area,64,7)
    assert len(f)==64 and set(f)==set(faces)
    assert np.array_equal(f,f2) and np.array_equal(b,b2)
    assert (b>0).all() and np.allclose(b.sum(1),1,atol=1e-6)


def test_budget_smaller_than_faces():
    f,b=sample_addresses(np.arange(20),np.ones(20),3,7)
    assert len(f)==len(set(f))==3 and b.shape==(3,3)


def test_no_face_and_bad_budget():
    f,b=sample_addresses(np.empty(0,int),np.empty(0),3,7)
    assert len(f)==0 and b.shape==(0,3)
    with pytest.raises(ValueError,match='DIRECT_SAMPLE_DOMAIN'):
        sample_addresses(np.arange(2),np.ones(2),65537,7)


def test_cross_witness_conflict():
    x=np.array([[0,0,0],[1,0,0],[2,0,0]],np.float32)
    y=np.array([[0,0,0],[1,0,0]],np.float32)
    c=np.zeros((3,3),np.float32); d=np.array([[1,1,1],[0,0,0]],np.float32)
    keep,groups,hits=compatible(x,c,y,d)
    assert keep.tolist()==[False,True,True] and groups==1 and hits==2


def test_unpinned_path(tmp_path):
    root=tmp_path/'actor';root.mkdir(); outside=tmp_path/'foreign';outside.write_text('x')
    with pytest.raises(ValueError,match='DIRECT_PIN'):
        pinned(root,'../foreign',{})
