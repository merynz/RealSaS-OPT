import numpy as np
import pytest
from tools.truth_foundry.surface_identity_court_v1 import audit_identity


def test_opposing_coincident_faces_keep_both_native_addresses():
    v=np.array([[0.,0,0],[1.,0,0],[0.,1,0]]*2)
    f=np.array([[0,1,2],[3,5,4]])
    report,witness=audit_identity(v,f,[10,20],[100,200],[{1:1.}]*6)
    assert report['opposite_face_pairs']==1
    assert report['exact_skin_mismatch_pairs']==0
    assert witness['opposite_face_pairs']==[[100,200,True]]
    assert not report['weld_authority'] and not report['teacher_admission']


def test_near_coincident_skin_disagreement_and_unknown_are_separate():
    v=np.array([[0.,0,0],[1.,0,0],[0.,1,0],[1e-9,0,0],[2.,0,0],[0.,2,0]])
    f=np.array([[0,1,2],[3,4,5]])
    r,w=audit_identity(v,f,[10,20],[100,200],[{1:1.},None,None,{2:1.},None,None])
    assert r['near_skin_mismatch_pairs']==1 and r['exact_skin_mismatch_pairs']==0
    assert w['skin_mismatch_pairs']==[[0,3,1e-9,2.]]
    r,_=audit_identity(v,f,[10,20],[100,200],[None]*6)
    assert r['unknown_weight_pairs']==1 and r['near_skin_mismatch_pairs']==0


def test_resource_hold_is_not_silent_truncation():
    v=np.array([[0.,0,0],[1.,0,0],[0.,1,0]]*3)
    f=np.arange(9).reshape(-1,3)
    with pytest.raises(ValueError,match='IDENTITY_PAIR_RESOURCE_HOLD'):
        audit_identity(v,f,[1,2,3],[4,5,6],[None]*9,pair_budget=1)
