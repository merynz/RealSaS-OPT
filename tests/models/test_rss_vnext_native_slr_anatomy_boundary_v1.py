import numpy as np
import pytest
from tools.truth_foundry.native_trs_slr_role_binding_candidate_v1 import native_slr_anatomy_boundary_evidence_v1 as fn

def test_disjoint_classes_and_outside():
    f=np.array([[0,1,2],[1,0,3],[2,1,4],[0,2,5]],np.int64)
    q=fn(f,np.arange(3),np.array([0,1,-1]),anatomy_role_id=0)
    assert q['counts']==dict(source_open=0,anatomy_interior=0,cut_known_other=1,cut_unknown=1,cut_outside_scope=1,nonmanifold=0)
    assert not q['complete_anatomy_qualified']

def test_open_nonmanifold_and_no_anatomy():
    f=np.array([[0,1,2],[1,0,3],[0,1,4]],np.int64)
    q=fn(f,np.arange(3),np.array([0,0,1]),anatomy_role_id=0)
    assert q['counts']['nonmanifold']==1 and q['counts']['source_open']==4
    q=fn(f,np.arange(3),np.array([-1,-1,-1]),anatomy_role_id=0)
    assert sum(q['counts'].values())==0 and q['unknown_face_count']==3

def test_no_welding_and_domain():
    f=np.array([[0,1,2],[3,4,5]],np.int64)
    assert fn(f,np.arange(2),np.array([0,0]),anatomy_role_id=0)['counts']['source_open']==6
    with pytest.raises(ValueError,match='DOMAIN'):fn(f,np.array([0,0]),np.array([0,0]),anatomy_role_id=0)
