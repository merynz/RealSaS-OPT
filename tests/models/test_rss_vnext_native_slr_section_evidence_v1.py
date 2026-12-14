import numpy as np
import pytest
from tools.truth_foundry.native_trs_slr_role_binding_candidate_v1 import native_slr_section_evidence_v1 as fn

def fixture():
    x=np.array([[-1.,0,0],[1,0,0],[0,1,0],[2,0,0],[3,0,0],[2,1,0]])
    f=np.array([[0,1,2],[3,4,5]],np.int64)
    return x,f,np.array([True,False]),np.array([[0.,0,0],[2.5,0,0],[3,0,0],[4,0,0]]),np.tile([1.,0,0],(4,1))

def test_empty_and_touch():
    q=fn(*fixture());a,b,c,d=q['rows'];assert a['selected_crossing']==1 and not a['selected_empty'];assert b['selected_empty'] and b['full_crossing']==1;assert c['full_touch']==1 and not c['full_empty'];assert d['full_empty'] and not q['complete_anatomy_qualified']

def test_all_unknown_and_no_mutation():
    x,f,m,o,n=fixture(); before=x.copy();m[:]=False;q=fn(x,f,m,o,n);assert all(r['selected_empty'] for r in q['rows']);assert np.array_equal(x,before) and not q['teacher_admission']

def test_invalid_normal_and_address():
    x,f,m,o,n=fixture();n[0]*=2
    with pytest.raises(ValueError,match='DOMAIN'):fn(x,f,m,o,n)
    n[0]/=2;f[0,0]=-1
    with pytest.raises(ValueError,match='DOMAIN'):fn(x,f,m,o,n)
