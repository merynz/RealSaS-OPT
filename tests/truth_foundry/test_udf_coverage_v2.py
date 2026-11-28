import numpy as np
import pytest
from tools.truth_foundry.udf_coverage_v2 import audit_distance_probes, project_unsigned_probes, leave_one_group_out

def test_missing_sheet_even_with_zero_vertex_residual():
    for gap in (.25,.0625,.015625,.00390625):
        q=np.r_[np.linspace(-.4,.4,513),-gap/2,gap/2]
        a,b=abs(q+gap/2),abs(q-gap/2)
        full=np.minimum(a,b)
        r=audit_distance_probes(full,a,tolerance=gap/10)
        assert r["status"]=="SAMPLED_DISAGREEMENT_HOLD"
        assert r["max_missing_distance"]==pytest.approx(gap)
        assert r["extra_support_probes"]==0 and not r["inventory_complete"]
        assert audit_distance_probes(a,full,tolerance=gap/10)["extra_support_probes"]>0

def test_coincident_sheets_are_not_identifiable():
    d=np.array([[0.,.3],[0.,.3]])
    assert np.array_equal(leave_one_group_out(d),[0,0])
    assert not audit_distance_probes(d.min(0),d[0],tolerance=0)["inventory_complete"]

def test_projection_rejects_medial_axis():
    f=lambda x:np.minimum(abs(x[:,2]-.05),abs(x[:,2]+.05))
    p,m,r=project_unsigned_probes(f,[[0,0,-.12],[0,0,.12],[0,0,0]],derivative_step=1e-5,residual_tolerance=1e-7)
    assert m.tolist()==[True,True,False] and np.allclose(p[:2,2],[-.05,.05])
    assert not r["inventory_complete"]

def test_omission_effect_matches_brute_force():
    d=np.random.default_rng(42).uniform(size=(452,37))
    d[1]=d[0]
    expected=np.array([(np.delete(d,i,axis=0).min(0)-d.min(0)).max() for i in range(len(d))])
    assert np.array_equal(leave_one_group_out(d),expected)
