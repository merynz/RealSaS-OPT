import numpy as np
import pytest
from models.rss_vnext.experts.axis.rig_coordinate_lattice_v1 import RigCoordinateLatticeV1

def test_core_centers_unchanged_and_tail_monotone():
    lattice=RigCoordinateLatticeV1()
    g=lattice.grid()
    assert len(g)==1024
    np.testing.assert_array_equal(g[384:640],np.linspace(-1,1,256))
    np.testing.assert_array_equal(lattice.decode(lattice.encode(g)),g)
    assert g[0]==-256 and g[-1]==256
    assert lattice.identity()!=RigCoordinateLatticeV1(extent=128).identity()

def test_no_outside_clipping_or_false_metric_admission():
    l=RigCoordinateLatticeV1()
    with pytest.raises(ValueError,match="COORDINATE_HOLD"):l.encode([257.])
    with pytest.raises(ValueError,match="TOKEN_HOLD"):l.decode([-1])
    r=l.measure([[0.,.2,-.3],[127.492,0.,0.],[300.,0.,0.]])
    assert (r["core_joints"],r["tail_joints"],r["outside_joints"])==(1,1,1)
    assert r["core_max_abs_error"]<=1/255+1e-12
    assert r["metric_qualification"] is False
