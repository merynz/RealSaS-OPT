import numpy as np
import pytest
from models.rss_vnext.experts.axis.rig_coordinate_lattice_v1 import RigCoordinateLatticeV1
from models.rss_vnext.experts.axis.rig_coordinate_refinement_v1 import RigCoordinateRefinementV1

def test_refinement_full_domain_and_core_identity():
    grid=RigCoordinateLatticeV1().grid()
    codec=RigCoordinateRefinementV1(grid)
    x=np.r_[grid,(grid[:-1]+grid[1:])/2,np.linspace(-256.,256.,200001),
        np.random.default_rng(0).uniform(-256.,256.,200000)]
    coarse,fine=codec.encode(x)
    np.testing.assert_array_equal(coarse,RigCoordinateLatticeV1().encode(x))
    rec=codec.decode(coarse,fine)
    radius=codec.conservative_radius(coarse)
    assert np.all(np.abs(x-rec)<=radius+1e-12)
    assert radius.max()<=1./255.+1e-12
    old=(coarse>384)&(coarse<639)
    np.testing.assert_array_equal(rec[old],grid[coarse[old]])
    assert np.all(fine[old]==512)

def test_refinement_unsupported_tokens_fail_closed():
    codec=RigCoordinateRefinementV1(RigCoordinateLatticeV1().grid())
    with pytest.raises(ValueError,match="REFINEMENT_DOMAIN"):
        codec.encode(np.array([256.01]))
    with pytest.raises(ValueError,match="FINE_TOKEN"):
        codec.decode(np.array([500]),np.array([513]))
    with pytest.raises(ValueError,match="EMPTY_HALF_CELL"):
        codec.decode(np.array([1023]),np.array([513]))
    with pytest.raises(ValueError,match="EMPTY_HALF_CELL"):
        codec.decode(np.array([0]),np.array([511]))
