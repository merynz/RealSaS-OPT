import numpy as np
from models.rss_vnext.experts.axis.rig_affine_frame_factor_v1 import factor_affine_frames_v1

def test_reflection_shear_and_singular_frame_preserved():
    a=np.array([[[2,.3,0],[0,1,0],[0,0,.5]],
                [[-2,.3,0],[0,1,0],[0,0,.5]],
                [[0,0,0],[0,1,0],[0,0,1]]],np.float64)
    r=factor_affine_frames_v1(a)
    assert r["factor_numeric_valid"].tolist()==[True,True,False]
    assert r["parity"].tolist()==[1,-1,0]
    assert r["legacy_proper_polar_candidate"].tolist()==[True,False,False]
    np.testing.assert_allclose((r["rotation"]@r["stretch"]@r["reflection"])[:2],a[:2],atol=1e-12)
    np.testing.assert_array_equal(r["original_affine"],a)
    assert not r["affine_runtime_qualified"] and not r["frame_supervision_admitted"]
