import numpy as np
import pytest
from tools.truth_foundry.native_alpha_centre_candidate_v1 import compose_native_alpha_centres_v1


def _bank():
    return dict(height=1,width=4,indptr=np.array([0,3,5,5,6]),
        face_ids=np.arange(6),depth=np.array([1.,2.,3.,1.,1.,1.]),
        barycentric=np.tile([.5,.25,.25],(6,1)),
        depth_tie=np.array([[False,True,False,False]]),
        parallel_uncertain=np.array([[False,False,False,True]]))


def test_transparent_front_and_multiple_contributions():
    b=_bank()
    r=compose_native_alpha_centres_v1(b,hit_alpha=[0.,.25,.5,1.,1.,1.],tie_epsilon=1e-8)
    assert r["hit_contribution"].tolist()==[0.,.25,.375,0.,0.,0.]
    assert r["centre_alpha"].tolist()==[[.625,0.,0.,0.]]
    assert r["centre_known"].tolist()==[[True,False,True,False]]
    assert not r["teacher_admission"] and not r["pixel_footprint_qualified"]


def test_bad_alpha_order_and_forged_tie_rejected():
    b=_bank()
    for a in ([0.,.25,1.1,1.,1.,1.],[0.,np.nan,.5,1.,1.,1.]):
        with pytest.raises(ValueError,match="DOMAIN"):
            compose_native_alpha_centres_v1(b,hit_alpha=a,tie_epsilon=1e-8)
    b["depth_tie"][0,1]=False
    with pytest.raises(ValueError,match="DOMAIN"):
        compose_native_alpha_centres_v1(b,hit_alpha=np.ones(6),tie_epsilon=1e-8)
