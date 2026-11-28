import numpy as np
from tools.truth_foundry.surface_fidelity_v2 import measure_reference_fidelity_v2,measure_silhouette_v2

def test_missing_surface_cannot_hide_behind_small_candidate_residual():
    a=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
    b=a+np.array([0.,0.,.4])
    r=measure_reference_fidelity_v2(np.concatenate((a,b)),a,tolerance=.1,pair_budget=1)
    assert r["candidate_to_native"]["centroid_max"]==0
    np.testing.assert_allclose(r["native_to_candidate"]["centroid_max"], .4, rtol=0, atol=1e-14)
    assert r["native_to_candidate"]["area_weighted_centroid_within_tolerance"]==.5
    assert not r["product_admission"]

def test_duplicate_surfaces_not_certified_by_zero_distance_or_perfect_silhouette():
    a=np.array([[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.]]])
    r=measure_reference_fidelity_v2(a,np.concatenate((a,a)),tolerance=1e-8)
    assert r["native_to_candidate"]["centroid_max"]==0
    assert r["candidate_to_native"]["centroid_max"]==0
    assert not r["inventory_complete"]
    masks=np.ones((2,4,4),dtype=bool)
    s=measure_silhouette_v2(masks,masks)
    assert all(v["iou"]==1 for v in s["views"]) and not s["product_admission"]

def test_silhouette_reports_missing_and_extra_separately():
    a=np.array([[[True,True],[False,False]]])
    b=np.array([[[True,False],[True,False]]])
    s=measure_silhouette_v2(a,b)["views"][0]
    assert s==dict(iou=1/3,missing_pixels=1,extra_pixels=1,overlap_pixels=1)
