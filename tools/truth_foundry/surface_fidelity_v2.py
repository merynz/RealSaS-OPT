"""Reference-only extraction quality measurements, not source-free admission.
Source geometry enters the evaluator AFTER extraction. No source data is
passed to an inference path; diagnostic oracle benchmarks are a separate lane.
"""
from __future__ import annotations
import numpy as np
from .component_distance_measure_v2 import triangle_union_udf

def _tri(t):
    t=np.asarray(t,dtype=np.float64)
    if t.ndim!=3 or t.shape[1:]!=(3,3) or not len(t) or not np.isfinite(t).all():
        raise ValueError("SURFACE_FIDELITY_TRIANGLES")
    return t

def _summarize(d,t,tolerance):
    area=.5*np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
    valid=area>0
    if not valid.any():raise ValueError("SURFACE_FIDELITY_ZERO_AREA")
    order=np.argsort(d[valid],kind="stable")
    sorted_d=d[valid][order]; w=area[valid][order]; cumulative=np.cumsum(w)
    p95=sorted_d[min(len(w)-1,np.searchsorted(cumulative,.95*cumulative[-1]))]
    return dict(face_centroid_count=len(d),zero_area_faces=int((~valid).sum()),
        centroid_mean=float(d.mean()),centroid_p95=float(np.quantile(d,.95)),
        centroid_max=float(d.max()),area_weighted_centroid_mean=float(np.average(d[valid],weights=area[valid])),
        area_weighted_centroid_p95=float(p95),
        area_weighted_centroid_within_tolerance=float(area[d<=tolerance].sum()/area.sum()))

def measure_reference_fidelity_v2(native_triangles,candidate_triangles,*,tolerance,pair_budget=32768):
    """Both directions on face centroids; not exact Hausdorff or dense coverage.
    Native surface must use the same frame and units as candidate. Do not use
    centroids alone to qualify a surface: small holes or duplicate layers may
    remain invisible. No new admission authority is granted by this operator.
    """
    a,b=_tri(native_triangles),_tri(candidate_triangles)
    if not np.isfinite(tolerance) or tolerance<0:
        raise ValueError("SURFACE_FIDELITY_TOLERANCE")
    d_ab=triangle_union_udf(a.mean(1),b,pair_budget=pair_budget)
    d_ba=triangle_union_udf(b.mean(1),a,pair_budget=pair_budget)
    return dict(native_to_candidate=_summarize(d_ab,a,tolerance),
        candidate_to_native=_summarize(d_ba,b,tolerance),tolerance=float(tolerance),
        sampling="FACE_CENTROIDS_ONLY",inventory_complete=False,
        signed_field_admission=False,teacher_admission=False,product_admission=False)

def measure_silhouette_v2(native_masks,candidate_masks):
    a,b=np.asarray(native_masks),np.asarray(candidate_masks)
    if a.ndim!=3 or a.shape!=b.shape or not len(a) or a.dtype!=np.bool_ or b.dtype!=np.bool_:
        raise ValueError("SURFACE_FIDELITY_MASKS")
    reports=[]
    for x,y in zip(a,b):
        if not x.any():raise ValueError("SURFACE_FIDELITY_EMPTY_NATIVE_VIEW")
        shared=int((x&y).sum());missing=int((x&~y).sum());extra=int((~x&y).sum())
        reports.append(dict(iou=shared/(shared+missing+extra),missing_pixels=missing,
            extra_pixels=extra,overlap_pixels=shared))
    return dict(views=reports,coverage_complete=False,product_admission=False)
