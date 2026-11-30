"""Deterministic dyadic near-surface band, no learned cardinality.
All surviving leaf cells share the same finest grid; no adaptive T-junctions.
Pruning is only conditional on the assumed UDF error bound and 1-Lipschitz
property of the exact target. An arbitrary neural UDF cannot certify this.
"""
from __future__ import annotations
import numpy as np

OFFSETS=np.array([[x,y,z] for x in (0,1) for y in (0,1) for z in (0,1)],dtype=np.int64)


def adaptive_udf_band_v2(query,*,depth,halo_cells=1.6,assumed_abs_error=0.,max_queries=2_000_000,max_cells=1_000_000,query_chunk=8192):
    if not callable(query) or type(depth) is not int or not 1<=depth<=16 or not np.isfinite(halo_cells) or halo_cells<0 or not np.isfinite(assumed_abs_error) or assumed_abs_error<0 or any(type(n) is not int or n<1 for n in (max_queries,max_cells,query_chunk)):
        raise ValueError('ADAPTIVE_UDF_POLICY')
    # Dyadic cube centered at 0 with extent [-1,1]^3. Query the centers.
    cells=np.zeros((1,3),np.int64);queries=0;pruned=0;counts=[]
    finest=2./(2**depth);halo=halo_cells*finest
    for level in range(depth+1):
        n=2**level;step=2./n
        if len(cells)>max_cells or queries+len(cells)>max_queries:raise ValueError('ADAPTIVE_UDF_RESOURCE_ABSTAIN')
        if not len(cells):break
        distances=[]
        for start in range(0,len(cells),query_chunk):
            q=-1.+(cells[start:start+query_chunk]+.5)*step
            d=np.asarray(query(q))
            if d.shape!=(len(q),) or not np.isfinite(d).all() or (d<0).any():raise ValueError('ADAPTIVE_UDF_QUERY_DOMAIN')
            distances.append(d.astype(float,copy=False))
        d=np.concatenate(distances);queries+=len(d)
        # For an exact 1-Lipschitz UDF: every point in cell lies within
        # sqrt(3)*step/2 of center, so d(center)-radius is a lower bound.
        radius=np.sqrt(3)*step/2
        keep=d<=radius+halo+assumed_abs_error
        pruned+=int((~keep).sum());cells=cells[keep]
        counts.append(dict(level=level,kept=len(cells)))
        if level<depth:
            if len(cells)*8>max_cells or queries+len(cells)*8>max_queries:raise ValueError('ADAPTIVE_UDF_RESOURCE_ABSTAIN')
            cells=(cells[:,None]*2+OFFSETS).reshape(-1,3)
    if not len(cells):raise ValueError('ADAPTIVE_UDF_EMPTY_ABSTAIN')
    return cells,dict(depth=depth,finest_step=finest,center_queries=queries,pruned_cells=pruned,retained_cells=len(cells),halo_cells=halo_cells,assumed_abs_error=assumed_abs_error,levels=counts,coverage_condition='EXACT_TARGET_LIPSCHITZ_AND_ASSUMED_ERROR_NOT_INDEPENDENTLY_PROVED',inventory_complete=False,teacher_admission=False)
