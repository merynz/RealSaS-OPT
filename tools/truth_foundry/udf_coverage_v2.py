"""Bidirectional unsigned-distance diagnostics; never certifies completeness."""
from __future__ import annotations
import numpy as np


def audit_distance_probes(field_udf, mesh_udf, *, tolerance):
    f,m=np.asarray(field_udf,dtype=float),np.asarray(mesh_udf,dtype=float)
    if f.ndim!=1 or not len(f) or f.shape!=m.shape or not np.isfinite(f).all() or not np.isfinite(m).all() or (f<0).any() or (m<0).any() or not np.isfinite(tolerance) or tolerance<0:
        raise ValueError('UDF_COVERAGE_INPUT')
    delta=m-f
    missing=delta>tolerance; extra=delta < -tolerance
    return dict(probes=len(f),missing_support_probes=int(missing.sum()),extra_support_probes=int(extra.sum()),max_missing_distance=float(max(0.,delta.max())),max_extra_distance=float(max(0.,-delta.min())),tolerance=float(tolerance),status='SAMPLED_DISAGREEMENT_HOLD' if (missing|extra).any() else 'SAMPLED_AGREEMENT_ONLY',inventory_complete=False,teacher_admission=False)


def project_unsigned_probes(query, seeds, *, derivative_step, residual_tolerance, gradient_tolerance=.2):
    """For a differentiable exact UDF, x - U(x)*grad U(x) is a nearest point.
    At medial axes or unreliable neural gradients, retain a rejection mask.
    Numerical agreement at projected probes is not independent field truth.
    """
    x=np.asarray(seeds,dtype=float)
    if x.ndim!=2 or x.shape[1]!=3 or not len(x) or not np.isfinite(x).all() or not callable(query) or not np.isfinite(derivative_step) or derivative_step<=0 or not np.isfinite(residual_tolerance) or residual_tolerance<0 or not 0<gradient_tolerance<1:
        raise ValueError('UDF_PROJECTION_INPUT')
    def evaluate(p):
        d=np.asarray(query(p),dtype=float)
        if d.shape!=(len(p),) or not np.isfinite(d).all() or (d<0).any():raise ValueError('UDF_PROJECTION_FIELD')
        return d
    u=evaluate(x); basis=np.eye(3)*derivative_step
    g=np.stack([(evaluate(x+e)-evaluate(x-e))/(2*derivative_step) for e in basis],axis=1)
    norm=np.linalg.norm(g,axis=1)
    projected=x-u[:,None]*g
    residual=evaluate(projected)
    valid=(abs(norm-1)<=gradient_tolerance)&(residual<=residual_tolerance)
    # Exact zero seeds need no derivative, even where UDF is nonsmooth.
    zero=u==0
    projected[zero]=x[zero];residual[zero]=0;valid[zero]=True
    return projected,valid,dict(seeds=len(x),valid_projections=int(valid.sum()),rejected_projections=int((~valid).sum()),max_valid_residual=float(residual[valid].max()) if valid.any() else None,inventory_complete=False)


def leave_one_group_out(distances):
    """Exact sampled distance effect of deleting one group from a partition.
    Ties have zero sensitivity, never fabricated separate identity.
    Returns the maximum change per deleted group over all queries.
    """
    d=np.asarray(distances,dtype=float)
    if d.ndim!=2 or d.shape[0]<2 or not d.shape[1] or not np.isfinite(d).all() or (d<0).any():raise ValueError('UDF_OMISSION_INPUT')
    first=d.argmin(axis=0);second=np.partition(d,1,axis=0)[1];minimum=d.min(axis=0)
    effect=np.zeros(len(d),dtype=float)
    np.maximum.at(effect,first,second-minimum)
    return effect
