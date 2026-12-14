from __future__ import annotations

"""Ani4D-inspired target-local direction readout and bounded clip correction.

Direction pairs describe the SAME target rest-object frame and its desired
world directions. They are explicit evidence, not cross-actor correspondence.
The baseline is the existing retarget rotation, not identity.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from .types import QualificationError

MAX_SEQUENCE_KEYS = 64
MAX_SEQUENCE_VARIABLES = 768


def readout_direction_rotation_v1(rest, world, weights, prior, prior_weight):
    """Weighted proper orthogonal Procrustes with a full rotation prior.

    Minimize sum_i w_i ||R r_i - b_i||^2 + a ||R - R_base||_F^2.
    Positive prior regularizes an unobservable axial rotation; it does not
    establish that the prior twist is source truth.
    """
    try:
        r, b, w, p = (np.asarray(x, dtype=np.float64) for x in
                      (rest, world, weights, prior))
        a = float(prior_weight)
    except (ValueError, TypeError, OverflowError) as exc:
        raise QualificationError("MOTION_READOUT_NUMERIC_DOMAIN") from exc
    if (r.ndim != 2 or r.shape[1:] != (3,) or not 1 <= len(r) <= 32
        or b.shape != r.shape or w.shape != (len(r),)
        or p.shape != (3, 3) or not all(np.isfinite(x).all() for x in (r,b,w,p))
        or not np.isfinite(a) or not 0. < a <= 1.e4
        or np.any(w <= 0.) or np.any(w > 1.e4)
        or not np.allclose(p.T @ p, np.eye(3), atol=1.e-8, rtol=0.)
        or np.linalg.det(p) < .999999
        or not np.allclose(np.linalg.norm(r, axis=1), 1., atol=1.e-7, rtol=0.)
        or not np.allclose(np.linalg.norm(b, axis=1), 1., atol=1.e-7, rtol=0.)):
        raise QualificationError("MOTION_READOUT_DIRECTION_DOMAIN")
    H = (b.T * w) @ r + a * p
    U, s, Vt = np.linalg.svd(H)
    sign = 1. if np.linalg.det(U @ Vt) >= 0. else -1.
    R = U @ np.diag([1., 1., sign]) @ Vt
    return R, {
        "direction_rank": int(np.linalg.matrix_rank((r.T * w) @ r)),
        "cross_covariance_singular_values": s.tolist(),
        "weighted_direction_squared_error": float(np.sum(w * np.sum((r @ R.T - b)**2, axis=1))),
        "prior_weight": a,
        "unobserved_rotation_source_truth": False,
    }


def solve_bounded_sequence_v1(*, times, lower, upper, scales, frame_residual,
                              baseline_weight, temporal_weight, max_nfev):
    """Joint sparse least-squares on corrections, never smoothing source poses.

    frame_residual(i, x_i) returns dimensionless data residuals for the real
    Mechanics replay. Bounds apply to each key's native control chart.
    The caller must independently replay and reject infeasible results.
    """
    t = np.asarray(times, dtype=float)
    lo, hi, scale = (np.asarray(x, dtype=float) for x in (lower, upper, scales))
    if (t.ndim != 1 or not 2 <= len(t) <= MAX_SEQUENCE_KEYS
        or not np.isfinite(t).all() or np.any(np.diff(t) <= 0.)
        or lo.ndim != 2 or lo.shape != hi.shape or lo.shape[0] != len(t)
        or not 1 <= lo.size <= MAX_SEQUENCE_VARIABLES
        or scale.shape != (lo.shape[1],) or not np.isfinite(scale).all()
        or np.any(scale <= 0.) or not np.isfinite(lo).all() or not np.isfinite(hi).all()
        or np.any(lo >= hi) or np.any(lo > 0.) or np.any(hi < 0.)
        or not np.isfinite([baseline_weight, temporal_weight]).all()
        or not 0. < baseline_weight <= 1.e4 or not 0. < temporal_weight <= 1.e4
        or type(max_nfev) is not int or not 1 <= max_nfev <= 100):
        raise QualificationError("MOTION_SEQUENCE_REFINEMENT_DOMAIN")
    n, d = lo.shape
    dt = np.diff(t) / (t[-1] - t[0])
    if np.any(dt < 1.e-6):
        raise QualificationError("MOTION_SEQUENCE_TIME_GRID_ILL_CONDITIONED")
    lengths = [len(np.asarray(frame_residual(i, np.zeros(d)))) for i in range(n)]
    rows = sum(lengths) + n*d + (n-1)*d
    sparsity = lil_matrix((rows, n*d), dtype=np.int8)
    pos = 0
    for i, count in enumerate(lengths):
        sparsity[pos:pos+count, i*d:(i+1)*d] = 1
        pos += count
    for i in range(n*d):
        sparsity[pos+i, i] = 1
    pos += n*d
    for i in range((n-1)*d):
        sparsity[pos+i, i] = 1
        sparsity[pos+i, i+d] = 1

    def residual(flat):
        x = flat.reshape(n,d)
        z = x / scale
        data = [np.asarray(frame_residual(i, x[i]), dtype=float) for i in range(n)]
        if any(a.shape != (count,) for a,count in zip(data,lengths)):
            raise QualificationError("MOTION_SEQUENCE_RESIDUAL_DOMAIN_DRIFT")
        result = np.concatenate([*data, np.sqrt(baseline_weight)*z.ravel(),
            (np.sqrt(temporal_weight/dt)[:,None]*np.diff(z,axis=0)).ravel()])
        if not np.isfinite(result).all():
            raise QualificationError("MOTION_SEQUENCE_NONFINITE_RESIDUAL")
        return result

    zero = np.zeros(n*d)
    before = float(np.sum(residual(zero)**2))
    result = least_squares(residual, zero, bounds=(lo.ravel(), hi.ravel()),
        jac_sparsity=sparsity.tocsr(), method="trf", max_nfev=max_nfev,
        ftol=1.e-10, xtol=1.e-10, gtol=1.e-10)
    after = float(np.sum(residual(result.x)**2))
    if not result.success or not np.isfinite(after) or after > before + 1.e-10*max(1.,before):
        raise QualificationError("MOTION_SEQUENCE_OPTIMIZATION_NOT_CONVERGED")
    return result.x.reshape(n,d), {
        "policy": "JOINT_BOUNDED_CORRECTION_SEQUENCE_V1",
        "key_count": n, "variables": n*d,
        "objective_before": before, "objective_after": after,
        "correction_velocity_energy": float(np.sum(np.diff(result.x.reshape(n,d)/scale,axis=0)**2/dt[:,None])),
        "optimizer_nfev": int(result.nfev),
        "continuous_time_proven": False,
    }
