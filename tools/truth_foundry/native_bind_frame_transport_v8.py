"""Constant joint-local bind basis diagnostics. Never changes source authority.

Unlike per-state projection, the right polar stretch D of the bind basis
is fixed over every state. W'=W D^-1, I'=D I. Skin actions are invariant.
This does not establish a Euclidean rigid motion or a supported constraint.
"""
import numpy as np


def _affine(x):
    a = np.asarray(x, dtype=np.float64)
    if (a.ndim < 2 or a.shape[-2:] != (4, 4) or not a.size
            or not np.isfinite(a).all()
            or not np.array_equal(a[..., 3, :], np.broadcast_to([0., 0., 0., 1.], a.shape[:-2] + (4,)))
            or np.any(np.linalg.det(a[..., :3, :3]) <= 0)):
        raise ValueError("FACTORY_BIND_FRAME_AFFINE_HOLD")
    return a


def _rigid_error(a):
    r = a[..., :3, :3]
    return np.max(np.abs(r.swapaxes(-1, -2) @ r - np.eye(3)), axis=(-2, -1))


def measure_constant_bind_frame_transport_v8(inverse_bind, worlds):
    """One gauge per palette joint, from bind only; worlds are [P,J,4,4].

    The returned arrays are diagnostics, not a new source candidate. Existing
    rigid owners use 1e-5 Gram tolerance; no admission threshold is changed.
    """
    ib, w = _affine(inverse_bind), _affine(worlds)
    if ib.ndim != 3 or w.ndim != 4 or w.shape[1:] != ib.shape:
        raise ValueError("FACTORY_BIND_FRAME_ADDRESS_HOLD")
    b = np.linalg.inv(ib)
    _, s, vt = np.linalg.svd(b[:, :3, :3])
    if np.any(s[:, -1] < 1e-12) or np.any(s[:, 0] / s[:, -1] > 1e6):
        raise ValueError("FACTORY_BIND_FRAME_CONDITION_HOLD")
    d = np.broadcast_to(np.eye(4), ib.shape).copy()
    d[:, :3, :3] = vt.swapaxes(-1, -2) @ (s[:, :, None] * vt)
    di = np.linalg.inv(d)
    wi, ii = w @ di, d @ ib
    action, transformed_action = w @ ib, wi @ ii
    if not np.allclose(transformed_action, action, atol=1e-9, rtol=1e-10):
        raise ValueError("FACTORY_BIND_FRAME_ACTION_DRIFT")
    # Exact common rigid basis exists iff all W B^-1 are proper rigid;
    # the numeric per-state Gram counts below are not an exact proof.
    e = _rigid_error(wi)
    ae = _rigid_error(action)
    return dict(gauge=d, inverse_bind=ii, worlds=wi, actions=action,
        report=dict(gauge_max_abs_from_identity=float(np.max(np.abs(d-np.eye(4)))),
            bind_gram_max_abs=float(_rigid_error(np.linalg.inv(ii)).max()),
            action_max_abs_error=float(np.max(np.abs(transformed_action-action))),
            states=[dict(frame_gram_max_abs=float(x.max()),
                         frame_outside_existing_rigid_tolerance=int((x>1e-5).sum()),
                         action_gram_max_abs=float(y.max()),
                         action_outside_existing_rigid_tolerance=int((y>1e-5).sum()))
                    for x,y in zip(e,ae)],
            source_constraint_transport_qualified=False,teacher_admission=False))


def transport_bind_local_point_v8(gauge, point):
    """Local material point changes coordinates; its world position does not."""
    d = _affine(gauge); p = np.asarray(point, dtype=np.float64)
    if d.shape[:-2] + (3,) != p.shape or not np.isfinite(p).all():
        raise ValueError("FACTORY_BIND_FRAME_POINT_DOMAIN")
    return (d[..., :3, :3] @ p[..., None])[..., 0] + d[..., :3, 3]


def transport_bind_local_operator_v8(gauge, operator):
    """Conjugate a local affine operator, without asserting rigid DOF support.

    G = D^-T D^-1 is the transported original local Euclidean metric.
    A nonorthogonal D can turn a Euclidean rotation into a nonorthogonal
    matrix. Do not copy an authored angle/axis into an unqualified operator.
    """
    d, op = _affine(gauge), _affine(operator)
    if d.shape != op.shape:
        raise ValueError("FACTORY_BIND_FRAME_OPERATOR_DOMAIN")
    di = np.linalg.inv(d)
    q = d @ op @ di
    g = di[..., :3, :3].swapaxes(-1, -2) @ di[..., :3, :3]
    r = q[..., :3, :3]
    return dict(operator=q, source_metric=g,
        euclidean_gram_error=_rigid_error(q),
        transported_metric_error=np.max(np.abs(r.swapaxes(-1, -2) @ g @ r-g), axis=(-2,-1)),
        authored_operator_qualified=False)

def measure_source_unit_action_v8(inverse_bind, worlds, source_unit_transform):
    """Separate a supplied common input-unit similarity from relative affine actions.

    The transform must be source-evidenced; this numeric function does not
    establish its provenance. Only its positive scalar is applied to the
    bind input coordinates; no per-joint or per-state fit/projection is made.
    This is a diagnostic, not an admissible gauge or rigid AXIS teacher.
    """
    ib, w, t = _affine(inverse_bind), _affine(worlds), _affine(source_unit_transform)
    if ib.ndim != 3 or w.ndim != 4 or w.shape[1:] != ib.shape or t.shape != (4, 4):
        raise ValueError("FACTORY_SOURCE_UNIT_ACTION_ADDRESS_HOLD")
    scale = float(np.cbrt(np.linalg.det(t[:3, :3])))
    r = t[:3, :3] / scale
    if scale <= 1e-12 or np.max(np.abs(r.T @ r - np.eye(3))) > 3e-6:
        raise ValueError("FACTORY_SOURCE_UNIT_SIMILARITY_HOLD")
    raw = w @ ib
    c_inv = np.diag([1 / scale, 1 / scale, 1 / scale, 1.])
    normalized = raw @ c_inv
    raw_error, error = _rigid_error(raw), _rigid_error(normalized)
    singular = np.linalg.svd(normalized[..., :3, :3], compute_uv=False)
    return dict(source_unit_scale=scale, normalized_actions=normalized,
        raw_gram_error=raw_error, normalized_gram_error=error,
        normalized_singular_values=singular,
        rigid_action_support=error <= 1e-5, teacher_admission=False)
