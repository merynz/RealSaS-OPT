"""Fixed joint-local basis candidate across measured bind and pose frames.

No projection, no source graph change and no admission. The caller supplies
one existing common-input chart; this does not establish that chart's truth.
"""
import numpy as np


def measure_balanced_frame_basis_v1(inverse_bind, worlds):
    ib = np.asarray(inverse_bind, dtype=np.float64)
    w = np.asarray(worlds, dtype=np.float64)
    if (ib.ndim != 3 or ib.shape[-2:] != (4, 4) or w.ndim != 4
            or w.shape[1:] != ib.shape or not 1 <= len(w) <= 4096
            or not 1 <= len(ib) <= 4096):
        raise ValueError('BALANCED_FRAME_ADDRESS_HOLD')
    for a in (ib, w):
        if (not np.isfinite(a).all() or not np.all(a[..., 3, :] == [0., 0., 0., 1.])
                or np.any(np.linalg.det(a[..., :3, :3]) <= 0)):
            raise ValueError('BALANCED_FRAME_AFFINE_HOLD')
    b = np.linalg.inv(ib)
    # Precondition using the default world frame. This is a fixed basis change,
    # never a per-frame projection. The full affine action is retained.
    _, s, vt = np.linalg.svd(w[0, :, :3, :3])
    if np.any(s[:, -1] < 1e-12) or np.any(s[:, 0] / s[:, -1] > 1e6):
        raise ValueError('BALANCED_FRAME_CONDITION_HOLD')
    d0 = vt.swapaxes(-1, -2) @ (s[..., :, None] * vt)
    d0i = np.linalg.inv(d0)
    frames = np.concatenate([b[None, :, :3, :3], w[..., :3, :3]], axis=0) @ d0i
    gram = frames.swapaxes(-1, -2) @ frames
    # Elementwise midpoint is a candidate, not a minimax optimum or a
    # continuous-time certificate. Reject if it is not positive definite.
    metric = (gram.min(axis=0) + gram.max(axis=0)) * .5
    eig, v = np.linalg.eigh(metric)
    if np.any(eig <= 1e-12) or np.any(eig[:, -1] / eig[:, 0] > 1e12):
        raise ValueError('BALANCED_FRAME_METRIC_HOLD')
    e = (v * np.sqrt(eig)[:, None, :]) @ v.swapaxes(-1, -2)
    d = np.broadcast_to(np.eye(4), ib.shape).copy()
    d[:, :3, :3] = e @ d0
    wi = w @ np.linalg.inv(d)
    ii = d @ ib
    original, replay = w @ ib, wi @ ii
    if not np.allclose(replay, original, atol=1e-9, rtol=1e-10):
        raise ValueError('BALANCED_FRAME_ACTION_DRIFT')
    bb = np.linalg.inv(ii)
    def ge(a):
        r = a[..., :3, :3]
        return np.max(abs(r.swapaxes(-1, -2) @ r - np.eye(3)), axis=(-2, -1))
    be, we, ae = ge(bb), ge(wi), ge(original)
    return dict(gauge=d, inverse_bind=ii, worlds=wi, actions=original,
        bind_gram_error=be, world_gram_error=we, action_gram_error=ae,
        report=dict(policy='SAMPLED_CONSTANT_BALANCED_BASIS_V1',
            bind_gram_max=float(be.max()), world_gram_max=float(we.max()),
            action_gram_max=float(ae.max()),
            action_abs_max=float(np.max(abs(replay-original))),
            sampled_frame_tolerance=1e-5,
            all_sampled_frames_within_tolerance=bool(max(be.max(), we.max()) <= 1e-5),
            continuous_time_qualified=False, source_constraint_transport_qualified=False,
            teacher_admission=False))
