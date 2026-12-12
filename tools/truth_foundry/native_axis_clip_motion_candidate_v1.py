"""Sampled parent-local rotation evidence, never legal DOF or FRAME authority.

Compare reference-relative, clip-start-relative and consecutive same-clip
rotation vectors. No cross-clip transition, no interpolation or rate estimate.
"""
import re
import numpy as np
from scipy.spatial.transform import Rotation
from tools.truth_foundry.native_axis_frame_motion_candidate_v1 import _rotation6d


def sampled_clip_motion_v1(rotation6d, state_ids, reference_index=0):
    R = _rotation6d(rotation6d)
    if len(state_ids) != len(R) or len(set(state_ids)) != len(R):
        raise ValueError('CLIP_MOTION_STATE_DOMAIN')
    if type(reference_index) is not int or not 0 <= reference_index < len(R):
        raise ValueError('CLIP_MOTION_REFERENCE')
    clips = {}
    for i, sid in enumerate(state_ids):
        if sid == "default":
            continue
        match = re.fullmatch(r'clip:(\d+):t:(.+)', sid)
        if not match:
            raise ValueError('CLIP_MOTION_STATE_UNSUPPORTED:' + sid)
        t = float(match[2])
        if not np.isfinite(t) or t < 0:
            raise ValueError('CLIP_MOTION_TIME')
        clips.setdefault(int(match[1]), []).append((t, i))
    starts, steps = [], []
    for rows in clips.values():
        rows.sort()
        if any(b[0] <= a[0] for a, b in zip(rows, rows[1:])):
            raise ValueError('CLIP_MOTION_TIME_DUPLICATE')
        starts.extend((rows[0][1], i) for _, i in rows[1:])
        steps.extend((a[1], b[1]) for a, b in zip(rows, rows[1:]))
    pairs = dict(reference=[(reference_index,i) for i in range(len(R)) if i != reference_index],
                 clip_start=starts, consecutive=steps)
    result = {}
    for name, p in pairs.items():
        a,b = np.asarray(p,dtype=np.int64).reshape(-1,2).T
        D = R[b] @ R[a].swapaxes(-1,-2)
        v = Rotation.from_matrix(D.reshape(-1,3,3)).as_rotvec().reshape(len(p),R.shape[1],3) if len(p) else np.empty((0,R.shape[1],3))
        reconstructed = Rotation.from_rotvec(v.reshape(-1,3)).as_matrix().reshape(D.shape) if len(p) else D
        err = float(np.max(abs(reconstructed-D))) if len(p) else 0.
        if err > 1e-10:
            raise ValueError('CLIP_MOTION_ROTATION_RECONSTRUCTION')
        angle = np.linalg.norm(v,axis=-1)
        summaries = {}
        for threshold in (.1,1.,5.):
            active = angle > np.deg2rad(threshold)
            vv = v * active[...,None]
            cov = np.einsum('sji,sjk->jik',vv,vv)
            e,U = np.linalg.eigh(cov)
            e = np.maximum(e[:,::-1],0)
            total=e.sum(-1)
            spectrum=np.divide(e,total[:,None],out=np.zeros_like(e),where=total[:,None]>0)
            # Eigenvalue fractions are diagnostics, not a rank or motion limit.
            summaries[str(threshold)] = dict(active_count=active.sum(0),spectrum=spectrum,
                moment_parent=cov, observed=total>0)
        result[name] = dict(pairs=p,rotvec_parent=v,summaries=summaries,reconstruction_max_abs=err)
    return result
