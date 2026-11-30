from __future__ import annotations

"""Exact affine witness decomposition, distinct from a rigid FRAME event.

A = R S F, R proper rotation, S symmetric positive stretch, F a fixed
reflection when parity is negative. The original affine remains authority.
No reflection is silently projected away and singular frames stay held.
"""
import numpy as np

def factor_affine_frames_v1(matrices,*,singular_floor=1e-12):
    a=np.asarray(matrices,dtype=np.float64)
    if (a.ndim!=3 or a.shape[1:]!=(3,3) or not len(a) or not np.isfinite(a).all()
        or not np.isfinite(singular_floor) or singular_floor<=0):
        raise ValueError("AXIS_AFFINE_DOMAIN")
    n=len(a)
    singular=np.linalg.svd(a,compute_uv=False)
    valid=singular[:,-1]>singular_floor
    parity=np.zeros(n,np.int8)
    rotation=np.zeros_like(a);stretch=np.zeros_like(a);reflection=np.zeros_like(a)
    error=np.zeros(n,np.float64)
    for i in np.flatnonzero(valid):
        det_sign=np.linalg.slogdet(a[i])[0]
        if det_sign==0:
            valid[i]=False;continue
        f=np.diag([det_sign,1.,1.])
        x=a[i]@f
        u,s,vh=np.linalg.svd(x)
        r=u@vh;h=vh.T@np.diag(s)@vh
        e=np.linalg.norm(r@h@f-a[i])/max(np.linalg.norm(a[i]),1e-30)
        if (np.linalg.det(r)<=0 or not np.allclose(r.T@r,np.eye(3),atol=1e-10,rtol=0)
            or np.linalg.eigvalsh(h).min()<=0 or e>1e-10):
            valid[i]=False;continue
        parity[i]=int(det_sign);rotation[i]=r;stretch[i]=h;reflection[i]=f;error[i]=e
    return dict(original_affine=a.copy(),factor_numeric_valid=valid,parity=parity,
        rotation=rotation,stretch=stretch,reflection=reflection,singular_values=singular,
        relative_reconstruction_error=error,
        legacy_proper_polar_candidate=valid&(parity==1),
        affine_runtime_qualified=False,frame_supervision_admitted=False)
