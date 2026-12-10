"""Gauge-invariant reference-relative source motion diagnostic, not admission."""
import numpy as np


def measure_reference_relative_motion_v1(reference, worlds, parents, *, scale):
    b=np.asarray(reference,dtype=np.float64);w=np.asarray(worlds,dtype=np.float64);p=np.asarray(parents)
    if (b.ndim!=3 or b.shape[-2:]!=(4,4) or not 1<=len(b)<=4096
            or w.ndim!=4 or w.shape[1:]!=b.shape or not 1<=len(w)<=4096
            or p.shape!=(len(b),) or p.dtype.kind not in 'iu'
            or np.any((p<-1)|(p>=len(b))) or type(scale) not in (int,float)
            or not np.isfinite(scale) or scale<=0):
        raise ValueError('REFERENCE_RELATIVE_DOMAIN_HOLD')
    for j in range(len(p)):
        seen=set();k=j
        while k!=-1:
            if k in seen:raise ValueError('REFERENCE_RELATIVE_CYCLE_HOLD')
            seen.add(k);k=int(p[k])
    for a in (b,w):
        if (not np.isfinite(a).all() or not np.all(a[...,3,:]==[0.,0.,0.,1.])
                or np.any(np.linalg.det(a[...,:3,:3])<=0)):
            raise ValueError('REFERENCE_RELATIVE_AFFINE_HOLD')
    if np.any(np.linalg.cond(b[:,:3,:3])>1e8):
        raise ValueError('REFERENCE_RELATIVE_CONDITION_HOLD')
    actions=w@np.linalg.inv(b)
    a=actions[...,:3,:3];gram=np.max(abs(a.swapaxes(-1,-2)@a-np.eye(3)),axis=(-1,-2))
    ch=np.flatnonzero(p>=0);pa=p[ch]
    predicted=(actions[:,pa][...,:3,:3]@b[ch,:3,3,None])[...,0]+actions[:,pa][...,:3,3]
    offset=np.linalg.norm(w[:,ch][...,:3,3]-predicted,axis=-1)/scale
    if not np.isfinite(gram).all() or not np.isfinite(offset).all():
        raise ValueError('REFERENCE_RELATIVE_NUMERIC_HOLD')
    return dict(actions=actions,gram_error=gram,children=ch,edge_translation=offset,
                continuous_time_qualified=False,teacher_admission=False)
