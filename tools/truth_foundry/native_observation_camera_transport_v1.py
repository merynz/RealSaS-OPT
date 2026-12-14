"""Transport explicit observation cameras through a fixed anatomical similarity.

Does not select a front, infer anatomical landmarks, or qualify a reference.
"""
import numpy as np


def transport_observation_cameras_v1(cameras, origin, rotation, scale):
    o=np.asarray(origin,dtype=np.float64);R=np.asarray(rotation,dtype=np.float64)
    if (o.shape!=(3,) or R.shape!=(3,3) or not np.isfinite(o).all()
            or not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-7,rtol=0)
            or np.linalg.det(R)<=0 or type(scale) not in (int,float)
            or not np.isfinite(scale) or scale<=0 or not isinstance(cameras,(list,tuple)) or not cameras):
        raise ValueError('OBSERVATION_CAMERA_FRAME_HOLD')
    keys={'view','origin','right','up','forward','ortho_width','ortho_height','clip_start','clip_end'}
    result=[];seen=set()
    for c in cameras:
        if not isinstance(c,dict) or set(c)!=keys or type(c['view']) is not str or c['view'] in seen:
            raise ValueError('OBSERVATION_CAMERA_ADDRESS_HOLD')
        seen.add(c['view']);p,r,u,d=(np.asarray(c[k],dtype=np.float64) for k in ('origin','right','up','forward'))
        if any(a.shape!=(3,) or not np.isfinite(a).all() for a in (p,r,u,d)):
            raise ValueError('OBSERVATION_CAMERA_BASIS_HOLD')
        B=np.stack((r,u,-d),axis=1)
        if not np.allclose(B.T@B,np.eye(3),atol=1e-7,rtol=0) or np.linalg.det(B)<=0:
            raise ValueError('OBSERVATION_CAMERA_BASIS_HOLD')
        w,h,n,f=(c[k] for k in ('ortho_width','ortho_height','clip_start','clip_end'))
        if any(type(v) not in (int,float) or not np.isfinite(v) for v in (w,h,n,f)) or not (w>0 and h>0 and 0<n<f):
            raise ValueError('OBSERVATION_CAMERA_FRUSTUM_HOLD')
        q=dict(view=c['view'],origin=((p-o)@R/scale).tolist(),right=(r@R).tolist(),up=(u@R).tolist(),forward=(d@R).tolist(),ortho_width=w/scale,ortho_height=h/scale,clip_start=n/scale,clip_end=f/scale)
        if not np.isfinite(q['origin']+[q[k] for k in ('ortho_width','ortho_height','clip_start','clip_end')]).all():
            raise ValueError('OBSERVATION_CAMERA_NUMERIC_HOLD')
        result.append(q)
    return result
