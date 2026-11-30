"""Lossless affine frame evidence; never silently relabel a reflection as SO(3)."""
from __future__ import annotations
from hashlib import sha256
import numpy as np

SCHEMA="BUSTED.NativeAffineFrameCandidate.v1"

def decompose_native_affine_v1(world):
    """A=R S F with proper R, positive-definite S, fixed parity F.

    For negative determinant choose the first canonical column reflection.
    This is a deterministic factorization convention, NOT an anatomical
    handedness judgement. Singular/ill-conditioned inputs stay held.
    """
    m=np.asarray(world)
    if (m.ndim!=3 or m.shape[1:]!=(4,4) or not len(m)
        or m.dtype.kind!="f" or not np.isfinite(m).all()
        or not np.allclose(m[:,3,:],[0.,0.,0.,1.],atol=1e-10,rtol=0)):
        raise ValueError("NATIVE_AFFINE_MATRIX_DOMAIN")
    a=m[:,:3,:3].astype(np.float64)
    u,sv,vt=np.linalg.svd(a)
    parity=np.linalg.det(u@vt)<0
    valid=(sv[:,-1]>1e-12)&(sv[:,-1]/np.maximum(sv[:,0],1e-300)>1e-10)
    f=np.repeat(np.eye(3)[None],len(a),axis=0)
    f[parity,0,0]=-1.
    r=np.zeros_like(a);s=np.zeros_like(a)
    if valid.any():
        b=a[valid]@f[valid]
        u,d,vt=np.linalg.svd(b)
        r[valid]=u@vt
        s[valid]=(vt.transpose(0,2,1)*d[:,None,:])@vt
        recovered=r[valid]@s[valid]@f[valid]
        err=np.linalg.norm(recovered-a[valid],axis=(1,2))/np.linalg.norm(a[valid],axis=(1,2))
        if (not (err<=1e-10).all()
            or not np.allclose(r[valid].transpose(0,2,1)@r[valid],np.eye(3),atol=1e-10,rtol=0)
            or not np.allclose(np.linalg.det(r[valid]),1.,atol=1e-10,rtol=0)
            or not (np.linalg.eigvalsh(s[valid])>0).all()):
            raise ValueError("NATIVE_AFFINE_RECONSTRUCTION_DRIFT")
    else:
        err=np.empty(0,np.float64)
    # Existing FRAME_6D represents proper rotation only. Reflections and
    # shear/anisotropy are preserved in this evidence, NOT encoded as R.
    diag=np.diagonal(s,axis1=1,axis2=2)
    off=s-np.eye(3)[None]*diag[:,None,:]
    denom=np.maximum(np.linalg.norm(s,axis=(1,2)),1e-300)
    shear=np.linalg.norm(off,axis=(1,2))/denom
    anisotropy=np.max(np.abs(diag-diag.mean(1,keepdims=True)),axis=1)/np.maximum(diag.max(1),1e-300)
    rotation_only=valid&~parity&(shear<=1e-6)&(anisotropy<=1e-6)
    arrays=dict(rotation=r,stretch=s,reflection=f,affine_numeric_valid=valid,
                reflected=parity,rotation_only_similarity_candidate=rotation_only,
                singular_values=sv,translation=m[:,:3,3].astype(np.float64))
    report=dict(schema=SCHEMA,source_world_sha256=sha256(
        np.ascontiguousarray(m.astype("<f8")).tobytes()).hexdigest(),
        joints=len(m),affine_numeric_valid=int(valid.sum()),reflected=int((valid&parity).sum()),
        sheared=int((valid&(shear>1e-6)).sum()),anisotropic=int((valid&(anisotropy>1e-6)).sum()),
        rotation_only_similarity_candidates=int(rotation_only.sum()),
        max_relative_reconstruction_error=float(err.max()) if len(err) else None,
        teacher_admission=False,model_batch_bound=False,affine_execution_qualified=False)
    return arrays,report
