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
    # One factorization owner: reuse the AXIS numeric witness instead of
    # maintaining a second SVD/reflection convention in the foundry.
    from models.axis.rig_affine_frame_factor_v1 import factor_affine_frames_v1
    fact=factor_affine_frames_v1(a)
    sv=fact["singular_values"]
    valid=fact["factor_numeric_valid"]&(sv[:,-1]/np.maximum(sv[:,0],1e-300)>1e-10)
    parity=fact["parity"]<0
    r=fact["rotation"].copy();s=fact["stretch"].copy();f=fact["reflection"].copy()
    r[~valid]=0.;s[~valid]=0.;f[~valid]=0.
    err=fact["relative_reconstruction_error"][valid]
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
