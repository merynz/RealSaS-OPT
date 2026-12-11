"""Source-up observation candidates; never alter the selected native pose."""
import numpy as np
from .native_fixed_camera_bank_candidate_v1 import build_fixed_camera_bank_candidate_v1

POLICY = "SOURCE_DECLARED_UP_ANATOMICAL_YAW_V1"


def source_upright_basis_v1(anatomical_basis, *, source_axes):
    """Keep source vertical; project anatomical back onto its horizon.

    RH_Y_UP is the source-coordinate convention, not measured gravity or
    evidence of physical foot contact. No fallback for singular heading.
    """
    R=np.asarray(anatomical_basis,dtype=np.float64)
    if (source_axes!="RH_Y_UP" or R.shape!=(3,3) or not np.isfinite(R).all()
            or not np.allclose(R.T@R,np.eye(3),atol=1e-7,rtol=0)
            or np.linalg.det(R)<=0):
        raise ValueError("UPRIGHT_OBSERVATION_SOURCE_FRAME_HOLD")
    up=np.array([0.,1.,0.]); back=R[:,2]-up*np.dot(up,R[:,2])
    length=float(np.linalg.norm(back))
    if length<1e-6:
        raise ValueError("UPRIGHT_OBSERVATION_HEADING_HOLD")
    back/=length; lateral=np.cross(up,back)
    return np.stack((lateral,up,back),axis=1)


def build_source_upright_camera_bank_candidate_v1(vertices, anatomical_basis, *, source_axes,margin=1.06):
    R=source_upright_basis_v1(anatomical_basis,source_axes=source_axes)
    out=build_fixed_camera_bank_candidate_v1(vertices,R,margin=margin)
    return dict(**out,policy=POLICY,observation_basis=R.tolist(),
        source_axes=source_axes,ground_contact_qualified=False)
