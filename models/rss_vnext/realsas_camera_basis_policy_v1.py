"""Explicit screen basis ABI; preserve the legacy virtual convention.

The native reference chart has front observer on -Z, Y up. Screen-right
is forward cross up. Rows (right, up, inward) therefore have determinant
-1, while the 3D chart itself is right-handed. This is NOT a reflection
of the actor or permission to mirror an image.
"""
import math
import torch

LEGACY_CAMERA_BASIS_V1="LEGACY_VIRTUAL_POSITIVE_DET_13D_V1"
NATIVE_CAMERA_BASIS_V1="NATIVE_REFERENCE_PHYSICAL_SCREEN_13D_V1"
NATIVE_VIEW_ORDER_V1=("front","front_right","right","back","left","front_left")
H_VIEW_ORDER_V1=("left","front_left","front","front_right","right","back")
ANGLES={"front":0.,"front_right":45.,"right":90.,"back":180.,"left":-90.,"front_left":-45.}


def camera_basis_for_reference_pose_v1(reference_pose_policy):
    from .reference_pose_policy_v8 import NATIVE_REFERENCE_POLICY,require_reference_policy_v8
    return (NATIVE_CAMERA_BASIS_V1 if require_reference_policy_v8(reference_pose_policy)==NATIVE_REFERENCE_POLICY
        else LEGACY_CAMERA_BASIS_V1)


def native_reference_camera_bank_v1(*,view_order=NATIVE_VIEW_ORDER_V1,radius=2.,
        half_extent=1.,device="cpu",dtype=torch.float32):
    """Fixed virtual apparatus candidate, independent of native target data."""
    if (view_order not in (NATIVE_VIEW_ORDER_V1,H_VIEW_ORDER_V1)
            or not math.isfinite(radius) or not math.isfinite(half_extent)
            or radius<=0 or half_extent<=0 or dtype not in (torch.float32,torch.float64)):
        raise ValueError("NATIVE_REFERENCE_CAMERA_BANK_DOMAIN")
    rows=[]
    for name in view_order:
        a=math.radians(ANGLES[name])
        f=(-math.sin(a),0.,math.cos(a))
        r=(-math.cos(a),0.,-math.sin(a))
        rows.append([*[-radius*v for v in f],*r,0.,1.,0.,*f,half_extent])
    return torch.tensor(rows,device=device,dtype=dtype)[None]


def require_conditioning_camera_basis_v1(cameras,*,policy,view_order=H_VIEW_ORDER_V1):
    if (not isinstance(cameras,torch.Tensor) or cameras.ndim!=3 or cameras.shape[-1]!=13
            or not cameras.is_floating_point() or not bool(torch.isfinite(cameras).all())
            or not bool((cameras[...,12]>0).all())
            or policy not in (LEGACY_CAMERA_BASIS_V1,NATIVE_CAMERA_BASIS_V1)):
        raise ValueError("RSS_VNEXT_CONDITIONING_CAMERA_BASIS_DOMAIN")
    axes=cameras[...,3:12].reshape(*cameras.shape[:2],3,3).double()
    gram=axes@axes.transpose(-1,-2)
    eye=torch.eye(3,device=cameras.device,dtype=torch.float64)
    det=torch.linalg.det(axes)
    sign=-1 if policy==NATIVE_CAMERA_BASIS_V1 else 1
    if not (torch.allclose(gram,eye,atol=1e-3,rtol=0)
            and bool((sign*det>.99).all())):
        raise ValueError("RSS_VNEXT_REALSAS_CANONICAL_CAMERA_BASIS_INVALID")
    if policy==NATIVE_CAMERA_BASIS_V1:
        if cameras.shape[1]!=6 or view_order not in (NATIVE_VIEW_ORDER_V1,H_VIEW_ORDER_V1):
            raise ValueError("NATIVE_REFERENCE_CAMERA_ORDER")
        expected=native_reference_camera_bank_v1(view_order=view_order,device=cameras.device,
            dtype=torch.float64)
        if not torch.allclose(axes,expected[...,3:12].reshape(1,6,3,3).expand_as(axes),atol=1e-5,rtol=0):
            raise ValueError("NATIVE_REFERENCE_CAMERA_VIEW_BASIS_DRIFT")
        x=cameras.double()
        f=x[...,9:12]
        radius=-(x[...,:3]*f).sum(-1)
        if (not bool((radius>0).all())
                or not torch.allclose(x[...,:3],-radius[...,None]*f,atol=1e-5,rtol=0)
                or not torch.allclose(radius,radius[:,:1].expand_as(radius),atol=1e-5,rtol=0)
                or not torch.allclose(x[...,12],x[:,:1,12].expand_as(x[...,12]),atol=1e-5,rtol=0)):
            raise ValueError("NATIVE_REFERENCE_CAMERA_GRID_CENTER_DRIFT")
    return cameras
