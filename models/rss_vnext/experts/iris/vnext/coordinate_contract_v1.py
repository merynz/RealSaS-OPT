from __future__ import annotations

"""Explicit coordinate-domain conversion for IRIS <-> TESSA evidence.

IRIS scene/query coordinates use the normalized object cube [-1, 1].
TESSA structural geometry/tokenization uses [-0.5, 0.5].

These conversions are deterministic apparatus semantics, not learned evidence.
"""

import torch

IRIS_DOMAIN_ABS_MAX_V1 = 1.0
TESSA_DOMAIN_ABS_MAX_V1 = 0.5
IRIS_TO_TESSA_SCALE_V1 = 0.5
TESSA_TO_IRIS_SCALE_V1 = 2.0
TRIPLANE_AXES_V1 = ((0,1),(0,2),(1,2))  # (column axis, row axis): XY, XZ, YZ
TRIPLANE_ADDRESS_CHANNELS_V1 = 5
TRIPLANE_ADDRESS_POLICY_V1 = "XY_XZ_YZ_BORDER_CELL_CENTER_ADDRESSED_SCENE_FP32_PROBES_V2"


def _validate_xyz(xyz: torch.Tensor, *, abs_max: float, name: str) -> None:
    if xyz.ndim < 1 or xyz.shape[-1] != 3:
        raise ValueError(f"{name}_SHAPE_INVALID")
    if not torch.is_floating_point(xyz) or not bool(torch.isfinite(xyz).all()):
        raise ValueError(f"{name}_NUMERIC_INVALID")
    if xyz.numel() and float(xyz.detach().abs().max()) > float(abs_max) + 1.0e-6:
        raise ValueError(f"{name}_DOMAIN_DRIFT")


def iris_xyz_to_tessa_v1(xyz_iris: torch.Tensor) -> torch.Tensor:
    _validate_xyz(xyz_iris, abs_max=IRIS_DOMAIN_ABS_MAX_V1, name="IRIS_XYZ")
    return xyz_iris * IRIS_TO_TESSA_SCALE_V1


def tessa_xyz_to_iris_v1(xyz_tessa: torch.Tensor) -> torch.Tensor:
    _validate_xyz(xyz_tessa, abs_max=TESSA_DOMAIN_ABS_MAX_V1, name="TESSA_XYZ")
    return xyz_tessa * TESSA_TO_IRIS_SCALE_V1


def triplane_cell_center_xy_tessa_v1(
    height: int,
    width: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return fine carrier cell centers in TESSA coordinates.

    `LocalEvidenceFieldV1.sample_triplanes` samples the carrier with
    `align_corners=False`. Therefore index i of an N-cell axis corresponds to
    IRIS coordinate ((i + 0.5) * 2/N - 1), not endpoint-linspace(-1, 1, N).
    TESSA receives the same physical positions scaled by 0.5.
    """

    if height <= 0 or width <= 0:
        raise ValueError("TRIPLANE_CELL_CENTER_SHAPE_INVALID")
    y_iris = (torch.arange(height, device=device, dtype=dtype) + 0.5) * (
        2.0 / float(height)
    ) - 1.0
    x_iris = (torch.arange(width, device=device, dtype=dtype) + 0.5) * (
        2.0 / float(width)
    ) - 1.0
    yy, xx = torch.meshgrid(y_iris, x_iris, indexing="ij")
    return torch.stack((xx, yy), dim=-1) * IRIS_TO_TESSA_SCALE_V1


def triplane_query_uv_v1(points: torch.Tensor) -> torch.Tensor:
    """[B,Q,XYZ] -> [B,3,Q,UV]; positive U is column, V is row.

    A plane's missing spatial axis is not an implicit zero-valued world
    coordinate. Plane identity is carried separately in structural memory.
    Border padding is a numerical extension, not out-of-domain source truth.
    """
    if (not isinstance(points,torch.Tensor) or points.ndim!=3
        or points.shape[-1]!=3 or min(points.shape[:2])<1
        or not torch.is_floating_point(points)
        or not bool(torch.isfinite(points).all())):
        raise ValueError("IRIS_VNEXT_TRIPLANE_QUERY_COORDINATE_INVALID")
    return torch.stack(tuple(points[...,list(axes)] for axes in TRIPLANE_AXES_V1),dim=1)


def triplane_addressed_scene_tokens_v1(scene_planes: torch.Tensor) -> torch.Tensor:
    """Actual carrier values + TESSA-unit cell-centre UV + plane one-hot.

    Flatten plane, row, column in the same order as the IRIS producer.
    This is a deterministic address of predicted features, not source mesh
    evidence, a new scene, or a fabricated point in the missing axis.
    """
    if (not isinstance(scene_planes,torch.Tensor) or scene_planes.ndim!=5
        or scene_planes.shape[1]!=3 or min(scene_planes.shape)<1
        or not torch.is_floating_point(scene_planes)):
        raise ValueError("IRIS_VNEXT_TRIPLANE_ADDRESS_SHAPE_INVALID")
    b,p,c,h,w=scene_planes.shape
    uv=triplane_cell_center_xy_tessa_v1(h,w,device=scene_planes.device,
                                       dtype=scene_planes.dtype)
    ids=torch.eye(p,device=scene_planes.device,dtype=scene_planes.dtype)
    addresses=torch.cat((uv[None].expand(p,-1,-1,-1),
                         ids[:,None,None,:].expand(-1,h,w,-1)),dim=-1)
    values=scene_planes.permute(0,1,3,4,2)
    return torch.cat((values,addresses[None].expand(b,-1,-1,-1,-1)),dim=-1).reshape(
        b,p*h*w,c+TRIPLANE_ADDRESS_CHANNELS_V1)
