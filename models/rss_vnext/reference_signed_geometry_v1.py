from __future__ import annotations

"""Paper-derived signed field operators (reference equations 4, 5 and 14).

A proposal is not an exhaustive fine-grid certificate. Source geometry is
never used as a proposal input. The paper's BCE sign target is explicitly
mapped from {-1,+1} to {0,1}; this is a documented interpretation.
"""
import torch
from torch import Tensor
import torch.nn.functional as F

BODY_GRID = (256, 256, 384)
HEAD_GRID = (180, 180, 180)
HOLE_WEIGHT = 1e-4
HOLE_POLICY = "EQ14_DIRECTED_AXIS_EDGES_SIGN_TO_BINARY_SUM_V1"


@torch.no_grad()
def coarse_to_fine_proposal_v1(coarse_signed: Tensor, fine_vertex_shape: tuple[int, int, int]) -> Tensor:
    """Eq.4/5: dilate coarse negative occupancy with 3^3 kernel, nearest upsample.

    Both shapes count vertices, not cells. Return Boolean [B,X,Y,Z].
    Coarse resolution is caller-pinned (not specified by the paper).
    """
    if (coarse_signed.ndim != 4 or min(coarse_signed.shape) < 1
        or not coarse_signed.is_floating_point() or not bool(torch.isfinite(coarse_signed).all())
        or type(fine_vertex_shape) is not tuple or len(fine_vertex_shape) != 3
        or any(type(n) is not int or n < c for n, c in zip(fine_vertex_shape, coarse_signed.shape[1:]))):
        raise ValueError("REFERENCE_FINE_PROPOSAL_DOMAIN")
    occupancy = (coarse_signed < 0).float().unsqueeze(1)
    expanded = F.max_pool3d(occupancy, kernel_size=3, stride=1, padding=1)
    return F.interpolate(expanded, size=fine_vertex_shape, mode="nearest")[:, 0].bool()


def signed_grid_shape_v1(xyz: Tensor) -> tuple[int, int, int]:
    """Validate dense lexicographic XYZ lattice before using axis adjacency."""
    if xyz.ndim != 3 or xyz.shape[0] != 1 or xyz.shape[2] != 3 or not bool(torch.isfinite(xyz).all()):
        raise ValueError("REFERENCE_HOLE_GRID_DOMAIN")
    axes = [torch.unique(xyz[0, :, axis], sorted=True) for axis in range(3)]
    shape = tuple(len(a) for a in axes)
    if min(shape) < 2 or shape[0] * shape[1] * shape[2] != xyz.shape[1]:
        raise ValueError("REFERENCE_HOLE_DENSE_GRID_REQUIRED")
    grid = xyz[0].reshape(*shape, 3)
    for i, a in enumerate(axes):
        view = [1, 1, 1]
        view[i] = len(a)
        if not torch.equal(grid[..., i], a.reshape(view).expand(shape)):
            raise ValueError("REFERENCE_HOLE_GRID_ORDER")
    return shape


def signed_hole_loss_v1(field: Tensor, *, eligible: Tensor | None = None) -> Tensor:
    """Eq.14 sum over directed edges, positive endpoint toward negative.

    The published sign target -1 is converted to binary zero before BCE.
    This yields softplus(f_positive), not BCE with an invalid -1 target.
    Selection is nondifferentiable; gradients reach only positive endpoints.
    Optional eligibility restricts both endpoints (product safety extension).
    Never interpret the regularizer as evidence of native surface closure.
    """
    if (field.ndim != 4 or min(field.shape) < 1 or not field.is_floating_point()
        or not bool(torch.isfinite(field).all())):
        raise ValueError("REFERENCE_HOLE_FIELD_DOMAIN")
    if eligible is not None and (eligible.shape != field.shape or eligible.dtype != torch.bool
                                or eligible.device != field.device):
        raise ValueError("REFERENCE_HOLE_ELIGIBILITY_DOMAIN")
    total = field.float().sum() * 0.
    for axis in (1, 2, 3):
        lo = field.narrow(axis, 0, field.shape[axis] - 1)
        hi = field.narrow(axis, 1, field.shape[axis] - 1)
        a = (lo > 0) & (hi < 0)
        b = (hi > 0) & (lo < 0)
        if eligible is not None:
            valid = eligible.narrow(axis, 0, field.shape[axis] - 1) & eligible.narrow(axis, 1, field.shape[axis] - 1)
            a = a & valid
            b = b & valid
        total = total + F.softplus(lo[a].float()).sum() + F.softplus(hi[b].float()).sum()
    return total
