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


@torch.no_grad()
def proposal_surface_cube_ids_v1(negative: Tensor, observed: Tensor, *,
                                 resolution: tuple[int, int, int]):
    """Crossing cells with eight actually evaluated vertices, in XYZ order.

    Unknown vertices are never exterior evidence. Reject an observed negative
    corner adjoining an incompletely sampled cell (possible clipped surface).
    A fully missed disconnected object remains possible; this is not a proof
    of exhaustive fine-grid coverage.
    """
    from .sparse_layer_sign_scan_v1 import qualify_sparse_resolution_v1
    nx, ny, nz = qualify_sparse_resolution_v1(resolution)
    shape = (nx+1, ny+1, nz+1)
    if (negative.shape != shape or observed.shape != shape
        or negative.dtype != torch.bool or observed.dtype != torch.bool
        or negative.device != observed.device or bool((negative & ~observed).any())):
        raise ValueError("REFERENCE_PROPOSAL_SIGN_DOMAIN")
    ids = []
    for start in range(0, nx, 8):
        stop = min(nx, start+8)
        n, o = negative[start:stop+1], observed[start:stop+1]
        def corners(g):
            return [g[i:i+stop-start,j:j+ny,k:k+nz]
                    for i in (0,1) for j in (0,1) for k in (0,1)]
        nc, oc = corners(n), corners(o)
        complete = oc[0].clone()
        has_negative = nc[0].clone()
        has_positive = (oc[0] & ~nc[0]).clone()
        for ni, oi in zip(nc[1:], oc[1:]):
            complete &= oi
            has_negative |= ni
            has_positive |= oi & ~ni
        if bool((has_negative & ~complete).any()):
            raise ValueError("REFERENCE_PROPOSAL_NEGATIVE_FRONTIER_HOLD")
        x,y,z = torch.nonzero(complete & has_negative & has_positive, as_tuple=True)
        ids.append(((x+start)*ny+y)*nz+z)
    result = torch.cat(ids).long()
    if not len(result):
        raise ValueError("REFERENCE_PROPOSAL_NO_OBSERVED_SURFACE")
    return result


@torch.no_grad()
def scan_reference_proposal_v1(query_signed_field, *, coarse_resolution,
                                resolution, device, scene_dtype, query_chunk,
                                coarse_query_signed_field=None):
    """Paper Eq.4/5 evaluation on selected vertices only; explicit unknown mask."""
    from .sparse_layer_sign_scan_v1 import (
        qualify_sparse_resolution_v1, global_grid_xyz_v1,
        scan_exhaustive_signed_grid_v1,
    )
    coarse_resolution = qualify_sparse_resolution_v1(coarse_resolution)
    resolution = qualify_sparse_resolution_v1(resolution)
    if any(a >= b for a,b in zip(coarse_resolution,resolution)):
        raise ValueError("REFERENCE_PROPOSAL_COARSE_RESOLUTION")
    coarse_neg = scan_exhaustive_signed_grid_v1(
        query_signed_field if coarse_query_signed_field is None else coarse_query_signed_field,
        resolution=coarse_resolution, device=device,
        scene_dtype=scene_dtype, query_chunk=query_chunk)
    coarse_sign = 1.-2.*coarse_neg.float()
    observed = coarse_to_fine_proposal_v1(
        coarse_sign[None], tuple(x+1 for x in resolution))[0].contiguous()
    flat = observed.reshape(-1)
    negative = torch.zeros_like(flat)
    # Slabbed address discovery avoids allocating all active point coordinates.
    for start in range(0, flat.numel(), query_chunk):
        ids = flat[start:start+query_chunk].nonzero().flatten()+start
        if not len(ids):
            continue
        xyz = global_grid_xyz_v1(ids.to(device), resolution=resolution,
                                 dtype=scene_dtype)[None]
        field = query_signed_field(xyz)
        if (field.shape != (1,len(ids)) or field.device != device
            or not bool(torch.isfinite(field).all())):
            raise ValueError("REFERENCE_PROPOSAL_FIELD_DOMAIN")
        negative[ids] = (field[0]<0).cpu()
    negative = negative.reshape_as(observed)
    cube_ids = proposal_surface_cube_ids_v1(negative, observed, resolution=resolution)
    return negative, observed, cube_ids


@torch.no_grad()
def compare_reference_proposal_coverage_v1(*, negative, observed, exhaustive_negative, resolution):
    """Diagnostic: same actual fine field, missing crossing cubes and query fraction."""
    from .experts.iris.vnext.flexicubes_sparse_v1 import exhaustive_surface_cube_ids_v1
    if (exhaustive_negative.shape != negative.shape
        or exhaustive_negative.dtype != torch.bool or exhaustive_negative.device != negative.device
        or not torch.equal(negative[observed], exhaustive_negative[observed])):
        raise ValueError("REFERENCE_PROPOSAL_REPLAY_SIGN_DRIFT")
    proposal = proposal_surface_cube_ids_v1(negative, observed, resolution=resolution)
    full = exhaustive_surface_cube_ids_v1(exhaustive_negative, resolution=resolution)
    missed = full[~torch.isin(full, proposal)]
    return dict(fine_vertex_count=observed.numel(), evaluated_vertex_count=int(observed.sum()),
                exhaustive_crossing_cube_count=len(full), proposal_crossing_cube_count=len(proposal),
                missed_crossing_cube_count=len(missed), missed_cube_ids=missed)
