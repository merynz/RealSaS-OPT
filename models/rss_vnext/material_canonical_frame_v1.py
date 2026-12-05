from __future__ import annotations

"""Shared canonical anatomical coordinates; not a pose solver or admission gate."""
from dataclasses import dataclass
import hashlib
import json
import math
import torch
from torch import Tensor

PROFILE_ID = "BUSTED.CanonicalAnatomical.A19.Provisional.v1"
FRAME_ID = "BUSTED.PelvisHipChestMedianScale.v1"
# Fixed role indices from BUSTED broad humanoid V2. These are comparable
# landmark chord measurements, not arbitrary deform-joint path lengths.
SCALE_EDGES = ((0, 2), (6, 10), (13, 16), (6, 7), (7, 8),
               (10, 11), (11, 12), (13, 14), (14, 15),
               (16, 17), (17, 18))
FRAME_ANCHORS = (0, 2, 13, 16)


def _finite(x: Tensor, shape=None) -> Tensor:
    if (not isinstance(x, Tensor) or not x.is_floating_point()
            or (shape is not None and x.shape != shape)
            or not bool(torch.isfinite(x).all())):
        raise ValueError("CANONICAL_NUMERIC_DOMAIN")
    return x.double()


def _points(x: Tensor) -> Tensor:
    x = _finite(x)
    if x.ndim < 1 or x.shape[-1] != 3:
        raise ValueError("CANONICAL_POINT_DOMAIN")
    return x


def _rotation(r: Tensor) -> Tensor:
    r = _finite(r, (3, 3))
    eye = torch.eye(3, device=r.device, dtype=r.dtype)
    if not torch.allclose(r.T @ r, eye, atol=1e-7, rtol=0) or not bool(torch.det(r) > 0):
        raise ValueError("CANONICAL_PROPER_ROTATION_REQUIRED")
    return r


def _positive(s: float) -> float:
    if type(s) not in (float, int) or not math.isfinite(s) or s <= 0:
        raise ValueError("CANONICAL_POSITIVE_SCALE_REQUIRED")
    return float(s)


def _pin(values: dict) -> str:
    return hashlib.sha256(json.dumps(values, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _rows(x: Tensor):
    return x.detach().cpu().double().tolist()


@dataclass(frozen=True)
class CanonicalProfileV1:
    names: tuple[str, ...]
    parents: tuple[int, ...]
    xyz: Tensor

    def __post_init__(self):
        from .busted_humanoid_taxonomy_v2 import (
            ROLE_NAMES_V2, ROLE_PARENTS_V2, ROLE_REST_XYZ_V2,
        )
        x = _finite(self.xyz, (19, 3))
        expected = x.new_tensor(ROLE_REST_XYZ_V2)
        if (self.names != ROLE_NAMES_V2 or self.parents != ROLE_PARENTS_V2
                or not torch.equal(x, expected - expected[0])):
            raise ValueError("CANONICAL_PROFILE_IDENTITY")

    @classmethod
    def provisional_a(cls, *, device=None):
        from .busted_humanoid_taxonomy_v2 import (
            ROLE_NAMES_V2, ROLE_PARENTS_V2, ROLE_REST_XYZ_V2,
        )
        x = torch.tensor(ROLE_REST_XYZ_V2, dtype=torch.float64, device=device)
        return cls(ROLE_NAMES_V2, ROLE_PARENTS_V2, x - x[0])

    def sha256(self):
        return _pin({"profile": PROFILE_ID, "names": self.names,
                     "parents": self.parents, "xyz": _rows(self.xyz),
                     "aux": "NO_UNQUALIFIED_COMMON_CONTROL_TARGET"})


@dataclass(frozen=True)
class AnatomicalFrameV1:
    origin: Tensor
    rotation: Tensor  # columns are anatomical basis in source coordinates
    scale: float       # source coordinate length per anatomical unit
    scale_edge_ids: tuple[int, ...]
    profile_sha256: str

    def __post_init__(self):
        _finite(self.origin, (3,))
        _rotation(self.rotation)
        _positive(self.scale)
        ids = self.scale_edge_ids
        if (self.origin.dtype != torch.float64 or self.rotation.dtype != torch.float64
                or self.origin.device != self.rotation.device
                or type(ids) is not tuple or len(ids) < 3
                or any(type(i) is not int or not 0 <= i < len(SCALE_EDGES) for i in ids)
                or ids != tuple(sorted(set(ids)))
                or type(self.profile_sha256) is not str
                or len(self.profile_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self.profile_sha256)):
            raise ValueError("CANONICAL_FRAME_IDENTITY")

    def to_anatomical(self, x: Tensor) -> Tensor:
        return ((_points(x) - self.origin) @ self.rotation) / self.scale

    def to_source(self, y: Tensor) -> Tensor:
        return (_points(y) * self.scale) @ self.rotation.T + self.origin

    def source_skin_to_anatomical(self, matrices: Tensor) -> Tensor:
        """Conjugate a world-space affine skin action by N, not just its translation.
        Supports arbitrary leading pose/joint axes. Local bone-space inverse
        binds alone are NOT world-space skin actions.
        """
        m = _finite(matrices)
        if (m.ndim < 2 or m.shape[-2:] != (4, 4) or m.device != self.origin.device
                or not torch.equal(m[..., 3, :], m.new_tensor([0, 0, 0, 1]).expand_as(m[..., 3, :]))):
            raise ValueError("CANONICAL_SKIN_ACTION_DOMAIN")
        r, o, s = self.rotation, self.origin, self.scale
        a, t = m[..., :3, :3], m[..., :3, 3]
        linear = r.T @ a @ r
        translation = ((a @ o + t - o) @ r) / s
        upper = torch.cat((linear, translation[..., None]), dim=-1)
        return torch.cat((upper, m[..., 3:4, :]), dim=-2)

    def source_camera_to_anatomical(self, r: Tensor, t: Tensor):
        """World-to-camera; camera coordinates divided by the same scale."""
        r = _rotation(r)
        t = _finite(t, (3,))
        return r @ self.rotation, (r @ self.origin + t) / self.scale

    def sha256(self):
        return _pin({"frame": FRAME_ID, "profile": self.profile_sha256,
                     "origin": _rows(self.origin), "rotation": _rows(self.rotation),
                     "scale": self.scale, "edges": self.scale_edge_ids})


def calibrate_anatomical_frame_v1(profile: CanonicalProfileV1, landmarks: Tensor,
                                  landmark_valid: Tensor, edge_valid: Tensor):
    """Only caller-qualified calibration landmarks/edges; never observation pose
    or mesh extent. Masks are inputs, not evidence issued by this function.
    Source convention/handedness conversion must precede this operator.
    """
    b = _finite(landmarks, (19, 3))
    t = _finite(profile.xyz, (19, 3))
    if (b.device != t.device or landmark_valid.device != b.device
            or edge_valid.device != b.device or landmark_valid.dtype != torch.bool
            or edge_valid.dtype != torch.bool or landmark_valid.shape != (19,)
            or edge_valid.shape != (len(SCALE_EDGES),)
            or not bool(landmark_valid[list(FRAME_ANCHORS)].all())):
        raise ValueError("CANONICAL_FRAME_SUPPORT_HOLD")
    ids = tuple(i for i, (a, c) in enumerate(SCALE_EDGES)
                if bool(edge_valid[i] and landmark_valid[a] and landmark_valid[c]))
    if len(ids) < 3:
        raise ValueError("CANONICAL_SCALE_SUPPORT_HOLD")
    ratios = []
    for i in ids:
        a, c = SCALE_EDGES[i]
        ref = (t[c] - t[a]).norm()
        val = (b[c] - b[a]).norm()
        if not bool((ref > 0) & (val > 0)):
            raise ValueError("CANONICAL_SCALE_DEGENERATE")
        ratios.append(val / ref)
    s = _positive(float(torch.stack(ratios).quantile(.5)))
    lateral = (b[16] - b[13]) / s
    up = (b[2] - b[0]) / s
    if bool(lateral.norm() < 1e-8 or up.norm() < 1e-8):
        raise ValueError("CANONICAL_FRAME_DEGENERATE")
    x = lateral / lateral.norm()
    y = up - (up @ x) * x
    if bool(y.norm() < 1e-8):
        raise ValueError("CANONICAL_FRAME_DEGENERATE")
    y = y / y.norm()
    r = _rotation(torch.stack((x, y, torch.cross(x, y, dim=0)), dim=1))
    return AnatomicalFrameV1(b[0].clone(), r, s, ids, profile.sha256())


def anatomical_frame_diagnostics_v1(profile, landmarks, landmark_valid, edge_valid):
    """Measure selected calibration evidence, not pose legality or admission.

    Ratios are source landmark chords over reference chords. Leave-one-out
    sensitivity diagnoses dependence on a single reviewed edge; it is not an
    automatic exclusion rule. The orientation sine is dimensionless.
    """
    frame=calibrate_anatomical_frame_v1(profile,landmarks,landmark_valid,edge_valid)
    b=landmarks.double();t=profile.xyz.double()
    ids=frame.scale_edge_ids
    ratios=torch.stack([(b[c]-b[a]).norm()/(t[c]-t[a]).norm()
                        for a,c in (SCALE_EDGES[i] for i in ids)])
    relative=ratios/frame.scale
    loo=torch.stack([torch.cat((ratios[:i],ratios[i+1:])).quantile(.5)
                     for i in range(len(ids))])/frame.scale-1
    lateral=b[16]-b[13];up=b[2]-b[0]
    sine=torch.cross(lateral/lateral.norm(),up/up.norm(),dim=0).norm()
    return dict(scale_edge_ids=list(ids),edge_scale_ratios=_rows(ratios),
                edge_ratios_relative_to_median=_rows(relative),
                leave_one_out_relative_scale_delta=_rows(loo),
                max_abs_leave_one_out_relative_delta=float(loo.abs().max()),
                lateral_up_sine=float(sine),scale=frame.scale,
                frame_sha256=frame.sha256(),pose_qualified=False)


@dataclass(frozen=True)
class CanonicalGridAdapterV1:
    center: Tensor
    radius_inf: float
    fill: float

    def __post_init__(self):
        _finite(self.center, (3,))
        if self.center.dtype != torch.float64:
            raise ValueError("CANONICAL_GRID_CENTER_PRECISION")
        _positive(self.radius_inf)
        if not 0 < _positive(self.fill) <= 1:
            raise ValueError("CANONICAL_GRID_FILL")

    @classmethod
    def from_extent(cls, lo: Tensor, hi: Tensor, *, fill: float):
        """Extent authority is caller-owned: native loss-side OR predicted.
        Never use native hidden extent for student inference."""
        lo, hi = _finite(lo, (3,)), _finite(hi, (3,))
        if lo.device != hi.device or bool((hi < lo).any()):
            raise ValueError("CANONICAL_GRID_EXTENT")
        return cls((lo + hi) / 2, float((hi - lo).max() / 2), fill)

    @property
    def factor(self):
        return self.fill / self.radius_inf

    def to_grid(self, y: Tensor):
        return (_points(y) - self.center) * self.factor

    def to_anatomical(self, g: Tensor):
        return _points(g) / self.factor + self.center

    def require_support(self, y: Tensor):
        g = self.to_grid(y)
        if bool((g.abs() > 1 + 1e-9).any()):
            raise ValueError("CANONICAL_GRID_OUT_OF_SUPPORT_HOLD")
        return g

    def anatomical_camera_to_grid(self, r: Tensor, t: Tensor):
        """Camera coordinates scaled by factor; ortho pixel scale must adapt."""
        r = _rotation(r)
        return r, (r @ self.center + _finite(t, (3,))) * self.factor

    def sha256(self):
        return _pin({"schema": "BUSTED.CanonicalGridAdapter.v1",
                     "center": _rows(self.center), "radius_inf": self.radius_inf,
                     "fill": self.fill})


def reference_direction_residual_v1(profile: CanonicalProfileV1, realized: Tensor,
                                    valid: Tensor, *, direction_valid: Tensor | None = None):
    """Per-edge direction residual, not a feasibility solver.

    A reviewed position does not imply a defined segment direction. An
    explicit edge mask can withhold direction supervision while retaining
    both native role identities and position targets. Legacy callers without
    this mask retain the strict nondegenerate-edge contract.
    """
    x = _finite(realized, (19, 3))
    t = _finite(profile.xyz, (19, 3))
    if (valid.shape != (19,) or valid.dtype != torch.bool
            or valid.device != x.device or t.device != x.device):
        raise ValueError("CANONICAL_ROLE_SUPPORT")
    p = torch.tensor(profile.parents[1:], device=x.device)
    d, u = t[1:] - t[p], x[1:] - x[p]
    mask = valid[1:] & valid[p]
    if direction_valid is not None:
        if (not isinstance(direction_valid, Tensor) or direction_valid.shape != mask.shape
                or direction_valid.dtype != torch.bool or direction_valid.device != x.device
                or bool((direction_valid & ~mask).any())):
            raise ValueError("CANONICAL_ROLE_DIRECTION_SUPPORT")
        mask = mask & direction_valid
    dn, un = d.norm(dim=-1), u.norm(dim=-1)
    if bool((mask & ((dn <= 1e-12) | (un <= 1e-12))).any()):
        raise ValueError("CANONICAL_ROLE_DIRECTION_DEGENERATE")
    err = ((d / dn.clamp_min(1e-12)[:, None]
            - u / un.clamp_min(1e-12)[:, None]) ** 2).sum(-1)
    return torch.where(mask, err, torch.zeros_like(err)), mask


def canonical_axis_bins_v1(y: Tensor, adapter: CanonicalGridAdapterV1, *,
                           coord_min: float, coord_max: float, coord_bins: int) -> Tensor:
    """Quantize anatomical points through the one actor checkpoint adapter.
    No native extent inference, clipping or per-part reframe.
    """
    if (not isinstance(adapter, CanonicalGridAdapterV1)
            or type(coord_bins) is not int or coord_bins < 2
            or not math.isfinite(coord_min) or not math.isfinite(coord_max)
            or coord_min >= coord_max):
        raise ValueError("CANONICAL_AXIS_BIN_POLICY")
    g = adapter.require_support(y)
    if bool(((g < coord_min) | (g > coord_max)).any()):
        raise ValueError("CANONICAL_AXIS_BIN_SUPPORT_HOLD")
    return ((g - coord_min) / (coord_max - coord_min) * (coord_bins - 1)).round().long()


def canonical_axis_unbins_v1(indices: Tensor, adapter: CanonicalGridAdapterV1, *,
                             coord_min: float, coord_max: float, coord_bins: int) -> Tensor:
    if (not isinstance(adapter, CanonicalGridAdapterV1)
            or type(coord_bins) is not int or coord_bins < 2
            or not math.isfinite(coord_min) or not math.isfinite(coord_max)
            or coord_min >= coord_max or indices.dtype != torch.long
            or indices.ndim < 1 or indices.shape[-1] != 3
            or bool(((indices < 0) | (indices >= coord_bins)).any())):
        raise ValueError("CANONICAL_AXIS_BIN_DOMAIN")
    g = coord_min + indices.double() / (coord_bins - 1) * (coord_max - coord_min)
    if bool((g.abs() > 1 + 1e-9).any()):
        raise ValueError("CANONICAL_AXIS_GRID_SUPPORT_HOLD")
    return adapter.to_anatomical(g)


def canonical_axis_local_bins_v1(offset: Tensor, adapter: CanonicalGridAdapterV1, **policy) -> Tensor:
    """Host-local vector in anatomical units: scale only, no world translation."""
    if not isinstance(adapter, CanonicalGridAdapterV1):
        raise ValueError("CANONICAL_AXIS_ADAPTER_REQUIRED")
    local = CanonicalGridAdapterV1(torch.zeros_like(adapter.center), adapter.radius_inf, adapter.fill)
    return canonical_axis_bins_v1(offset, local, **policy)


def canonical_axis_local_unbins_v1(indices: Tensor, adapter: CanonicalGridAdapterV1, **policy) -> Tensor:
    if not isinstance(adapter, CanonicalGridAdapterV1):
        raise ValueError("CANONICAL_AXIS_ADAPTER_REQUIRED")
    local = CanonicalGridAdapterV1(torch.zeros_like(adapter.center), adapter.radius_inf, adapter.fill)
    return canonical_axis_unbins_v1(indices, local, **policy)
