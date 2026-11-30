"""Reference linear-light shading of base color only, before composition.

No opacity, depth, visibility, source RGB or geometry authority is modified.
Normals and light are in the same posed 3D coordinate system, not screen space.
"""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Policy:
    mode: str = 'flat'
    light: tuple = (0., 0., 1.)  # direction TOWARD light
    ambient: float = .25
    bands: int = 3
    two_sided: bool = False


def need(ok, reason):
    if not ok:
        raise ValueError('BASE_COLOR_SHADER_' + reason)


def shade(base_rgb, posed_normal, policy=Policy()):
    """Return straight linear RGB; caller composites in linear light."""
    c = np.asarray(base_rgb, np.float64)
    n = np.asarray(posed_normal, np.float64)
    l = np.asarray(policy.light, np.float64)
    need(policy.mode in ('flat', 'cel', 'smooth') and type(policy.bands) is int and 2 <= policy.bands <= 8 and type(policy.two_sided) is bool and np.isfinite(policy.ambient) and 0 <= policy.ambient <= 1, 'POLICY')
    need(c.ndim >= 1 and c.shape[-1] == 3 and n.shape == c.shape and l.shape == (3,) and np.isfinite(c).all() and np.isfinite(n).all() and np.isfinite(l).all() and ((c >= 0) & (c <= 1)).all(), 'DOMAIN')
    light_norm = np.linalg.norm(l)
    need(np.isfinite(light_norm) and light_norm > 1e-12, 'LIGHT')
    if policy.mode == 'flat':
        return c.copy()
    length = np.linalg.norm(n, axis=-1)
    need(np.isfinite(length).all() and (length > 1e-12).all(), 'NORMAL')
    d = ((n / length[..., None]) * (l / light_norm)).sum(axis=-1)
    if policy.two_sided:
        d = np.abs(d)
    d = np.clip(d, 0, 1)
    if policy.mode == 'cel':
        d = np.minimum(np.floor(d * policy.bands), policy.bands - 1) / (policy.bands - 1)
    gain = policy.ambient + (1 - policy.ambient) * d
    return c * gain[..., None]


def linear_to_srgb8(rgb):
    """Only final display boundary (after linear compositing)."""
    x = np.asarray(rgb, np.float64)
    need(np.isfinite(x).all() and ((x >= 0) & (x <= 1)).all(), 'DISPLAY_DOMAIN')
    s = np.where(x <= .0031308, 12.92*x, 1.055*np.power(x, 1/2.4)-.055)
    return np.floor(np.clip(s, 0, 1)*255+.5).astype(np.uint8)


def posed_face_normals(vertices, faces):
    """Geometric normal from posed 3D vertices; degenerate faces are HOLD."""
    v = np.asarray(vertices, np.float64); f = np.asarray(faces)
    need(v.ndim == 2 and v.shape[1] == 3 and np.isfinite(v).all() and f.ndim == 2 and f.shape[1] == 3 and f.dtype.kind in 'iu' and ((f >= 0) & (f < len(v))).all(), 'GEOMETRY')
    t = v[f]; n = np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]); length = np.linalg.norm(n,axis=1)
    valid = np.isfinite(length) & (length > 1e-12)
    n[valid] /= length[valid,None]; n[~valid] = 0
    return n, valid
