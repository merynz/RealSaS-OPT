"""Opt-in full-amplitude row carrier for a relation chart.

Explicit caller-supplied amplitudes replace only named rows of a compact
decoded weight matrix. This module has no source W32 access, source labels,
learned escape selector, graph matching, or admission claim. Its row indices
are material-occurrence addresses and its columns use the caller's current
ordered graph-occurrence domain. SHA scopes are externally verified by the
caller; this code checks exact equality/binding, not provenance or semantics.
"""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from struct import pack
import numpy as np

MAX_ROWS=2_000_000
MAX_JOINTS=65535
MAX_VALUES=32_000_000

def _check(ok,msg):
    if not ok:
        raise ValueError("MARS_AMP_"+msg)

def _hex(s):
    return isinstance(s,str) and len(s)==64 and all(c in "0123456789abcdef" for c in s)

def _extent(n,j):
    _check(type(n) is int and type(j) is int and 0<n<=MAX_ROWS
           and 0<j<=MAX_JOINTS and n*j<=MAX_VALUES,"EXTENT")

def _immutable(a):
    a=np.asarray(a)
    return np.frombuffer(a.tobytes(order="C"),dtype=a.dtype).reshape(a.shape)

def _float_matrix(x, *, allow_empty=False):
    a=np.asarray(x)
    _check(a.ndim==2 and a.dtype.kind=="f" and a.dtype.itemsize in (2,4,8)
           and 0<a.shape[1]<=MAX_JOINTS and a.shape[0]<=MAX_ROWS
           and a.size<=MAX_VALUES and (allow_empty or a.shape[0]>0),"MATRIX_DOMAIN")
    _check(np.isfinite(a).all(),"NONFINITE")
    return a

def _base(x):
    a=_float_matrix(x).astype(np.float64)
    _check(np.all(a>=0) and np.max(np.abs(a.sum(1)-1))<=1e-6,"BASE_SIMPLEX")
    return a

def _digest_values(a):
    digest=sha256(b"MARS_COMPACT_WEIGHT_VALUE_V1\0")
    digest.update(pack("<QQ",*a.shape))
    digest.update(memoryview(np.ascontiguousarray(a,dtype="<f8")).cast("B"))
    return digest.hexdigest()

def compact_weight_digest_v1(compact_weights):
    """Bind exact numeric compact W and extents in little-endian float64.

    This is a *value* digest, not the caller's archive/raw-file byte digest.
    Callers must authenticate external packets before reading their arrays.
    """
    return _digest_values(_base(compact_weights))

def decode_full_amplitudes_v1(amplitude):
    """Decode explicit nonnegative full-graph amplitudes into simplex rows.

    Each row must have at least one strictly positive amplitude. Rescale
    by its maximum before squaring to avoid overflow/underflow of the row
    norm. Arbitrary positive scale has no effect on the decoded weights.
    This is approximate readout for finite-precision amplitudes, not exact
    source-weight authority or a guarantee of true image-derived weights.
    """
    a=_float_matrix(amplitude,allow_empty=True).astype(np.float64)
    _check(np.all(a>=0),"NEGATIVE_AMPLITUDE")
    if not len(a):
        return _immutable(a)
    scale=a.max(axis=1,keepdims=True)
    _check(np.all(scale>0),"ZERO_AMPLITUDE_ROW")
    normalized=a/scale
    sq=normalized*normalized
    denom=sq.sum(axis=1,keepdims=True)
    _check(np.isfinite(denom).all() and np.all(denom>0),"AMPLITUDE_NORM")
    w=sq/denom
    _check(np.isfinite(w).all() and np.max(abs(w.sum(1)-1))<=1e-12,"READOUT_SIMPLEX")
    return _immutable(w)

@dataclass(frozen=True)
class FullAmplitudeRowsV1:
    """Explicit row carrier bound to a compact readout and exact domains.

    The caller supplies material_scope_sha256 and graph_scope_sha256 from
    its verified current occurrence packet(s), not from nearest-point
    matching. The base digest binds the intended compact readout values.
    No source actor ID, source W, inferred graph row mapping or criterion
    for selecting an escape row is consumed or generated here.
    """
    material_scope_sha256: str
    graph_scope_sha256: str
    compact_weights_sha256: str
    vertex_count: int
    joint_count: int
    row_index: np.ndarray
    amplitude: np.ndarray

    def __post_init__(self):
        _extent(self.vertex_count,self.joint_count)
        _check(all(_hex(s) for s in (self.material_scope_sha256,
                 self.graph_scope_sha256,self.compact_weights_sha256)),"SCOPE_PIN")
        ix=np.asarray(self.row_index)
        _check(ix.ndim==1 and ix.dtype.kind in "iu" and len(ix)<=self.vertex_count
               and np.all(ix>=0) and np.all(ix<self.vertex_count),"ROW_INDEX")
        ix=ix.astype(np.int64)
        _check(len(ix)<=1 or np.all(ix[1:]>ix[:-1]),"ROW_ORDER_OR_DUPLICATE")
        amp=_float_matrix(self.amplitude,allow_empty=True)
        _check(amp.shape==(len(ix),self.joint_count),"CARRIER_SHAPE")
        _check(np.all(amp>=0),"NEGATIVE_AMPLITUDE")
        _check(not len(amp) or np.all(amp.max(axis=1)>0),"ZERO_AMPLITUDE_ROW")
        object.__setattr__(self,"row_index",_immutable(ix))
        object.__setattr__(self,"amplitude",_immutable(amp))

def replace_compact_rows_v1(compact_weights,carrier,*,material_scope_sha256,graph_scope_sha256):
    """Explicitly apply a validated carrier; never infer new escape rows.

    Unescaped values are preserved exactly after the canonical float64
    cast; only caller-selected rows are square-normalized and replaced.
    Validate the same domains and numeric base digest before readout.
    Do not silently remap after material or graph reordering/transport.
    """
    _check(isinstance(carrier,FullAmplitudeRowsV1),"CARRIER_TYPE")
    _check(material_scope_sha256==carrier.material_scope_sha256
           and graph_scope_sha256==carrier.graph_scope_sha256,"SCOPE_MISMATCH")
    a=_base(compact_weights)
    _check(a.shape==(carrier.vertex_count,carrier.joint_count),"BASE_EXTENT")
    _check(_digest_values(a)==carrier.compact_weights_sha256,"BASE_PIN")
    a[carrier.row_index]=decode_full_amplitudes_v1(carrier.amplitude)
    return _immutable(a)
