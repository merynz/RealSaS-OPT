"""Pinned external source-G linkage for MARS.SourceCore.v1.

The native TRELLIS shape SLAT bytes are an external pretrained source
artifact. This materializer neither learns an inverse nor encodes G from M,
rotates latent channels, changes G row order, or fills an absent source link.
M owns independent occurrence cell addresses, even when its decoded position
falls on an adjacent cell boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math

import numpy as np

from .mars_source_core_v1 import (
    MAX_MANIFEST_BYTES,
    MAX_PACKET_BYTES,
    MAX_VERTICES,
    GAddressProvenance,
    MaterialAddressPacket,
    _g_address_provenance,
    _hex,
    _npz,
)

_REQUIRED_SOURCE_STAGES = (
    "SOURCE_OVOXEL", "DIRECT_OVOXEL_DECODE", "STRICT_SOURCE_VAE_RESTORE",
    "SOURCE_FLOAT_VAE_CACHE_FREE",
)


def _require(condition: bool, name: str) -> None:
    if not condition:
        raise ValueError("MARS_G_LINK_" + name)


def _immutable(a: np.ndarray) -> np.ndarray:
    return np.frombuffer(a.tobytes(order="C"), dtype=a.dtype).reshape(a.shape)


def _digest(value: bytes) -> str:
    return sha256(value).hexdigest()


@dataclass(frozen=True)
class SourceGArtifactPins:
    """Caller-supplied independent source artifact and receipt trust pins."""
    actor: str
    g_packet_sha256: str
    source_receipt_sha256: str
    source_npz_sha256: str
    encoder_checkpoint_sha256: str
    decoder_checkpoint_sha256: str


@dataclass(frozen=True)
class SourceGLinkDiagnostics:
    source_tokens: int
    material_occurrences: int
    exact_links: int
    independently_reviewed_patches: int
    missing_links: int


@dataclass(frozen=True)
class MaterializedSourceG:
    """Original native tokens and source linkage, not a shape reconstruction."""
    pins: SourceGArtifactPins
    native_coords: np.ndarray
    native_features: np.ndarray
    original_packet_bytes: bytes
    original_receipt_bytes: bytes
    address: GAddressProvenance
    diagnostics: SourceGLinkDiagnostics

    def patch_npz_arrays(self) -> dict[str, np.ndarray]:
        return {"index": self.address.patch_index, "G_cell": self.address.patch_cell}


def _strict_receipt(b: bytes):
    def pairs(p):
        d={}
        for k,v in p:
            _require(k not in d,"RECEIPT_DUPLICATE_KEY")
            d[k]=v
        return d
    def finite_float(s):
        x=float(s)
        _require(math.isfinite(x),"RECEIPT_NONFINITE")
        return x
    def invalid_constant(s):
        raise ValueError("MARS_G_LINK_RECEIPT_NONFINITE")
    try:
        r=json.loads(b, object_pairs_hook=pairs, parse_float=finite_float,
                     parse_constant=invalid_constant)
    except (UnicodeDecodeError,json.JSONDecodeError) as exc:
        raise ValueError("MARS_G_LINK_RECEIPT_JSON") from exc
    _require(isinstance(r,dict),"RECEIPT_DOMAIN")
    return r


def materialize_source_g_linkage_v1(
    material: MaterialAddressPacket, *, g_packet_bytes: bytes,
    source_receipt_bytes: bytes, pins: SourceGArtifactPins,
    source_cell_keys: np.ndarray, source_material_cell_index: np.ndarray,
    reviewed_override_index: np.ndarray, reviewed_override_cell: np.ndarray,
) -> MaterializedSourceG:
    """Verify/bind the original external 1024/64 sparse source-G artifact.

    source_cell_keys is the exact independent base-source G key table
    (x*4096+y*64+z), whose ordering defines source_material_cell_index.
    The latter is externally verified source truth in the *same material
    occurrence order* as M, with -1 for absent G support. Explicitly supply
    independently reviewed patch rows and their existing target G keys.
    This function computes discrepancies from those source inputs and accepts
    them only when the reviewed overrides match exactly. It never creates an
    unreviewed repair, changes a legitimate missing address, invents a key, or
    permits a negative override (not supported by the existing packet ABI).

    The caller must separately establish/pin the source frame, base-source
    cell/link arrays and M occurrence contract; the supplied hashes establish
    the original G artifact and qualification receipt, not the authority of
    arbitrary arrays. No new native VAE run or geometry/animation admission
    is implied. Raw token coordinates, FP32 channels, order and wire bytes are
    preserved exactly; source key-table ordering need not match native order.
    """
    _require(isinstance(pins,SourceGArtifactPins) and
             isinstance(pins.actor,str) and bool(pins.actor) and
             all(_hex(h) for h in (pins.g_packet_sha256,pins.source_receipt_sha256,
                                  pins.source_npz_sha256,pins.encoder_checkpoint_sha256,
                                  pins.decoder_checkpoint_sha256)), "TRUST_PINS")
    _require(type(g_packet_bytes) is bytes and 0 < len(g_packet_bytes) <= MAX_PACKET_BYTES and
             _digest(g_packet_bytes)==pins.g_packet_sha256, "G_PACKET_PIN")
    _require(type(source_receipt_bytes) is bytes and
             0 < len(source_receipt_bytes) <= MAX_MANIFEST_BYTES and
             _digest(source_receipt_bytes)==pins.source_receipt_sha256, "RECEIPT_PIN")
    r=_strict_receipt(source_receipt_bytes)
    _require(r.get("actor")==pins.actor and type(r.get("resolution")) is int and
             r["resolution"]==1024 and type(r.get("latent_resolution")) is int and
             r["latent_resolution"]==64 and
             r.get("status")=="COMPLETE_SOURCE_G_QUALIFICATION_DIAGNOSTIC" and
             type(r.get("optimizer_steps")) is int and r["optimizer_steps"]==0 and
             all(r.get(k) is False for k in
                 ("training_admission","production_admission","teacher_admission")),
             "SOURCE_QUALIFICATION")
    _require(r.get("source_npz_sha256")==pins.source_npz_sha256,"G_SOURCE_SCOPE")
    cp=r.get("checkpoint_pins")
    _require(isinstance(cp,dict) and cp.get("encoder")==pins.encoder_checkpoint_sha256 and
             cp.get("decoder")==pins.decoder_checkpoint_sha256 and
             type(cp.get("decoder_resolution")) is int and cp["decoder_resolution"]==1024,"CHECKPOINT_PINS")
    stages=r.get("stages")
    _require(isinstance(stages,dict) and
             all(isinstance(stages.get(k),dict) and stages[k].get("status")=="PASS"
                 for k in _REQUIRED_SOURCE_STAGES),"SOURCE_STAGE_HOLD")
    artifacts=r.get("artifacts")
    g=artifacts.get("G_FLOAT.npz") if isinstance(artifacts,dict) else None
    _require(isinstance(g,dict) and g.get("sha256")==pins.g_packet_sha256 and
             type(g.get("bytes")) is int and g["bytes"]==len(g_packet_bytes),
             "RECEIPT_G_PACKET_BINDING")
    packet=_npz(g_packet_bytes,("coords","feats"))
    coords,features=packet["coords"],packet["feats"]
    _require(coords.dtype==np.int32 and coords.ndim==2 and coords.shape[1]==4 and
             0 < len(coords) <= 64**3 and np.all(coords[:,0]==0) and
             np.all((coords[:,1:]>=0)&(coords[:,1:]<64)), "NATIVE_COORDS")
    _require(features.dtype==np.float32 and features.shape==(len(coords),32) and
             np.isfinite(features).all(), "NATIVE_FEATURES")
    keys=coords[:,1:].astype(np.int64)@np.array([4096,64,1])
    _require(len(np.unique(keys))==len(keys),"DUPLICATE_NATIVE_CELL")

    _require(isinstance(material,MaterialAddressPacket) and
             material.coordinates.material is True and
             material.coordinates.cell.ndim==2 and
             material.coordinates.cell.shape[1]==3, "MATERIAL_SCOPE")
    N=len(material.coordinates.cell)
    _require(0 < N <= MAX_VERTICES, "MATERIAL_SCOPE")
    # Validate input M packet via existing decoder, but never re-floor XYZ.
    _require(material.coordinates.decode().shape==(N,3),"MATERIAL_SCOPE")
    _require(isinstance(source_cell_keys,np.ndarray) and
             source_cell_keys.dtype.kind in "iu" and source_cell_keys.shape==(len(coords),) and
             np.all((source_cell_keys>=0)&(source_cell_keys<64**3)) and
             np.array_equal(np.sort(source_cell_keys.astype(np.int64)),np.sort(keys)),
             "SOURCE_G_KEY_SET")
    _require(isinstance(source_material_cell_index,np.ndarray) and
             source_material_cell_index.dtype.kind in "iu" and
             source_material_cell_index.shape==(N,) and
             np.all((source_material_cell_index>=-1)&(source_material_cell_index<len(coords))),
             "SOURCE_M_LINK_INDEX")
    # Map exact native token key -> row index, regardless of sparse storage
    # permutation in independently verified base-source cell table.
    key_to_row=np.full(64**3,-1,dtype=np.int32)
    key_to_row[keys]=np.arange(len(keys),dtype=np.int32)
    source_idx=source_material_cell_index.astype(np.int64)
    good=source_idx>=0
    target_key=np.full(N,-1,dtype=np.int32)
    target_key[good]=source_cell_keys[source_idx[good]]
    target_row=np.full(N,-1,dtype=np.int32)
    target_row[good]=key_to_row[target_key[good]]
    _require(np.all(target_row[good]>=0),"SOURCE_G_MISSING_TARGET")
    original=_g_address_provenance(coords,material.coordinates.cell,
                                   np.empty(0,np.uint32),np.empty(0,np.int32))
    patch=np.flatnonzero(original.effective_link!=target_row).astype(np.uint32)
    _require(np.all(target_key[patch]>=0),"NEGATIVE_OVERRIDE_UNSUPPORTED")
    patch_key=target_key[patch].astype(np.int32)
    _require(isinstance(reviewed_override_index,np.ndarray) and
             reviewed_override_index.dtype.kind in "iu" and
             reviewed_override_index.ndim==1 and
             isinstance(reviewed_override_cell,np.ndarray) and
             reviewed_override_cell.dtype.kind in "iu" and
             reviewed_override_cell.shape==reviewed_override_index.shape and
             np.array_equal(reviewed_override_index,patch) and
             np.array_equal(reviewed_override_cell,patch_key),"UNREVIEWED_OVERRIDE")
    address=_g_address_provenance(coords,material.coordinates.cell,patch,patch_key)
    _require(np.array_equal(address.effective_link,target_row) and
             np.array_equal(address.missing_mask,~good),"FINAL_SOURCE_LINK_PARITY")
    return MaterializedSourceG(
        pins=pins,native_coords=_immutable(coords),native_features=_immutable(features),
        original_packet_bytes=g_packet_bytes,original_receipt_bytes=source_receipt_bytes,
        address=address,
        diagnostics=SourceGLinkDiagnostics(
            source_tokens=len(coords),material_occurrences=N,
            exact_links=int(address.exact_mask.sum()),
            independently_reviewed_patches=int(address.patch_mask.sum()),
            missing_links=int(address.missing_mask.sum()),
        ),
    )
