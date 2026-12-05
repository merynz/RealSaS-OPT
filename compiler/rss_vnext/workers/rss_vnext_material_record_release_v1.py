from __future__ import annotations

"""Resolve the exact pointer scorer from a trusted checkpoint, not a proposal.

This is a narrow CPU extraction boundary, not a release validator or a second
neural inference. The caller owns the independently admitted checkpoint pin.
"""
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import torch

from models.rss_vnext.material_record_codec_v1 import MaterialOrientedPointerV1
from .rss_vnext_material_record_replay_v1 import record_pointer_state_sha256_v1

POLICY = "ADAPTIVE_RECORD_NATIVE_TRIAL_V7"
CANONICAL_POLICY = "ADAPTIVE_RECORD_CANONICAL_NATIVE_V8"
COORDINATE_SPACES = {POLICY: "SOURCE_BIND_V1", CANONICAL_POLICY: "ANATOMICAL_REFERENCE_V1"}
PREFIX = "tessa.material_domain.record_pointer."
RECONSTRUCTION_SCHEMAS = {
    "RealSaS.RSSvNext.UnifiedInferenceCheckpoint.v1",
    "RealSaS.RSSvNext.UnifiedInferenceCheckpoint.v2",
}
BUNDLE_COMPONENTS = {
    "RealSaS.RSSvNext.UnifiedNativeSingleReferenceRelease.v3": {"reconstruction", "stage_a", "stage_b"},
    "RealSaS.RSSvNext.UnifiedThreeStageNeuralRelease.v1": {"reconstruction", "canonical", "multiview"},
    "RealSaS.RSSvNext.UnifiedNativeSDXLMVAdapterRelease.v2": {"reconstruction", "stage_a", "stage_b"},
}


@dataclass(frozen=True)
class RecordPointerCheckpointBindingV1:
    checkpoint_sha256: str
    reconstruction_sha256: str
    pointer_sha256: str
    pointer: MaterialOrientedPointerV1
    material_policy: str = POLICY

    @property
    def coordinate_space(self):
        if self.material_policy not in COORDINATE_SPACES:
            raise ValueError("MATERIAL_RECORD_CHECKPOINT_POLICY")
        return COORDINATE_SPACES[self.material_policy]


def _checked_load(source, max_bytes: int):
    try:
        with ZipFile(source) as z:
            rows = z.infolist()
            if (not rows or len(rows) != len({x.filename for x in rows})
                    or sum(x.file_size for x in rows) > max_bytes):
                raise ValueError("MATERIAL_RECORD_CHECKPOINT_ARCHIVE_BUDGET")
        if hasattr(source, "seek"):
            source.seek(0)
        payload = torch.load(source, map_location="cpu", weights_only=True)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("MATERIAL_RECORD_CHECKPOINT_DECODE") from exc
    if type(payload) is not dict:
        raise ValueError("MATERIAL_RECORD_CHECKPOINT_SCHEMA")
    return payload


def resolve_record_pointer_checkpoint_v1(path: str | Path, *,
        trusted_checkpoint_sha256: str, max_bytes: int) -> RecordPointerCheckpointBindingV1:
    """Verify one open file descriptor, then extract the exact scorer tensors.

    Supports the two existing unified bundle envelopes and direct reconstruction
    checkpoints for research. No generator/vision/AXIS/MIRA initialization.
    The byte budget covers both archive size and total uncompressed entries.
    """
    if (type(trusted_checkpoint_sha256) is not str or len(trusted_checkpoint_sha256) != 64
            or any(c not in '0123456789abcdef' for c in trusted_checkpoint_sha256)
            or type(max_bytes) is not int or max_bytes < 1):
        raise ValueError("MATERIAL_RECORD_CHECKPOINT_PIN_OR_BUDGET")
    with Path(path).open('rb') as stream:
        digest = sha256(); size = 0
        # Copy verified bytes, rather than reopening a mutable path or trusting
        # a file changed between hashing and deserialization. Budget is explicit.
        snapshot = BytesIO()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            size += len(chunk)
            if size > max_bytes:
                raise ValueError("MATERIAL_RECORD_CHECKPOINT_ARCHIVE_BUDGET")
            digest.update(chunk); snapshot.write(chunk)
        if digest.hexdigest() != trusted_checkpoint_sha256:
            raise ValueError("MATERIAL_RECORD_CHECKPOINT_BYTES_DRIFT")
    snapshot.seek(0)
    payload = _checked_load(snapshot, max_bytes)
    reconstruction_sha = trusted_checkpoint_sha256
    schema = payload.get('schema')
    if schema in BUNDLE_COMPONENTS:
        blobs, pins = payload.get('component_bytes'), payload.get('component_sha256')
        required = BUNDLE_COMPONENTS[schema]
        if (type(blobs) is not dict or type(pins) is not dict
                or set(blobs) != required or set(pins) != required
                or any(type(blobs[k]) is not bytes or sha256(blobs[k]).hexdigest() != pins[k]
                       for k in required)):
            raise ValueError("MATERIAL_RECORD_CHECKPOINT_COMPONENT_DRIFT")
        reconstruction_sha = pins['reconstruction']
        inner = blobs['reconstruction']
        if len(inner) > max_bytes:
            raise ValueError("MATERIAL_RECORD_CHECKPOINT_ARCHIVE_BUDGET")
        payload = _checked_load(BytesIO(inner), max_bytes)
    if payload.get('schema') not in RECONSTRUCTION_SCHEMAS:
        raise ValueError("MATERIAL_RECORD_CHECKPOINT_SCHEMA")
    config, state = payload.get('config'), payload.get('model_state_dict')
    if (type(config) is not dict or config.get('material_domain_policy') not in COORDINATE_SPACES
            or type(config.get('iris')) is not dict or type(state) is not dict):
        raise ValueError("MATERIAL_RECORD_CHECKPOINT_POLICY")
    width = config['iris'].get('local_feature_dim')
    if type(width) is not int or not 1 <= width <= 4096:
        raise ValueError("MATERIAL_RECORD_CHECKPOINT_WIDTH")
    pointer = MaterialOrientedPointerV1(width)
    weights = {k[len(PREFIX):]: v for k,v in state.items() if isinstance(k,str) and k.startswith(PREFIX)}
    if set(weights) != set(pointer.state_dict()):
        raise ValueError("MATERIAL_RECORD_CHECKPOINT_POINTER_KEYS")
    # Do not silently round checkpoint values when instantiating the scorer.
    for k, target in pointer.state_dict().items():
        value = weights[k]
        if (not isinstance(value, torch.Tensor) or value.layout != torch.strided
                or value.shape != target.shape or not value.is_floating_point()
                or not bool(torch.isfinite(value).all())):
            raise ValueError("MATERIAL_RECORD_CHECKPOINT_POINTER_STATE")
    pointer.load_state_dict(weights, strict=True, assign=True)
    pointer.eval().requires_grad_(False)
    return RecordPointerCheckpointBindingV1(trusted_checkpoint_sha256, reconstruction_sha,
        record_pointer_state_sha256_v1(pointer), pointer, config['material_domain_policy'])
