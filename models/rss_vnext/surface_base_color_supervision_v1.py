"""Optional shared-H native base-color objective. Never an admission issuer.

Stage C/E call this after encoding the observations. The caller owns the
independently qualified registry, frame, rights, address and optimizer policy.
The existing five-channel Graphics head is not changed or reinterpreted.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Mapping

import torch
from torch import Tensor, nn

SCHEMA = 'BUSTED.SurfaceBaseColorObjective.v1'
MAX_QUERIES = 65536


def _need(ok, reason):
    if not ok:
        raise ValueError('RSS_BASE_COLOR_' + reason)


def _digest(t):
    t = t.detach().contiguous().cpu()
    metadata = json.dumps([str(t.dtype), list(t.shape)], separators=(',', ':')).encode()
    return sha256(metadata + b'\0' + t.numpy().tobytes()).hexdigest()


def _is_sha(s):
    return isinstance(s, str) and len(s) == 64 and all(c in '0123456789abcdef' for c in s)


class SurfaceBaseColorProjectionV1(nn.Sequential):
    """Three linear-RGB logits; no light/view/teacher features enter the head."""
    def __init__(self, hidden_width: int):
        _need(type(hidden_width) is int and hidden_width > 1, 'HEAD_WIDTH')
        super().__init__(nn.LayerNorm(hidden_width), nn.Linear(hidden_width, 3))


@dataclass(frozen=True)
class NativeBaseColorTargetV1:
    query_xyz: Tensor       # [1,Q,3], independently qualified model/rest frame
    native_face: Tensor     # [1,Q], provenance only
    barycentric: Tensor     # [1,Q,3], provenance only
    material_id: Tensor     # [1,Q], provenance only
    rgb_linear: Tensor      # [1,Q,3], straight source color, not beauty or opacity
    valid: Tensor           # [1,Q], material + frame + address qualification

    def validate(self):
        x = self.query_xyz
        _need(x.ndim == 3 and x.shape[0] == 1 and x.shape[-1] == 3 and 0 < x.shape[1] <= MAX_QUERIES, 'QUERY_SHAPE')
        bq = x.shape[:2]
        for t in (x, self.barycentric, self.rgb_linear):
            _need(t.shape == (*bq, 3) and t.dtype == torch.float32 and t.device == x.device and not t.requires_grad and torch.isfinite(t).all(), 'FLOAT_DOMAIN')
        for t in (self.native_face, self.material_id):
            _need(t.shape == bq and t.dtype == torch.long and t.device == x.device, 'ADDRESS_DOMAIN')
        m = self.valid
        _need(m.shape == bq and m.dtype == torch.bool and m.device == x.device, 'MASK_DOMAIN')
        _need((x.abs() <= 1.000001).all() and ((self.rgb_linear >= 0) & (self.rgb_linear <= 1)).all(), 'VALUE_DOMAIN')
        _need((self.native_face[m] >= 0).all() and (self.material_id[m] >= 0).all() and (self.barycentric[m] >= -1e-6).all() and torch.allclose(self.barycentric[m].sum(-1), torch.ones_like(self.barycentric[m][...,0]), atol=1e-5, rtol=0), 'VALID_ADDRESS')

    def tensor_hashes(self):
        return {k + '_sha256': _digest(getattr(self, k)) for k in ('query_xyz', 'native_face', 'barycentric', 'material_id', 'rgb_linear', 'valid')}


@dataclass(frozen=True)
class BaseColorBindingV1:
    stage: str
    scope: str
    source_asset_sha256: str
    dataset_manifest_sha256: str
    native_receipt_sha256: str
    replay_artifact_sha256: str
    frame_qualification_sha256: str
    address_qualification_sha256: str
    rights_qualification_sha256: str
    observation_binding_sha256: str
    generation_checkpoint_sha256: str

    def fields(self):
        fields = dict(vars(self))
        _need(self.stage in ('C_SLRM', 'E_STRUCTURAL') and isinstance(self.scope, str) and bool(self.scope), 'BINDING_STAGE_SCOPE')
        _need(all(_is_sha(v) for k,v in fields.items() if k.endswith('_sha256')), 'BINDING_DIGEST')
        return fields


def surface_base_color_loss_v1(*, iris, scene_triplanes: Tensor, projection: SurfaceBaseColorProjectionV1,
                               target: NativeBaseColorTargetV1 | None, binding: BaseColorBindingV1,
                               admission_key: str, receipt_registry: Mapping, weight: float):
    """Returns weighted masked linear L1 and count; absent/empty => None,0.

    Registry is launcher-owned, not constructed by the batch or this function.
    Model inputs must already have been encoded; query coordinates are loss-only.
    """
    _need(type(weight) in (float,int) and math.isfinite(weight) and weight >= 0, 'WEIGHT')
    if target is None:
        _need(not admission_key, 'MISSING_TARGET')
        return None, 0
    target.validate()
    expected = dict(schema=SCHEMA, admission_status='QUALIFIED_NATIVE_BASE_COLOR',
                    color_space='LINEAR_RGB', coordinate_authority='QUALIFIED_CANONICAL_REST',
                    address_policy='COORDINATE_FIELD_COMPATIBILITY_QUALIFIED',
                    teacher_role='LOSS_ONLY', query_dtype='torch.float32', **binding.fields(), **target.tensor_hashes())
    receipt = receipt_registry.get(admission_key)
    _need(bool(admission_key) and isinstance(receipt, Mapping) and all(receipt.get(k) == v for k,v in expected.items()), 'RECEIPT_DRIFT')
    _need(isinstance(projection, SurfaceBaseColorProjectionV1), 'PROJECTION_ABI')
    _need(scene_triplanes.device == target.query_xyz.device, 'DEVICE')
    m = target.valid
    count = int(m.sum().item())
    if weight == 0 or not count:
        return None, 0
    # Mask BEFORE query, so unqualified targets never influence H or the loss.
    # FP16/BF16 coordinate rounding merges distinct material addresses.
    # Preserve the sampling grid in FP32, even when the carrier uses AMP.
    x = target.query_xyz[m].reshape(1, count, 3)
    h = iris.query(scene_triplanes.float(), x)['H']
    logits = projection(h)
    _need(logits.shape == (1,count,3) and torch.isfinite(logits).all(), 'PROJECTION_OUTPUT')
    rgb = torch.sigmoid(logits.float())[0]
    return weight * (rgb - target.rgb_linear[m]).abs().mean(), count


def assert_base_color_optimizer_owner_v1(projection, optimizer):
    """Check new head before phase optimizer use; shared-H ownership is external."""
    owned = [id(p) for g in optimizer.param_groups for p in g['params']]
    _need(isinstance(projection, SurfaceBaseColorProjectionV1) and all(p.requires_grad and owned.count(id(p)) == 1 for p in projection.parameters()), 'OPTIMIZER_OWNER')
