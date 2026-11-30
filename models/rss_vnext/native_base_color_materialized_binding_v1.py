"""Bind reviewed appearance candidates; never issue qualification or admission."""
from __future__ import annotations
from collections.abc import Mapping
from hashlib import sha256
from pathlib import Path
import io
import json
import numpy as np
import torch
from .surface_base_color_supervision_v1 import (
    BaseColorBindingV1, NativeBaseColorTargetV1, SCHEMA, MAX_QUERIES,
)

REVIEW_SCHEMA = 'BUSTED.NativeBaseColorMaterializedInputs.v1'
REVIEW_STATUS = 'QUALIFIED_NATIVE_BASE_COLOR_MATERIALIZED_INPUTS'


def need(ok, reason):
    if not ok:
        raise ValueError('RSS_NATIVE_BASE_COLOR_' + reason)


def pinned(path, expected, limit):
    path = Path(path)
    need(not path.is_symlink() and path.is_file() and path.stat().st_size <= limit, 'FILE_DOMAIN')
    raw = path.read_bytes()
    need(len(raw) <= limit and sha256(raw).hexdigest() == expected, 'FILE_HASH')
    return raw


def bind_materialized_base_color_v1(*, directory, mask_path, binding: BaseColorBindingV1,
                                    canonical_frame_sha256, review_key, review_registry,
                                    admission_key, teacher_registry, device='cpu'):
    """Return a loss-only target with an independently reviewed row mask.

    The caller MUST derive binding from live stage conditioning and trusted
    source admission, not from the appearance candidate. The two registries
    are independently issued and launcher-owned. No implicit all-true mask.
    V1 accepts direct surface color only; never source beauty or render alpha.
    """
    fields = binding.fields()
    expected = dict(schema=REVIEW_SCHEMA, admission_status=REVIEW_STATUS,
                    scope=binding.scope, source_asset_sha256=binding.source_asset_sha256,
                    dataset_manifest_sha256=binding.dataset_manifest_sha256,
                    native_receipt_sha256=binding.native_receipt_sha256,
                    artifact_sha256=binding.replay_artifact_sha256,
                    canonical_frame_sha256=canonical_frame_sha256,
                    frame_qualification_sha256=binding.frame_qualification_sha256,
                    address_qualification_sha256=binding.address_qualification_sha256,
                    rights_qualification_sha256=binding.rights_qualification_sha256,
                    source_rights_independently_verified=True,
                    canonical_frame_independently_verified=True,
                    source_color_independently_verified=True,
                    coordinate_field_compatibility_independently_verified=True,
                    teacher_role='LOSS_ONLY', opacity_authority=False)
    row = review_registry.get(review_key)
    need(bool(review_key) and isinstance(row, Mapping) and all(row.get(k) == v for k,v in expected.items()), 'REVIEW_REQUIRED')
    for key in ('report_sha256', 'qualified_mask_sha256', 'canonical_frame_sha256'):
        value = row.get(key)
        need(isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value), 'REVIEW_DIGEST')
    root = Path(directory)
    need(not root.is_symlink() and root.is_dir(), 'DIRECTORY')
    report = json.loads(pinned(root/'REPORT.json', row['report_sha256'], 4*1024*1024))
    need(report.get('schema') == 'BUSTED.First97DirectSurfaceColorCandidate.v1' and
         report.get('source_sampling') == 'NATIVE_TRIANGLE_AREA_NOT_CAMERA' and
         report.get('coordinate_authority') == 'NUMERIC_DISPLAY_FRAME_CANDIDATE' and
         all(report.get(k) is False for k in ('teacher_admission','model_batch_bound','training_started')), 'REPORT_DOMAIN')
    for k in ('scope','source_asset_sha256','native_receipt_sha256','canonical_frame_sha256','artifact_sha256'):
        need(report.get(k)==expected[k], 'REPORT_IDENTITY:'+k)
    need(report.get('manifest_sha256')==binding.dataset_manifest_sha256, 'REPORT_MANIFEST')
    raw = pinned(root/'DIRECT_SURFACE_COLOR_CANDIDATE.npz',binding.replay_artifact_sha256,16*1024*1024)
    mask_raw = pinned(mask_path,row['qualified_mask_sha256'],MAX_QUERIES+4096)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        q = report['query_count']
        need(type(q) is int and 0<q<=MAX_QUERIES, 'QUERY_COUNT')
        shapes={'query_xyz':((1,q,3),np.float32),'barycentric':((1,q,3),np.float32),'rgb_linear':((1,q,3),np.float32),
                'native_face':((1,q),np.int64),'material_id':((1,q),np.int64),
                'numeric_candidate_mask':((1,q),np.bool_),'trainer_mask':((1,q),np.bool_)}
        arrays={k:z[k] for k in shapes}
        need(all(arrays[k].shape==shape and arrays[k].dtype==dtype for k,(shape,dtype) in shapes.items()),'ARRAY_DOMAIN')
    mask=np.load(io.BytesIO(mask_raw),allow_pickle=False)
    need(isinstance(mask,np.ndarray) and mask.dtype==np.bool_ and mask.shape==(1,q) and mask.any() and not arrays['trainer_mask'].any() and not (mask & ~arrays['numeric_candidate_mask']).any(),'MASK_DOMAIN')
    # Independently reject exact FP32 conflicting RGB rows even if a review
    # mask claims they are compatible. Near-surface qualification is external.
    xyz=arrays['query_xyz'][mask]; rgb=arrays['rgb_linear'][mask]
    _,inv=np.unique(xyz,axis=0,return_inverse=True); inv=inv.reshape(-1)
    lo=np.full((int(inv.max())+1,3),np.inf,np.float32); hi=np.full_like(lo,-np.inf)
    np.minimum.at(lo,inv,rgb); np.maximum.at(hi,inv,rgb)
    need(np.isfinite(lo).all() and np.isfinite(hi).all() and not ((hi-lo)>5e-5).any(),'EXACT_COORDINATE_CONFLICT')
    t=NativeBaseColorTargetV1(**{k:torch.from_numpy(arrays[k].copy()).to(device) for k in ('query_xyz','native_face','barycentric','material_id','rgb_linear')},valid=torch.from_numpy(mask.copy()).to(device))
    t.validate()
    required=dict(schema=SCHEMA,admission_status='QUALIFIED_NATIVE_BASE_COLOR',color_space='LINEAR_RGB',
                  coordinate_authority='QUALIFIED_CANONICAL_REST',address_policy='COORDINATE_FIELD_COMPATIBILITY_QUALIFIED',
                  teacher_role='LOSS_ONLY',query_dtype='torch.float32',**fields,**t.tensor_hashes())
    receipt=teacher_registry.get(admission_key)
    need(bool(admission_key) and isinstance(receipt,Mapping) and all(receipt.get(k)==v for k,v in required.items()),'OBJECTIVE_RECEIPT_REQUIRED')
    return t
