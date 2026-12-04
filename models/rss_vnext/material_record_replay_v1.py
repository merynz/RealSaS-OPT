from __future__ import annotations

"""CPU replay of TESSA record opening and face decisions, not model admission.

The consumer supplies the independently selected frozen pointer module. Model
features are evidence, not source truth; no native vertices/faces enter replay.
"""
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import Tensor

from .material_record_codec_v1 import (
    OpenMaterialRecordsV1, RealizedMaterialRecordsV1, MaterialOrientedPointerV1,
)
from .material_record_address_v1 import NativeMaterialRecordTargetsV1

RECORD_REPLAY_POLICY_V1 = "RECORD_COUNT_ORIENTED_RADIX8_POINTER_CPU_FP64_V2"


@dataclass(frozen=True)
class MaterialRecordReplayV1:
    realized: RealizedMaterialRecordsV1
    faces: Tensor


def canonical_oriented_record_faces_v1(faces: Tensor, n: int) -> Tensor:
    if (faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype != torch.long
            or bool(((faces < 0) | (faces >= n)).any())
            or bool(((faces[:, 1:] <= faces[:, :1]).any(-1) | (faces[:, 1] == faces[:, 2])).any())):
        raise ValueError("MATERIAL_RECORD_ORIENTED_FACE_DOMAIN")
    # Canonical owner-first representation; sort rows only, preserving winding
    # and multiplicity. Source duplicates are independently audited elsewhere.
    ix = torch.arange(len(faces), device=faces.device)
    for col in (2, 1, 0):
        ix = ix[torch.argsort(faces[ix, col], stable=True)]
    return faces[ix]


@torch.no_grad()
def replay_material_records_v1(opened: OpenMaterialRecordsV1, pointer: MaterialOrientedPointerV1,
        *, max_faces: int, max_steps_per_owner: int, max_vertices: int, chunk: int = 512) -> MaterialRecordReplayV1:
    """Recompute from all candidate slots and pinned scorer, not emitted faces.

    Canonical CPU FP64 evaluation starts from exact serialized tensor values.
    Does not claim equivalence to arbitrary GPU floating point execution.
    """
    if not isinstance(pointer, MaterialOrientedPointerV1) or any(
            type(v) is not int or v < 1 for v in (max_faces, max_steps_per_owner, max_vertices, chunk)):
        raise ValueError("MATERIAL_RECORD_REPLAY_BUDGET_DOMAIN")
    logits, xyz, features, records = (opened.count_logits, opened.xyz, opened.features, opened.record_features)
    if (logits.ndim != 2 or min(logits.shape) < 1 or xyz.shape != (*logits.shape, 3)
            or features.shape != (*logits.shape, pointer.width) or records.shape != (len(logits), pointer.width)
            or any(not v.is_floating_point() or not bool(torch.isfinite(v).all()) for v in (logits, xyz, features, records))):
        raise ValueError("MATERIAL_RECORD_REPLAY_TENSOR_DOMAIN")
    cpu = OpenMaterialRecordsV1(*(v.detach().cpu().double() for v in (logits, xyz, features, records)))
    counts = cpu.count_logits.argmax(-1) + 1
    if int(counts.sum()) > max_vertices:
        raise ValueError("MATERIAL_RECORD_REPLAY_VERTEX_BUDGET_HOLD")
    realized = cpu.realize()
    scorer = deepcopy(pointer).cpu().double().eval()
    if any(not bool(torch.isfinite(p).all()) for p in scorer.parameters()):
        raise ValueError("MATERIAL_RECORD_REPLAY_SCORER_DOMAIN")
    f = scorer.emit(realized, max_faces=max_faces, max_steps_per_owner=max_steps_per_owner, chunk=chunk)
    return MaterialRecordReplayV1(realized, canonical_oriented_record_faces_v1(f, len(realized.xyz)))


@torch.no_grad()
def require_native_record_topology_v1(replay: MaterialRecordReplayV1, targets: NativeMaterialRecordTargetsV1) -> None:
    """Audit free decoded counts/faces after decoding, not as decoder input."""
    if not torch.equal(replay.realized.offsets.cpu(), targets.record_offsets.cpu()):
        raise ValueError("MATERIAL_RECORD_NATIVE_FREE_COUNT_HOLD")
    expected = canonical_oriented_record_faces_v1(targets.face_addresses.cpu(), len(targets.raw_vertex_ids))
    if not torch.equal(replay.faces.cpu(), expected):
        raise ValueError("MATERIAL_RECORD_NATIVE_FREE_FACE_HOLD")


@torch.no_grad()
def require_material_record_claim_v1(replay: MaterialRecordReplayV1, *, raw_xyz: Tensor,
        record_offsets: Tensor, faces: Tensor) -> None:
    """Check archived proposal against independent replay, not a PASS summary.

    Caller still owns checkpoint/scorer identity and incidence/geometry courts.
    Faces use canonical row ordering; no silent sorting of a claimed archive.
    """
    if (raw_xyz.dtype not in (torch.float32, torch.float64) or raw_xyz.ndim != 3
            or raw_xyz.shape != (1, len(replay.realized.xyz), 3)
            or record_offsets.dtype != torch.long or faces.dtype != torch.long):
        raise ValueError("MATERIAL_RECORD_CLAIM_DOMAIN")
    if not torch.equal(raw_xyz.detach().cpu().double()[0], replay.realized.xyz):
        raise ValueError("MATERIAL_RECORD_CLAIM_XYZ_DRIFT")
    if not torch.equal(record_offsets.detach().cpu(), replay.realized.offsets):
        raise ValueError("MATERIAL_RECORD_CLAIM_OFFSETS_DRIFT")
    if not torch.equal(faces.detach().cpu(), replay.faces):
        raise ValueError("MATERIAL_RECORD_CLAIM_FACE_DRIFT")
