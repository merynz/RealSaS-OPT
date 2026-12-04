from __future__ import annotations

"""Compiler-side record evidence court, before product archive activation.

A trusted caller must resolve the scorer digest from the released checkpoint.
A digest supplied solely by the proposal is NOT a trust anchor.
"""
from hashlib import sha256
import json
from collections.abc import Mapping

import torch
from torch import Tensor

from models.rss_vnext.material_record_codec_v1 import MaterialOrientedPointerV1, OpenMaterialRecordsV1
from models.rss_vnext.material_record_replay_v1 import (
    RECORD_REPLAY_POLICY_V1, replay_material_records_v1, require_material_record_claim_v1,
)
from models.rss_vnext.material_corner_fans_v1 import material_corner_fans_v1

RECORD_PROOF_POLICY = "PINNED_RADIX8_RECORD_POINTER_AND_RAW_CORNER_FANS_V2"
RECORD_PROOF_FIELDS = frozenset(("count_logits", "slot_xyz", "slot_features", "record_features",
                                 "raw_xyz", "record_offsets", "faces"))


def record_pointer_state_sha256_v1(pointer: MaterialOrientedPointerV1) -> str:
    """Canonical digest of scorer type, width and exact serialized weights."""
    if type(pointer) is not MaterialOrientedPointerV1:
        raise ValueError("MATERIAL_RECORD_POINTER_TYPE")
    h = sha256()
    h.update((RECORD_PROOF_POLICY + ":" + str(pointer.width)).encode("ascii"))
    for name, t in sorted(pointer.state_dict().items()):
        x = t.detach().cpu().contiguous()
        if not x.is_floating_point() or not bool(torch.isfinite(x).all()):
            raise ValueError("MATERIAL_RECORD_POINTER_WEIGHT_DOMAIN")
        metadata = json.dumps([name, str(x.dtype), list(x.shape)], separators=(",", ":")).encode("utf8")
        raw = x.reshape(-1).view(torch.uint8).numpy().tobytes()
        for part in (metadata, raw):
            h.update(len(part).to_bytes(8, "big")); h.update(part)
    return h.hexdigest()


@torch.no_grad()
def replay_record_material_proof_v1(proof: Mapping[str, Tensor], *,
        pointer: MaterialOrientedPointerV1, trusted_pointer_sha256: str,
        max_faces: int, max_steps_per_owner: int, max_vertices: int,
        max_candidate_slots: int, chunk: int = 512,
        coordinate_space: str = "SOURCE_BIND_V1") -> dict:
    """Replay discrete decisions and measure raw topology; never mint PASS.

    The budgets and trusted digest are consumer-owned, not chosen by the
    proposal. Reject contradictory geometry/addresses. Do not equate fan
    counts, duplicate faces or ambiguous edges with a physical seam policy.
    """
    if (type(trusted_pointer_sha256) is not str or len(trusted_pointer_sha256) != 64
            or record_pointer_state_sha256_v1(pointer) != trusted_pointer_sha256):
        raise ValueError("MATERIAL_RECORD_POINTER_RELEASE_BINDING_DRIFT")
    if (not isinstance(proof, Mapping) or set(proof) != RECORD_PROOF_FIELDS
            or any(not isinstance(t, Tensor) for t in proof.values())
            or type(max_candidate_slots) is not int or max_candidate_slots < 1
            or proof["count_logits"].numel() > max_candidate_slots):
        raise ValueError("MATERIAL_RECORD_PROOF_DOMAIN_OR_BUDGET")
    opened = OpenMaterialRecordsV1(proof["count_logits"], proof["slot_xyz"],
                                    proof["slot_features"], proof["record_features"])
    replay = replay_material_records_v1(opened, pointer, max_faces=max_faces,
        max_steps_per_owner=max_steps_per_owner, max_vertices=max_vertices, chunk=chunk)
    require_material_record_claim_v1(replay, raw_xyz=proof["raw_xyz"],
        record_offsets=proof["record_offsets"], faces=proof["faces"])
    xyz, faces = replay.realized.xyz, replay.faces
    if coordinate_space not in ("SOURCE_BIND_V1", "ANATOMICAL_REFERENCE_V1"):
        raise ValueError("MATERIAL_RECORD_PROOF_COORDINATE_POLICY")
    if (not len(faces) or not bool(torch.isfinite(xyz).all())
            or (coordinate_space == "SOURCE_BIND_V1" and bool((xyz.abs() > 1.00001).any()))):
        raise ValueError("MATERIAL_RECORD_PROOF_FRAME_OR_EMPTY_HOLD")
    # V8 physical coordinates are not quantization bins. Measure the
    # triangle metric in double and reject overflow, rather than clipping
    # extended anatomy or letting infinite area pass.
    tri = xyz.double()[faces]
    area2 = torch.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0], dim=-1).norm(dim=-1)
    if not bool(torch.isfinite(area2).all()) or bool((area2 <= 1e-10).any()):
        raise ValueError("MATERIAL_RECORD_PROOF_DEGENERATE_FACE_HOLD")
    fans = material_corner_fans_v1(faces, len(xyz))
    return dict(policy=RECORD_PROOF_POLICY, replay_policy=RECORD_REPLAY_POLICY_V1,
        pointer_sha256=trusted_pointer_sha256, raw_corner_fans=fans.summary(),
        corner_fan_ids=fans.corner_fan_ids, vertex_fan_counts=fans.vertex_fan_counts,
        ambiguous_edges=fans.ambiguous_edges, authority="REPLAYED_PROPOSAL_NOT_QUALIFIED_MESH")
