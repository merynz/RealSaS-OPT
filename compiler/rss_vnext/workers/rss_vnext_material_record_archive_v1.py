from __future__ import annotations

"""Record topology evidence in the existing Shape/Mesh archive vocabulary.

No checkpoint digest or budget supplied by a proposal is trusted. This is a
research candidate court, not permission to mint a CanonicalMeshIR.
"""
from dataclasses import asdict, dataclass
from collections.abc import Mapping

import numpy as np
import torch
from torch import Tensor

from .rss_vnext_material_record_release_v1 import RecordPointerCheckpointBindingV1
from .rss_vnext_material_record_replay_v1 import RECORD_PROOF_FIELDS, replay_record_material_proof_v1

ABI = "EXPLICIT_MATERIAL_RECORD_MESH_V1"
AUTHORITY = "UNQUALIFIED_EXPLICIT_MATERIAL_RECORD_SURFACE_ONLY"
POLICY = "PINNED_RECORD_ARCHIVE_REPLAY_V1"
PREFIX = "tessa_record_"
FAN_FIELDS = ("corner_fan_ids", "vertex_fan_counts", "ambiguous_edges")
PROOF_FIELDS = RECORD_PROOF_FIELDS - {"faces"}
RECORD_ARCHIVE_KEYS = frozenset(PREFIX + k for k in PROOF_FIELDS | set(FAN_FIELDS))


@dataclass(frozen=True)
class RecordArchiveBudgetV1:
    max_faces: int
    max_steps_per_owner: int
    max_vertices: int
    max_candidate_slots: int
    chunk: int = 512

    def validate(self):
        if any(type(x) is not int or x < 1 for x in asdict(self).values()):
            raise ValueError("MATERIAL_RECORD_ARCHIVE_BUDGET_DOMAIN")


def _exact_archive_tensor(t: Tensor) -> Tensor:
    if not isinstance(t, Tensor) or t.layout != torch.strided:
        raise ValueError("MATERIAL_RECORD_ARCHIVE_TENSOR_DOMAIN")
    if t.is_floating_point():
        # FP16/BF16 values are exactly representable in FP32. FP64 stays FP64.
        t = t.to(torch.float64 if t.dtype == torch.float64 else torch.float32)
    elif t.dtype != torch.long:
        raise ValueError("MATERIAL_RECORD_ARCHIVE_TENSOR_DOMAIN")
    if not bool(torch.isfinite(t).all()):
        raise ValueError("MATERIAL_RECORD_ARCHIVE_TENSOR_DOMAIN")
    return t.detach().cpu().contiguous()


def _replay(proof, binding, budget):
    if type(binding) is not RecordPointerCheckpointBindingV1 or type(budget) is not RecordArchiveBudgetV1:
        raise ValueError("MATERIAL_RECORD_ARCHIVE_TRUST_REQUIRED")
    budget.validate()
    for pin in (binding.checkpoint_sha256, binding.reconstruction_sha256, binding.pointer_sha256):
        if type(pin) is not str or len(pin) != 64 or any(c not in '0123456789abcdef' for c in pin):
            raise ValueError("MATERIAL_RECORD_ARCHIVE_PIN_DOMAIN")
    replay = replay_record_material_proof_v1(proof, pointer=binding.pointer,
        trusted_pointer_sha256=binding.pointer_sha256,
        coordinate_space=binding.coordinate_space, **asdict(budget))
    receipt = dict(policy=POLICY, checkpoint_sha256=binding.checkpoint_sha256,
        reconstruction_sha256=binding.reconstruction_sha256,
        budgets=asdict(budget), **{k:v for k,v in replay.items() if k not in FAN_FIELDS and k != 'policy'},
        proof_policy=replay['policy'], canonical_mesh_qualified=False,
        incidence_policy="RAW_RECORD_ONLY_INCIDENCE_QUALIFICATION_OPEN")
    if binding.coordinate_space == "ANATOMICAL_REFERENCE_V1":
        # Checkpoint-owned coordinate policy; never taken from proposal.
        # This is raw reference topology proof, not bind or observation proof.
        receipt.update(material_domain_policy=binding.material_policy,
            coordinate_space=binding.coordinate_space,
            bind_reference_observation_relation_qualified=False)
    return replay, receipt


def encode_record_archive_v1(proof: Mapping[str, Tensor], *, faces: Tensor, xyz: Tensor,
        binding: RecordPointerCheckpointBindingV1, budget: RecordArchiveBudgetV1):
    """Export exact proof arrays; actual mesh must use the same raw addresses."""
    if not isinstance(proof, Mapping) or set(proof) != RECORD_PROOF_FIELDS:
        raise ValueError("MATERIAL_RECORD_ARCHIVE_FIELDS")
    p = {k:_exact_archive_tensor(v) for k,v in proof.items()}
    if not torch.equal(p['faces'], _exact_archive_tensor(faces)) or not torch.equal(p['raw_xyz'], _exact_archive_tensor(xyz)):
        raise ValueError("MATERIAL_RECORD_ARCHIVE_MESH_DRIFT")
    replay, receipt = _replay(p, binding, budget)
    arrays = {PREFIX+k:p[k] for k in PROOF_FIELDS}
    arrays.update({PREFIX+k:replay[k].cpu() for k in FAN_FIELDS})
    return arrays, receipt


def replay_record_archive_v1(arrays: Mapping[str, np.ndarray], receipt: dict, *,
        binding: RecordPointerCheckpointBindingV1, budget: RecordArchiveBudgetV1):
    """Reopen Shape arrays, using consumer-owned release binding and budgets."""
    if (not isinstance(arrays, Mapping) or {k for k in arrays if k.startswith(PREFIX)} != RECORD_ARCHIVE_KEYS
            or not {'tessa_candidate_faces','tessa_candidate_base_vertices','tessa_candidate_rest_vertices'} <= set(arrays)):
        raise ValueError("MATERIAL_RECORD_ARCHIVE_FIELDS")
    def read(k):
        v = arrays[k]
        if not isinstance(v, np.ndarray) or v.dtype not in (np.dtype('float32'),np.dtype('float64'),np.dtype('int64')):
            raise ValueError("MATERIAL_RECORD_ARCHIVE_ARRAY_DOMAIN")
        return torch.from_numpy(v)
    proof = {k:read(PREFIX+k) for k in PROOF_FIELDS}
    proof['faces'] = read('tessa_candidate_faces')
    for k in ('tessa_candidate_base_vertices','tessa_candidate_rest_vertices'):
        if not torch.equal(read(k), proof['raw_xyz']):
            raise ValueError("MATERIAL_RECORD_ARCHIVE_MESH_DRIFT")
    replay, expected = _replay(proof, binding, budget)
    if receipt != expected:
        raise ValueError("MATERIAL_RECORD_ARCHIVE_RECEIPT_DRIFT")
    for k in FAN_FIELDS:
        a=read(PREFIX+k)
        if a.dtype != torch.long or not torch.equal(a, replay[k]):
            raise ValueError("MATERIAL_RECORD_ARCHIVE_FAN_DRIFT")
    return expected
