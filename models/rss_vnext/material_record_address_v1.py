from __future__ import annotations

"""Exact TESSA native record targets. No learned decoder or admission authority.

Partition raw vertices in the explicitly selected coordinate space, never faces or mechanical instances. Flat addresses
are a serialization of (record, local index), not anatomy or student input.
"""
from collections import deque
from dataclasses import dataclass
import math

import torch
from torch import Tensor


@dataclass(frozen=True)
class MaterialRecordPolicyV1:
    """Explicit coordinate-space origin, half-open cell spacing and local budget."""
    cell_origin: tuple[float, float, float]
    cell_spacing: float
    max_vertices: int
    coordinate_space: str = "SOURCE_BIND_V1"

    def validate(self) -> None:
        if (len(self.cell_origin) != 3 or not all(math.isfinite(x) for x in self.cell_origin)
                or not math.isfinite(self.cell_spacing) or self.cell_spacing <= 0
                or type(self.max_vertices) is not int or self.max_vertices < 1
                or self.coordinate_space not in ("SOURCE_BIND_V1", "ANATOMICAL_REFERENCE_V1")):
            raise ValueError("MATERIAL_RECORD_POLICY_DOMAIN")


@dataclass(frozen=True)
class NativeMaterialRecordTargetsV1:
    policy: MaterialRecordPolicyV1
    record_cells: Tensor  # [P,3] integer coordinate-space cells, repeated cells allowed
    record_offsets: Tensor  # [P+1], flat address range of each record
    raw_vertex_ids: Tensor  # [V], flat address -> raw vertex
    raw_to_flat: Tensor  # [V], raw vertex -> flat address
    face_addresses: Tensor  # [F,3] oriented global flat handles, owner first
    face_corner_ids: Tensor  # [F,3] exact source corner IDs in same orientation
    owner_offsets: Tensor  # [V+1], face sequence ranges; STOP at end of each
    cross_record: Tensor  # [F] separate loss stratum, NOT a seam

    @property
    def counts(self) -> Tensor:
        return self.record_offsets.diff()

    def handles(self, flat: Tensor) -> Tensor:
        """Convert a flat actor address to (record, local vertex)."""
        if flat.dtype != torch.long or (flat.numel() and
                (int(flat.min()) < 0 or int(flat.max()) >= len(self.raw_vertex_ids))):
            raise ValueError("MATERIAL_RECORD_HANDLE_DOMAIN")
        offsets = self.record_offsets.to(flat.device)
        p = torch.searchsorted(offsets[1:], flat.contiguous(), right=True)
        return torch.stack((p, flat - offsets[p]), dim=-1)

    def restore_faces(self) -> Tensor:
        raw = self.raw_vertex_ids[self.face_addresses]
        result = torch.empty_like(raw).flatten()
        result[self.face_corner_ids.flatten()] = raw.flatten()
        return result.reshape_as(raw)

    def encode_corners(self, corners: Tensor) -> Tensor:
        if corners.shape[:2] != self.face_addresses.shape:
            raise ValueError("MATERIAL_RECORD_CORNER_DOMAIN")
        return corners.flatten(0, 1)[self.face_corner_ids.to(corners.device)]

    def restore_corners(self, corners: Tensor) -> Tensor:
        if corners.shape[:2] != self.face_addresses.shape:
            raise ValueError("MATERIAL_RECORD_CORNER_DOMAIN")
        ids = self.face_corner_ids.to(corners.device).flatten()
        raw = torch.empty_like(corners.flatten(0, 1))
        raw[ids] = corners.flatten(0, 1)
        return raw.reshape_as(corners)


def native_material_record_targets_v1(vertices: Tensor, faces: Tensor, *,
        policy: MaterialRecordPolicyV1) -> NativeMaterialRecordTargetsV1:
    """Construct lossless native targets in O(V+F) graph storage.

    CPU FP64 explicitly selected coordinates define cells. The unbounded integer lattice has
    no special outer boundary. The policy and derived addresses are versioned
    teacher data, not source truth or a latent-capacity recommendation.
    """
    policy.validate()
    if (vertices.ndim != 2 or vertices.shape[1] != 3 or not len(vertices)
            or not vertices.is_floating_point() or not bool(torch.isfinite(vertices).all())
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype != torch.long
            or faces.device != vertices.device or (faces.numel() and
                (int(faces.min()) < 0 or int(faces.max()) >= len(vertices)))):
        raise ValueError("MATERIAL_RECORD_NATIVE_DOMAIN")
    device = vertices.device
    x = vertices.detach().cpu().double()
    f = faces.detach().cpu()
    cell_float = torch.floor((x - x.new_tensor(policy.cell_origin)) / policy.cell_spacing)
    # Reject precision-overflow cells rather than alias distinct support.
    if not bool(torch.isfinite(cell_float).all()) or bool((cell_float.abs() >= 2**53).any()):
        raise ValueError("MATERIAL_RECORD_CELL_RANGE")
    cells = [tuple(q) for q in cell_float.long().tolist()]
    xyz = x.tolist()
    n = len(xyz)
    keys = [(cells[i], tuple(xyz[i]), i) for i in range(n)]
    order = sorted(range(n), key=keys.__getitem__)
    adjacency = [set() for _ in range(n)]
    for a, b, c in f.tolist():
        for u, v in ((a, b), (b, c), (c, a)):
            if u != v and cells[u] == cells[v]:
                adjacency[u].add(v)
                adjacency[v].add(u)
    adjacency = [sorted(row, key=keys.__getitem__) for row in adjacency]
    used = [False] * n
    raw_ids, offsets, record_cells = [], [0], []
    for seed in order:
        if used[seed]:
            continue
        used[seed] = True
        q = deque([seed])
        record = []
        # Mark at enqueue, limiting enqueued+emitted rows to B. Unvisited
        # remainder gets its own connected record on a later seed.
        while q:
            u = q.popleft()
            record.append(u)
            for v in adjacency[u]:
                if len(record) + len(q) >= policy.max_vertices:
                    break
                if not used[v]:
                    used[v] = True
                    q.append(v)
        raw_ids.extend(record)
        offsets.append(len(raw_ids))
        record_cells.append(cells[seed])
    raw = torch.tensor(raw_ids, dtype=torch.long)
    inverse = torch.empty_like(raw)
    inverse[raw] = torch.arange(n)
    rec_offsets = torch.tensor(offsets, dtype=torch.long)
    addressed = inverse[f]
    # Cycle, never sort three corners. Tied minimum (degenerate raw source)
    # uses first corner; source validity is a separate court.
    rotation = addressed.argmin(-1)
    perm = (torch.arange(3)[None, :] + rotation[:, None]) % 3
    addressed = addressed.gather(1, perm)
    corner_ids = torch.arange(f.numel()).reshape_as(f).gather(1, perm)
    # Stable lexicographic (owner,v,w,source-face) order, no duplicate removal.
    ix = torch.arange(len(f))
    for col in (2, 1, 0):
        ix = ix[torch.argsort(addressed[ix, col], stable=True)]
    addressed, corner_ids = addressed[ix], corner_ids[ix]
    counts = torch.bincount(addressed[:, 0], minlength=n)
    owner_offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    record = torch.searchsorted(rec_offsets[1:], addressed.contiguous(), right=True)
    cross = (record != record[:, :1]).any(-1)
    return NativeMaterialRecordTargetsV1(policy,
        torch.tensor(record_cells, dtype=torch.long, device=device),
        rec_offsets.to(device), raw.to(device), inverse.to(device),
        addressed.to(device), corner_ids.to(device), owner_offsets.to(device), cross.to(device))
