from __future__ import annotations

"""TESSA adaptive record operators. No source address table enters opening/emission."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .material_record_address_v1 import MaterialRecordPolicyV1, NativeMaterialRecordTargetsV1


@dataclass(frozen=True)
class MaterialRecordCodeV1:
    cells: Tensor  # [P,3] structure D, not native counts/XYZ/faces
    codes: Tensor  # [P,L] continuous Z


@dataclass(frozen=True)
class OpenMaterialRecordsV1:
    count_logits: Tensor  # [P,B], count in 1..B
    xyz: Tensor  # [P,B,3], all candidate slots
    features: Tensor  # [P,B,H]
    record_features: Tensor  # [P,H]

    def realize(self, counts: Tensor | None = None) -> RealizedMaterialRecordsV1:
        # Counts supplied only for teacher-forced reconstruction; deployment
        # opens the learned count. No native coordinates or faces are read.
        p, b = self.count_logits.shape
        if counts is None:
            counts = self.count_logits.argmax(-1) + 1
        if (counts.shape != (p,) or counts.dtype != torch.long
                or counts.device != self.xyz.device
                or bool(((counts < 1) | (counts > b)).any())):
            raise ValueError("MATERIAL_RECORD_COUNT_DOMAIN")
        valid = torch.arange(b, device=counts.device)[None] < counts[:, None]
        offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        return RealizedMaterialRecordsV1(self.xyz[valid], self.features[valid],
                                        self.record_features, offsets)


@dataclass(frozen=True)
class RealizedMaterialRecordsV1:
    xyz: Tensor
    features: Tensor
    record_features: Tensor
    offsets: Tensor


class MaterialRecordCodecV1(nn.Module):
    """One learned code per connected local record, with explicit local capacity.

    The native encoder reads raw vertex features (including mechanics context).
    The decoder sees only cell support and learned code. Slot queries are shared
    across records; no actor/source ordinal embedding. B and L are trial ABI
    parameters, not claims of universally sufficient capacity.
    """
    def __init__(self, *, width: int, code_width: int, heads: int,
                 policy: MaterialRecordPolicyV1, pool_queries: int = 4):
        super().__init__()
        policy.validate()
        if min(width, code_width, heads, pool_queries) < 1 or width % heads:
            raise ValueError("MATERIAL_RECORD_CODEC_CONFIG")
        self.policy, self.width, self.code_width = policy, width, code_width
        b = policy.max_vertices
        self.slots = nn.Parameter(torch.randn(b, width) / math.sqrt(width))
        self.native_input = nn.Linear(width + 3, width)
        self.pool_queries = nn.Parameter(torch.randn(pool_queries, width) / math.sqrt(width))
        self.pool = nn.MultiheadAttention(width, heads, batch_first=True)
        self.encode_code = nn.Linear(pool_queries * width, code_width)
        self.decode_code = nn.Linear(code_width + 3, width)
        self.count_head = nn.Linear(width, b)
        self.open_slots = nn.Sequential(nn.Linear(2 * width, 2 * width), nn.GELU(),
                                        nn.Linear(2 * width, width))
        self.xyz_head = nn.Linear(width, 3)

    def encode(self, vertices: Tensor, features: Tensor,
               targets: NativeMaterialRecordTargetsV1) -> MaterialRecordCodeV1:
        n, b = len(vertices), self.policy.max_vertices
        if (targets.policy != self.policy or vertices.shape != (n, 3)
                or features.shape != (n, self.width) or len(targets.raw_vertex_ids) != n
                or features.device != vertices.device or targets.raw_vertex_ids.device != vertices.device
                or not bool(torch.isfinite(vertices).all()) or not bool(torch.isfinite(features).all())
                or not bool((targets.counts <= b).all())):
            raise ValueError("MATERIAL_RECORD_ENCODER_DOMAIN")
        handles = targets.handles(torch.arange(n, device=vertices.device))
        r, slot = handles.unbind(-1)
        raw = targets.raw_vertex_ids
        cells = targets.record_cells
        origin = vertices.new_tensor(self.policy.cell_origin, dtype=torch.float64)
        relative = ((vertices[raw].double() - origin) / self.policy.cell_spacing
                    - cells[r].double()).to(features.dtype)
        values = self.native_input(torch.cat((features[raw], relative), -1)) + self.slots[slot]
        p = len(cells)
        packed = values.new_zeros((p, b, self.width))
        packed[r, slot] = values
        invalid = torch.arange(b, device=vertices.device)[None] >= targets.counts[:, None]
        pooled = self.pool(self.pool_queries[None].expand(p, -1, -1), packed, packed,
                           key_padding_mask=invalid, need_weights=False)[0]
        return MaterialRecordCodeV1(cells, self.encode_code(pooled.flatten(1)))

    def project(self, z: MaterialRecordCodeV1) -> Tensor:
        p = len(z.cells)
        if (z.cells.shape != (p, 3) or z.cells.dtype != torch.long or p < 1
                or z.codes.shape != (p, self.code_width) or z.codes.device != z.cells.device
                or not bool(torch.isfinite(z.codes).all())):
            raise ValueError("MATERIAL_RECORD_CODE_DOMAIN")
        origin = z.codes.new_tensor(self.policy.cell_origin, dtype=torch.float64)
        lower = origin + z.cells.double() * self.policy.cell_spacing
        center = lower + 0.5 * self.policy.cell_spacing
        h = self.decode_code(torch.cat((z.codes, center.to(z.codes.dtype)), -1))
        if not bool(torch.isfinite(h).all()):
            raise ValueError("MATERIAL_RECORD_SUPPORT_RANGE")
        return h

    def open(self, z: MaterialRecordCodeV1) -> OpenMaterialRecordsV1:
        return self.open_from_hidden(z, self.project(z))

    def open_from_hidden(self, z: MaterialRecordCodeV1, h: Tensor) -> OpenMaterialRecordsV1:
        p, b = len(z.cells), self.policy.max_vertices
        if h.shape != (p, self.width) or h.device != z.cells.device or not bool(torch.isfinite(h).all()):
            raise ValueError("MATERIAL_RECORD_HIDDEN_DOMAIN")
        center = h.new_tensor(self.policy.cell_origin, dtype=torch.float64) + (z.cells.double() + .5) * self.policy.cell_spacing
        features = self.open_slots(torch.cat((h[:, None].expand(-1, b, -1),
                                              self.slots[None].expand(p, -1, -1)), -1))
        # Continuous local coordinates, support is a conditioning anchor, not a
        # hard clamp (native boundary vertices remain representable).
        xyz = (center[:, None] + self.policy.cell_spacing * self.xyz_head(features).double()).float()
        return OpenMaterialRecordsV1(self.count_head(h), xyz, features, h)

    def native_loss(self, opened: OpenMaterialRecordsV1, vertices: Tensor,
                    targets: NativeMaterialRecordTargetsV1) -> dict[str, Tensor]:
        if targets.policy != self.policy or len(opened.count_logits) != len(targets.counts):
            raise ValueError("MATERIAL_RECORD_LOSS_DOMAIN")
        realized = opened.realize(targets.counts)
        return {"count": F.cross_entropy(opened.count_logits.float(), targets.counts - 1),
                "position": F.mse_loss(realized.xyz.float(), vertices[targets.raw_vertex_ids].float())}


class MaterialOrientedPointerV1(nn.Module):
    """STOP then global record/local pointers; ordered second pointer reads v.

    Teacher and free-run share the same score functions. No VxV allocation;
    record scoring costs O(chunk*P) and local scoring O(chunk*B). This is
    bounded memory, not a claim of subquadratic total work or trained quality.
    """
    def __init__(self, width: int):
        super().__init__()
        self.width = width
        self.context = nn.Sequential(nn.Linear(3 * width + 1, width), nn.GELU(), nn.Linear(width, width))
        self.stop = nn.Linear(width, 1)
        self.first = nn.Linear(width, width)
        self.second = nn.Linear(2 * width, width)
        self.record_key = nn.Linear(width, width, bias=False)
        self.vertex_key = nn.Linear(width, width, bias=False)
        self.step_direction = nn.Parameter(torch.zeros(width))

    def _context(self, h: Tensor, owner: Tensor, prev: Tensor, step: Tensor) -> Tensor:
        has_prev = prev[:, 0] >= 0
        old = h[prev.clamp_min(0)] * has_prev[:, None, None].to(h.dtype)
        return self.context(torch.cat((h[owner], old.flatten(1), has_prev[:, None].to(h.dtype)), -1)) + torch.log1p(step.to(h.dtype))[:, None] * self.step_direction

    def _keys(self, opened: RealizedMaterialRecordsV1):
        return self.record_key(opened.record_features), self.vertex_key(opened.features)

    def _pointer(self, q: Tensor, owner: Tensor, excluded: Tensor, opened: RealizedMaterialRecordsV1,
                 keys, target: Tensor | None = None):
        rk, vk = keys
        starts, ends = opened.offsets[:-1], opened.offsets[1:]
        available = (ends[None] - torch.maximum(starts[None], owner[:, None] + 1)).clamp_min(0)
        ex_record = torch.searchsorted(ends, excluded.clamp_min(0).contiguous(), right=True)
        available = available - ((torch.arange(len(starts), device=q.device)[None] == ex_record[:, None])
                                 & (excluded[:, None] > owner[:, None])).long()
        if bool((available.sum(-1) == 0).any()):
            raise ValueError("MATERIAL_POINTER_NO_LEGAL_ADDRESS_HOLD")
        score_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        logits = (q.to(score_dtype) @ rk.to(score_dtype).T / math.sqrt(self.width)).masked_fill(available <= 0, -torch.inf)
        if target is None:
            record = logits.argmax(-1)
        else:
            if bool(((target <= owner) | (target == excluded) | (target >= len(vk))).any()):
                raise ValueError("MATERIAL_POINTER_TARGET_DOMAIN")
            record = torch.searchsorted(ends, target.contiguous(), right=True)
        b = int((ends - starts).max())
        ids = starts[record, None] + torch.arange(b, device=q.device)[None]
        valid = (ids < ends[record, None]) & (ids > owner[:, None]) & (ids != excluded[:, None])
        local = (q.to(score_dtype)[:, None] * vk[ids.clamp_max(len(vk) - 1)].to(score_dtype)).sum(-1) / math.sqrt(self.width)
        local = local.masked_fill(~valid, -torch.inf)
        if target is None:
            return starts[record] + local.argmax(-1)
        return F.cross_entropy(logits, record, reduction="none") + F.cross_entropy(
            local, target - starts[record], reduction="none")

    def native_loss(self, opened: RealizedMaterialRecordsV1, targets: NativeMaterialRecordTargetsV1,
                    *, chunk: int = 512) -> dict[str, Tensor]:
        from torch.utils.checkpoint import checkpoint
        if chunk < 1 or not torch.equal(opened.offsets, targets.record_offsets):
            raise ValueError("MATERIAL_POINTER_NATIVE_ADDRESS_DRIFT")
        faces = targets.face_addresses
        owners = faces[:, 0]
        n = len(opened.features)
        if bool(((faces[:, 1:] <= owners[:, None]).any(-1) | (faces[:, 1] == faces[:, 2])).any()):
            raise ValueError("MATERIAL_POINTER_DEGENERATE_SOURCE_FACE_HOLD")
        # Each owner has one terminal event, including isolated vertices.
        prev = torch.full_like(faces[:, 1:], -1)
        if len(faces) > 1:
            prev[1:] = torch.where((owners[1:] == owners[:-1])[:, None], faces[:-1, 1:], prev[1:])
        last = torch.full((n, 2), -1, device=faces.device, dtype=torch.long)
        active = targets.owner_offsets.diff() > 0
        last[active] = faces[targets.owner_offsets[1:][active] - 1, 1:]
        rk, vk = self._keys(opened)
        face_steps = torch.arange(len(faces), device=faces.device) - targets.owner_offsets[owners]
        sums = []
        for i in range(0, len(faces), chunk):
            u, p, vw, cross = owners[i:i+chunk], prev[i:i+chunk], faces[i:i+chunk, 1:], targets.cross_record[i:i+chunk]
            steps = face_steps[i:i+chunk]
            def block(h, rk, vk, u=u, p=p, vw=vw, cross=cross, steps=steps):
                c = self._context(h, u, p, steps)
                stop = F.softplus(self.stop(c).float()).sum()
                v, w = vw.unbind(-1)
                lv = self._pointer(self.first(c), u, u.new_full(u.shape, -1), opened, (rk, vk), v)
                lw = self._pointer(self.second(torch.cat((c, h[v]), -1)), u, v, opened, (rk, vk), w)
                loss = lv + lw
                return torch.stack((stop, loss[~cross].sum(), loss[cross].sum()))
            sums.append(checkpoint(block, opened.features, rk, vk, use_reentrant=False))
        total = torch.stack(sums).sum(0) if sums else opened.features.new_zeros(3).float()
        terminal = []
        for i in range(0, n, chunk):
            u = torch.arange(i, min(i + chunk, n), device=faces.device)
            terminal.append(F.softplus(-self.stop(self._context(opened.features, u, last[u], targets.owner_offsets.diff()[u])).float()).sum())
        result = {"stop": torch.stack(terminal).sum() / n}
        if len(faces):
            result["stop"] = .5 * (result["stop"] + total[0] / len(faces))
        for j, mask, name in ((1, ~targets.cross_record, "within"), (2, targets.cross_record, "cross")):
            if bool(mask.any()):
                result[name] = total[j] / mask.sum()
        return result

    @torch.no_grad()
    def emit(self, opened: RealizedMaterialRecordsV1, *, max_faces: int,
             max_steps_per_owner: int, chunk: int = 512) -> Tensor:
        if min(max_faces, max_steps_per_owner, chunk) < 1:
            raise ValueError("MATERIAL_POINTER_BUDGET_DOMAIN")
        h = opened.features
        keys = self._keys(opened)
        emitted = []
        count = 0
        for owners in torch.arange(len(h), device=h.device).split(chunk):
            prev = owners.new_full((len(owners), 2), -1)
            for step in range(max_steps_per_owner + 1):
                c = self._context(h, owners, prev, owners.new_full(owners.shape, step))
                keep = self.stop(c).squeeze(-1) < 0
                if not bool(keep.any()):
                    break
                if step == max_steps_per_owner:
                    raise ValueError("MATERIAL_POINTER_OWNER_BUDGET_HOLD")
                u, c = owners[keep], c[keep]
                v = self._pointer(self.first(c), u, u.new_full(u.shape, -1), opened, keys)
                w = self._pointer(self.second(torch.cat((c, h[v]), -1)), u, v, opened, keys)
                count += len(u)
                if count > max_faces:
                    raise ValueError("MATERIAL_POINTER_FACE_BUDGET_HOLD")
                emitted.append(torch.stack((u, v, w), -1))
                owners, prev = u, torch.stack((v, w), -1)
        return torch.cat(emitted) if emitted else torch.empty((0, 3), dtype=torch.long, device=h.device)
