from __future__ import annotations

"""TESSA adaptive record operators. No source address table enters opening/emission."""
from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# Bound intermediate feature elements (not total live memory).
RECORD_FEATURE_BLOCK_ELEMENTS = 1 << 20

def _record_chunk_v1(width,slots,*,max_records=None):
    if max_records is not None and (type(max_records) is not int or max_records<1):
        raise ValueError("MATERIAL_RECORD_CHUNK_DOMAIN")
    n=max(1,RECORD_FEATURE_BLOCK_ELEMENTS//(2*width*slots))
    return n if max_records is None else min(n,max_records)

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
        # Counts are either teacher-forced in native encoding or explicit typed D
        # in the V181 bounded packet consumer. The existing free learned-count
        # path still uses argmax. No native coordinates or faces are read.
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
               targets: NativeMaterialRecordTargetsV1,*,max_records_per_block=None) -> MaterialRecordCodeV1:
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
        chunk=_record_chunk_v1(self.width,b,max_records=max_records_per_block)
        # Offsets are already the authoritative flat record serialization.
        # One host copy avoids a GPU synchronization per block. Padding is
        # local to each block and every original slot remains in support.
        offsets=targets.record_offsets.detach().cpu().tolist()
        counts_all=targets.counts
        slot_ids=torch.arange(b,device=values.device)
        def block(x,counts):
            starts=torch.cat((counts.new_zeros(1),counts.cumsum(0)[:-1]))
            invalid=slot_ids[None]>=counts[:,None]
            index=(starts[:,None]+slot_ids[None]).masked_fill(invalid,0)
            packed=x[index].masked_fill(invalid[...,None],0)
            pooled=self.pool(self.pool_queries[None].expand(len(counts),-1,-1),packed,packed,
                key_padding_mask=invalid,need_weights=False)[0]
            return self.encode_code(pooled.flatten(1))
        parts=[]
        for lo in range(0,p,chunk):
            hi=min(p,lo+chunk)
            x=values[offsets[lo]:offsets[hi]]
            counts=counts_all[lo:hi]
            parts.append(checkpoint(block,x,counts,use_reentrant=False)
                if self.training and torch.is_grad_enabled() and p>chunk else block(x,counts))
        return MaterialRecordCodeV1(cells,torch.cat(parts,dim=0))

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

    def open_from_hidden(self, z: MaterialRecordCodeV1, h: Tensor,*,max_records_per_block=None) -> OpenMaterialRecordsV1:
        p, b = len(z.cells), self.policy.max_vertices
        if h.shape != (p, self.width) or h.device != z.cells.device or not bool(torch.isfinite(h).all()):
            raise ValueError("MATERIAL_RECORD_HIDDEN_DOMAIN")
        center = h.new_tensor(self.policy.cell_origin, dtype=torch.float64) + (z.cells.double() + .5) * self.policy.cell_spacing
        chunk=_record_chunk_v1(self.width,b,max_records=max_records_per_block)
        # Exact factorization of W[h;slot]+bias, with unchanged parameters.
        # Slot projection is shared by all records, never detached.
        first,activation,last=self.open_slots
        w=self.width
        slot_projection=F.linear(self.slots,first.weight[:,w:],None)
        def block(x,center,slot_projection):
            record_projection=F.linear(x,first.weight[:,:w],first.bias)
            features=last(activation(record_projection[:,None]+slot_projection[None]))
            # Continuous local coordinates, not a hard cell clamp.
            xyz=(center[:,None]+self.policy.cell_spacing*self.xyz_head(features).double()).float()
            return xyz,features
        parts=[checkpoint(block,x,c,slot_projection,use_reentrant=False)
               if self.training and torch.is_grad_enabled() and p>chunk else block(x,c,slot_projection)
               for x,c in zip(h.split(chunk),center.split(chunk))]
        xyz=torch.cat([x for x,_ in parts],dim=0)
        features=torch.cat([y for _,y in parts],dim=0)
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
    record routing costs O(chunk*8*max(1,ceil(log_8(P)))) after linear key
    pooling; local scoring O(chunk*B). Greedy descent is not global MAP.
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

    ROUTE_RADIX = 8

    @classmethod
    def _route_levels(cls, p: int):
        """Bottom-up (span, node count, packed offset), excluding root."""
        span, offset = 1, 0
        levels = []
        while True:
            count = (p + span - 1) // span
            levels.append((span, count, offset))
            if count <= cls.ROUTE_RADIX:
                return levels
            offset += count
            span *= cls.ROUTE_RADIX

    def _keys(self, opened: RealizedMaterialRecordsV1):
        leaf = self.record_key(opened.record_features)
        # Internal nodes pool all descendant projected record keys. The tree
        # is over contiguous actor-local record addresses, not native labels.
        # Native order is spatially sorted; arbitrary generated order is legal.
        sums = leaf.to(torch.float64 if leaf.dtype == torch.float64 else torch.float32)
        levels = [sums]
        counts = sums.new_ones((len(sums), 1))
        radix = self.ROUTE_RADIX
        while len(sums) > radix:
            pad = (-len(sums)) % radix
            sums = F.pad(sums, (0, 0, 0, pad)).reshape(-1, radix, self.width).sum(1)
            counts = F.pad(counts, (0, 0, 0, pad)).reshape(-1, radix, 1).sum(1)
            levels.append(sums / counts)
        return torch.cat(levels), self.vertex_key(opened.features)

    def _pointer(self, q: Tensor, owner: Tensor, excluded: Tensor, opened: RealizedMaterialRecordsV1,
                 keys, target: Tensor | None = None):
        rk, vk = keys
        offsets = opened.offsets
        p = len(offsets) - 1
        if bool((len(vk) - owner - 1 - (excluded > owner).long() <= 0).any()):
            raise ValueError("MATERIAL_POINTER_NO_LEGAL_ADDRESS_HOLD")
        if target is not None:
            if bool(((target <= owner) | (target == excluded) | (target >= len(vk))).any()):
                raise ValueError("MATERIAL_POINTER_TARGET_DOMAIN")
            target_record = torch.searchsorted(offsets[1:], target.contiguous(), right=True)
        score_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        q = q.to(score_dtype)
        parent = torch.zeros_like(owner)
        route_loss = q.new_zeros(len(q))
        radix = self.ROUTE_RADIX
        # Each node covers a contiguous range of actual vertices. Mask only
        # when that range has no legal address, never on spatial proximity.
        # A normalized conditional at every level gives every legal leaf
        # nonzero support. Free emission uses deterministic greedy descent.
        for span, count, offset in reversed(self._route_levels(p)):
            ids = parent[:, None] * radix + torch.arange(min(radix, count), device=q.device)[None]
            lo = offsets[(ids * span).clamp_max(p)]
            hi = offsets[((ids + 1) * span).clamp_max(p)]
            start = torch.maximum(lo, owner[:, None] + 1)
            available = (hi - start).clamp_min(0) - ((excluded[:, None] >= start) & (excluded[:, None] < hi)).long()
            valid = (ids < count) & (available > 0)
            logits = (q[:, None] * rk[offset + ids.clamp_max(count - 1)].to(score_dtype)).sum(-1) / math.sqrt(self.width)
            logits = logits.masked_fill(~valid, -torch.inf)
            if target is None:
                choice = logits.argmax(-1)
            else:
                choice = target_record // span - parent * radix
                route_loss = route_loss + F.cross_entropy(logits, choice, reduction="none")
            parent = ids.gather(1, choice[:, None]).squeeze(1)
        record = parent
        starts, ends = offsets[:-1], offsets[1:]
        b = int((ends[record] - starts[record]).max())
        ids = starts[record, None] + torch.arange(b, device=q.device)[None]
        valid = (ids < ends[record, None]) & (ids > owner[:, None]) & (ids != excluded[:, None])
        local = (q[:, None] * vk[ids.clamp_max(len(vk) - 1)].to(score_dtype)).sum(-1) / math.sqrt(self.width)
        local = local.masked_fill(~valid, -torch.inf)
        if target is None:
            return starts[record] + local.argmax(-1)
        return route_loss + F.cross_entropy(local, target - starts[record], reduction="none")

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
                # An owner needs TWO distinct strictly greater addresses.
                # Impossible owners have a grammar-forced STOP regardless
                # of the learned logit. Training still scores their STOP.
                keep = (self.stop(c).squeeze(-1) < 0) & (owners+2<len(h))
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
