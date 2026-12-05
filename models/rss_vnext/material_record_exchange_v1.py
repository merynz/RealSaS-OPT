from __future__ import annotations

"""Reciprocal actor-local record and articulation reads, without source IDs."""
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .material_record_codec_v1 import MaterialRecordCodeV1, MaterialRecordCodecV1, OpenMaterialRecordsV1


@dataclass(frozen=True)
class CoupledMaterialRecordLatentsV1:
    surface: MaterialRecordCodeV1
    articulation: Tensor  # [1,J,3+L], distinct row per joint


class MaterialRecordExchangeV1(nn.Module):
    """Every record can read every joint and conversely, from pre-update banks.

    Chunked queries change execution budget, not the attention support. Global
    mean context supplements direct reads, never replaces them. Checkpoint
    training chunks to avoid retaining all attention activations. Total work is
    still O(P*J*H), not claimed subquadratic in the two bank sizes.
    """
    def __init__(self, width: int, heads: int):
        super().__init__()
        self.width = width
        self.s_norm = nn.LayerNorm(width)
        self.a_norm = nn.LayerNorm(width)
        self.s_read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.a_read = nn.MultiheadAttention(width, heads, batch_first=True)
        self.context = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))
        self.s_ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.a_ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def _read(self, attention, query: Tensor, memory: Tensor, chunk: int) -> Tensor:
        def block(q, m):
            return attention(q, m, m, need_weights=False)[0]
        return torch.cat([checkpoint(block, q, memory, use_reentrant=False)
                          if self.training and torch.is_grad_enabled() else block(q, memory)
                          for q in query.split(chunk, dim=1)], dim=1)

    def forward(self, surface: Tensor, articulation: Tensor, *, chunk: int = 256):
        if (type(chunk) is not int or chunk < 1 or surface.ndim != 2 or articulation.ndim != 2
                or not len(surface) or not len(articulation) or surface.shape[-1] != self.width
                or articulation.shape[-1] != self.width or surface.device != articulation.device
                or surface.dtype != articulation.dtype or not bool(torch.isfinite(surface).all())
                or not bool(torch.isfinite(articulation).all())):
            raise ValueError("MATERIAL_RECORD_EXCHANGE_DOMAIN")
        s, a = self.s_norm(surface)[None], self.a_norm(articulation)[None]
        g = self.context(torch.cat((s.mean(1), a.mean(1)), -1))
        sh = surface + self._read(self.s_read, s, a, chunk)[0] + g
        ah = articulation + self._read(self.a_read, a, s, chunk)[0] + g
        return sh + self.s_ff(sh), ah + self.a_ff(ah)


class MaterialRecordArticulationCouplerV1(nn.Module):
    """Use existing TESSA/AXIS feature owners; no duplicated joint decoder."""
    def __init__(self, width: int, code_width: int, heads: int, layers: int):
        super().__init__()
        if layers < 1:
            raise ValueError("MATERIAL_RECORD_EXCHANGE_LAYERS")
        self.encoder = nn.ModuleList(MaterialRecordExchangeV1(width, heads) for _ in range(layers))
        self.decoder = nn.ModuleList(MaterialRecordExchangeV1(width, heads) for _ in range(layers))
        self.code_delta = nn.Linear(width, code_width)

    def encode(self, codec: MaterialRecordCodecV1, surface: MaterialRecordCodeV1,
               joint_xyz: Tensor, joint_features: Tensor, articulation_code: nn.Module,
               *, chunk: int = 256) -> CoupledMaterialRecordLatentsV1:
        if joint_xyz.shape != (len(joint_features), 3):
            raise ValueError("MATERIAL_RECORD_JOINT_XYZ_DOMAIN")
        s, a = codec.project(surface), joint_features
        for layer in self.encoder:
            s, a = layer(s, a, chunk=chunk)
        return CoupledMaterialRecordLatentsV1(
            MaterialRecordCodeV1(surface.cells, surface.codes + self.code_delta(s)),
            torch.cat((joint_xyz, articulation_code(a)), -1)[None])

    def decode(self, codec: MaterialRecordCodecV1, latent: CoupledMaterialRecordLatentsV1,
               articulation_decode: nn.Module, *, chunk: int = 256) -> tuple[OpenMaterialRecordsV1, Tensor]:
        a = latent.articulation
        if a.ndim != 3 or a.shape[0] != 1 or not a.shape[1] or not bool(torch.isfinite(a).all()):
            raise ValueError("MATERIAL_RECORD_ARTICULATION_DOMAIN")
        s, a = codec.project(latent.surface), articulation_decode(a)[0]
        for layer in self.decoder:
            s, a = layer(s, a, chunk=chunk)
        return codec.open_from_hidden(latent.surface, s), a[None]
