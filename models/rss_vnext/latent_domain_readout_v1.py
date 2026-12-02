"""Candidate adapter between independently available pre-decode latent banks.

Not a new geometry encoder, not a decoder, and not a provenance certificate.
The caller must supply generated latent banks in generation, native AE banks
only in reconstruction; shape checks cannot certify absence of teacher leakage.
The surface bank may have different cardinality from query rows.
"""
from dataclasses import dataclass
import torch
from torch import nn
from .reference_mechanical_operators_v1 import CrossAttention


@dataclass(frozen=True)
class LatentBanks:
    surface: torch.Tensor
    articulation: torch.Tensor


class LatentDomainReadout(nn.Module):
    """Independent projections and ordered surface -> articulation CA.

    Query features are supplied by the existing domain (IRIS/support, or
    indexed vertex latent + normal + carrier). No final mesh input/lookup.
    The bank producers and their loss ownership stay outside this module.
    This ordering is an explicit integration choice, not source parity.
    """
    def __init__(self, *, query_dim, surface_dim, articulation_dim, width, heads):
        super().__init__()
        if min(query_dim, surface_dim, articulation_dim, width, heads) < 1 or width % heads:
            raise ValueError('LATENT_READOUT_CONFIG')
        self.query = nn.Linear(query_dim, width)
        self.surface = nn.Linear(surface_dim, width)
        self.articulation = nn.Linear(articulation_dim, width)
        self.surface_norm = nn.LayerNorm(width)
        self.articulation_norm = nn.LayerNorm(width)
        self.surface_attention = CrossAttention(width, heads)
        self.articulation_attention = CrossAttention(width, heads)

    def forward(self, query, banks):
        items = (query, banks.surface, banks.articulation)
        widths = (self.query.in_features, self.surface.in_features, self.articulation.in_features)
        if any(x.ndim != 3 or x.shape[0] != query.shape[0] or not x.shape[1] or x.shape[-1] != w or not x.is_floating_point() or not bool(torch.isfinite(x).all()) for x,w in zip(items,widths)):
            raise ValueError('LATENT_READOUT_DOMAIN')
        if len({x.device for x in items}) != 1 or len({x.dtype for x in items}) != 1:
            raise ValueError('LATENT_READOUT_FRAME')
        h = self.query(query)
        h = h + self.surface_attention(self.surface_norm(h), self.surface(banks.surface))
        return h + self.articulation_attention(self.articulation_norm(h), self.articulation(banks.articulation))
