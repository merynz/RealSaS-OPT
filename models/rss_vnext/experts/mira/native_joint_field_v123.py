"""V123 candidate for RSSvNextSkinCoupler, not active product dispatch."""
import math
import torch
from torch import nn
import torch.nn.functional as F


class NativeJointFieldV123(nn.Module):
    """Variable-J factorized relation and magnitude readout; no ordinal tables.

    xyz/pivots/parent pivots must share a dimensionless reference chart.
    codes are actual hard-valued FSQ vectors (or zero for matched ablation).
    A caller must remap every joint-addressed tensor together.
    """
    def __init__(self, vertex_dim, joint_dim, code_dim, width=256):
        super().__init__()
        self.vertex_norm = nn.LayerNorm(vertex_dim)
        self.joint_norm = nn.LayerNorm(joint_dim)
        self.vertex = nn.Sequential(nn.Linear(vertex_dim + 3, width), nn.GELU(),
                                    nn.Linear(width, width), nn.GELU())
        self.joint = nn.Sequential(nn.Linear(joint_dim + 6 + code_dim, width), nn.GELU(),
                                   nn.Linear(width, width), nn.GELU())
        self.vout = nn.Linear(width, 2 * width)
        self.jout = nn.Linear(width, 2 * width)
        self.jbias = nn.Linear(width, 2)
        self.local = nn.Sequential(nn.Linear(7, 32), nn.GELU(), nn.Linear(32, 2))
        self.width = width

    def forward(self, vertex_h, xyz, joint_h, pivots, parent_pivots, codes):
        v = self.vertex(torch.cat((self.vertex_norm(vertex_h), xyz), -1))
        j = self.joint(torch.cat((self.joint_norm(joint_h), pivots,
                                  pivots-parent_pivots, codes.flatten(1)), -1))
        v = self.vout(v).reshape(len(v), 2, self.width)
        q = self.jout(j).reshape(len(j), 2, self.width)
        scores = torch.einsum('nkd,jkd->njk', v, q) / math.sqrt(self.width)
        scores = scores + self.jbias(j)[None]
        delta = xyz[:, None] - pivots[None]
        segment = pivots - parent_pivots
        start = xyz[:, None] - parent_pivots[None]
        t = ((start * segment).sum(-1) / segment.square().sum(-1).clamp_min(1e-10)).clamp(0, 1)
        distance = (start - t[..., None] * segment).norm(dim=-1)
        geo = torch.cat((delta, delta.norm(dim=-1, keepdim=True), distance[..., None],
                         t[..., None], segment.norm(dim=-1)[None, :, None].expand(len(v), -1, -1)), -1)
        scores = scores + self.local(geo)
        return scores[..., 0], scores[..., 1]


def decode_native_joint_field_v123(support, weight, cap=12):
    """Hard support, no teacher at decode. Report every fallback/overflow."""
    mask = support >= 0
    empty = ~mask.any(-1)
    overflow = mask.sum(-1) > cap
    if bool(empty.any()):
        mask[empty, support[empty].argmax(-1)] = True
    if bool(overflow.any()):
        rows = torch.where(overflow)[0]
        # Rank by relation confidence; weight magnitude is not membership.
        idx = support[rows].masked_fill(~mask[rows], -torch.inf).topk(cap, dim=-1).indices
        mask[rows] = False
        mask[rows[:, None], idx] = True
    return weight.masked_fill(~mask, -torch.inf).softmax(-1), empty, overflow
