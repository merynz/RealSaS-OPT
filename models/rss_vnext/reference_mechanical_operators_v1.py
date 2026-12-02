"""Paper-derived mechanical operators, arXiv:2611.02902v2 sections 3.2-3.5.

The input mesh field is an explicit dependency, not an H240 replacement.
Published equations are preserved. Unpublished heads, depths, Fourier bands,
EdgeConv aggregation and reciprocal update order are explicit choices.
This module is not a claim of complete reference or checkpoint parity.
"""
import math
import torch
from torch import nn
from torch.nn import functional as F


class CrossAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True, dropout=0.)

    def forward(self, query, memory):
        return self.attn(query, memory, memory, need_weights=False)[0]


def skeleton_paths(parents):
    p = tuple(parents)
    if not p or any(type(v) is not int or v < -1 or v >= i for i, v in enumerate(p)) or p[0] != -1 or p.count(-1) != 1:
        raise ValueError('REFERENCE_CAUSAL_TREE_REQUIRED')
    children = [[] for _ in p]
    for i, j in enumerate(p):
        if j >= 0:
            children[j].append(i)
    paths = []
    for i, ch in enumerate(children):
        if i == 0 or len(ch) != 1:
            for j in ch:
                path = [i, j]
                while len(children[path[-1]]) == 1:
                    path.append(children[path[-1]][0])
                paths.append(path)
    return paths or [[0]]


class HierarchicalJointEncoder(nn.Module):
    def __init__(self, width, heads, bands):
        super().__init__()
        self.register_buffer('frequency', math.pi * 2. ** torch.arange(bands))
        self.embed = nn.Linear(3 + 6 * bands, width)
        self.norm = nn.LayerNorm(width)
        self.mesh = CrossAttention(width, heads)
        self.fuse = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, xyz, mesh, parents):
        if xyz.ndim != 3 or xyz.shape[1:] != (len(parents), 3):
            raise ValueError('REFERENCE_JOINT_DOMAIN')
        a = (xyz[..., None] * self.frequency.to(xyz)).flatten(-2)
        joint = self.embed(torch.cat((xyz, a.sin(), a.cos()), -1))
        joint = joint + self.mesh(self.norm(joint), mesh)
        paths = skeleton_paths(parents)
        js = torch.tensor([j for path in paths for j in path], device=xyz.device)
        cs = torch.tensor([i for i, path in enumerate(paths) for _ in path], device=xyz.device)
        chain = torch.stack([joint[:, path].mean(1) for path in paths], 1)
        context = torch.zeros_like(joint).index_add(1, js, chain[:, cs])
        count = torch.bincount(js, minlength=len(parents)).to(joint.dtype)
        return self.fuse(torch.cat((joint, context / count[None, :, None]), -1))


class EdgeConv(nn.Module):
    """Per-edge DGCNN-style max aggregator; exact TailorRig internals undisclosed."""
    def __init__(self, width):
        super().__init__()
        self.edge = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, h, parents):
        skeleton_paths(parents)
        child = torch.arange(1, len(parents), device=h.device)
        parent = torch.tensor(parents[1:], device=h.device, dtype=torch.long)
        if not len(child):
            return self.edge(torch.cat((h, torch.zeros_like(h)), -1))
        src, dst = torch.cat((parent, child)), torch.cat((child, parent))
        q = h[:, dst]
        messages = self.edge(torch.cat((q, h[:, src] - q), -1))
        idx = dst[None, :, None].expand_as(messages)
        return h.new_full(h.shape, -torch.inf).scatter_reduce(1, idx, messages, reduce='amax', include_self=True)


class TopologyAwareBodyBlock(nn.Module):
    """Equations 1 and 2: normalize query only, per-edge update, residual MLP."""
    def __init__(self, width, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.cross = CrossAttention(width, heads)
        self.edge = EdgeConv(width)
        self.mlp = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width))

    def forward(self, joint, mesh, parents):
        attended = joint + self.cross(self.n1(joint), mesh)
        return attended + self.mlp(self.edge(self.n2(attended), parents))


class ReciprocalAttention(nn.Module):
    """Independent Q/K/V in both directions, alternating updated memory.

    Update order is explicit because the paper does not fully specify it.
    No reuse or renormalization of forward softmax in the reverse direction.
    """
    def __init__(self, width, heads, *, structure_first):
        super().__init__()
        self.structure_first = structure_first
        self.vn, self.sn = nn.LayerNorm(width), nn.LayerNorm(width)
        self.v_to_s = CrossAttention(width, heads)
        self.s_to_v = CrossAttention(width, heads)

    def forward(self, vertex, structure):
        if self.structure_first:
            structure = structure + self.v_to_s(self.sn(structure), vertex)
            vertex = vertex + self.s_to_v(self.vn(vertex), structure)
        else:
            vertex = vertex + self.s_to_v(self.vn(vertex), structure)
            structure = structure + self.v_to_s(self.sn(structure), vertex)
        return vertex, structure


class LabelPrefix(nn.Module):
    def __init__(self, width, heads, labels, *, structure_first):
        super().__init__()
        self.label = nn.Embedding(labels, width)
        self.align = ReciprocalAttention(width, heads, structure_first=structure_first)
        self.mesh_query = CrossAttention(width, heads)
        self.body_query = CrossAttention(width, heads)

    def forward(self, mesh, body, label_ids):
        if label_ids.shape != (len(mesh),) or label_ids.dtype != torch.long:
            raise ValueError('REFERENCE_SINGLE_CATEGORY_PER_SEQUENCE')
        mesh, body = self.align(mesh, body)
        q = self.label(label_ids)[:, None]
        return torch.cat((mesh, body, self.mesh_query(q, mesh), self.body_query(q, body)), 1)


class BodyAlignment(nn.Module):
    def __init__(self, *, width=512, heads, bands, layers):
        super().__init__()
        self.encoder = HierarchicalJointEncoder(width, heads, bands)
        self.blocks = nn.ModuleList(TopologyAwareBodyBlock(width, heads) for _ in range(layers))
        self.position = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 3))
        self.semantic = nn.Linear(width, 11)

    def forward(self, template, mesh, parents):
        h = self.encoder(template, mesh, parents)
        for layer in self.blocks:
            h = layer(h, mesh, parents)
        return self.position(h), h

    def semantic_logits(self, dense_field):
        return self.semantic(dense_field)


def body_loss(pred, target, parents, semantic_logits, semantic_target, *, root_projection):
    skeleton_paths(parents)
    if root_projection not in ('exclude', 'point'):
        raise ValueError('REFERENCE_ROOT_PROJECTION_POLICY')
    parent = torch.tensor([0, *parents[1:]], device=pred.device)
    start = target[:, parent]
    direction = target - start
    t = ((pred-start)*direction).sum(-1, keepdim=True) / direction.square().sum(-1, keepdim=True).clamp_min(1.e-12)
    error = (pred - (start + t.clamp(0, 1)*direction)).square().sum(-1)
    projection = error[:, 1:].mean() if root_projection == 'exclude' and len(parents)>1 else error.mean()
    position = F.l1_loss(pred, target)
    semantic = F.cross_entropy(semantic_logits.reshape(-1, 11), semantic_target.reshape(-1))
    return dict(position=position, projection=projection, semantic=semantic, total=position+projection+semantic)
