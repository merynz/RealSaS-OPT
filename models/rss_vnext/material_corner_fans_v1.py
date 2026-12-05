from __future__ import annotations

"""Corner connectivity on raw indexed triangles; never weld or split vertices."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import Tensor
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


@dataclass(frozen=True)
class MaterialCornerFansV1:
    corner_fan_ids: Tensor  # minimum flat corner in unambiguous fan
    vertex_fan_counts: Tensor  # isolated raw vertices have zero fans
    indexed_edges: Tensor
    edge_incidence_counts: Tensor
    ambiguous_edges: Tensor  # >2 incident corners or same-direction pair
    duplicate_unordered_face_count: int

    def summary(self) -> dict:
        counts = self.vertex_fan_counts
        return dict(vertex_count=len(counts), face_count=len(self.corner_fan_ids),
            corner_fan_count=int(counts.sum()), multi_fan_vertex_count=int((counts > 1).sum()),
            extra_corner_fan_count=int((counts - 1).clamp_min(0).sum()),
            isolated_vertex_count=int((counts == 0).sum()),
            boundary_edge_count=int((self.edge_incidence_counts == 1).sum()),
            ambiguous_edge_count=len(self.ambiguous_edges),
            duplicate_unordered_face_count=self.duplicate_unordered_face_count)


def material_corner_fans_v1(faces: Tensor, vertex_count: int) -> MaterialCornerFansV1:
    """Extract provable corner adjacency across opposite two-face edges only.

    Multiple fans of one raw vertex remain distinct corner addresses sharing
    that vertex's XYZ and skin. Ambiguous edge incidence is reported, not
    resolved by arbitrary pairing. This is not physical seam qualification.
    """
    if (type(vertex_count) is not int or not 1 <= vertex_count <= 1_000_000
            or faces.ndim != 2 or faces.shape[1] != 3 or faces.dtype != torch.long
            or len(faces) > 2_000_000 or bool(((faces < 0) | (faces >= vertex_count)).any())
            or bool((faces == faces.roll(1, dims=1)).any())):
        raise ValueError("MATERIAL_CORNER_FAN_DOMAIN")
    device = faces.device
    f = faces.detach().cpu().numpy()
    a, b = f.reshape(-1), np.roll(f, -1, axis=1).reshape(-1)
    c = np.arange(f.size, dtype=np.int64)
    d = (c // 3) * 3 + (c + 1) % 3
    key = np.minimum(a, b) * vertex_count + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    keys, starts, counts = np.unique(key[order], return_index=True, return_counts=True)
    edges = np.stack((keys // vertex_count, keys % vertex_count), axis=-1)
    pair = np.flatnonzero(counts == 2)
    p, q = order[starts[pair]], order[starts[pair] + 1]
    opposite = a[p] != a[q]
    ambiguous = counts > 2
    ambiguous[pair[~opposite]] = True
    p, q = p[opposite], q[opposite]
    src, dst = np.concatenate((c[p], d[p])), np.concatenate((d[q], c[q]))
    graph = coo_matrix((np.ones(len(src), dtype=np.uint8), (src, dst)),
                       shape=(f.size, f.size)).tocsr()
    n, labels = connected_components(graph, directed=False, return_labels=True)
    minimum = np.full(n, f.size, dtype=np.int64)
    np.minimum.at(minimum, labels, c)
    fan_counts = np.bincount(a[minimum], minlength=vertex_count)
    to_tensor = lambda x: torch.as_tensor(x, dtype=torch.long, device=device)
    return MaterialCornerFansV1(to_tensor(minimum[labels].reshape(-1, 3)),
        to_tensor(fan_counts), to_tensor(edges), to_tensor(counts), to_tensor(edges[ambiguous]),
        len(f) - len(np.unique(np.sort(f, axis=1), axis=0)))


@torch.no_grad()
def measure_material_static_carrier_v1(faces:Tensor,vertex_count:int)->dict:
    """Model-side counterpart of the independent Compiler indexed court.

    Preserve exact vertex/corner addresses. A disconnected fan at a shared
    deformation vertex is permitted; ambiguous edges, duplicates, orphan
    vertices, empty carriers and noncycle fan boundaries are not.
    This is topology only, not geometric, physical or product qualification.
    """
    report=material_corner_fans_v1(faces,vertex_count)
    f=faces.detach().cpu().numpy()
    ids=report.corner_fan_ids.detach().cpu().numpy().reshape(-1)
    a=f.reshape(-1);b=np.roll(f,-1,axis=1).reshape(-1)
    edge=np.minimum(a,b)*vertex_count+np.maximum(a,b)
    _,inverse,counts=np.unique(edge,return_inverse=True,return_counts=True)
    boundary=np.flatnonzero(counts[inverse]==1)
    following=(boundary//3)*3+(boundary+1)%3
    _,degree=np.unique(np.concatenate((ids[boundary],ids[following])),return_counts=True)
    noncycle=int((degree!=2).sum())
    summary=report.summary()
    failures=[k for k in ("isolated_vertex_count","ambiguous_edge_count",
                         "duplicate_unordered_face_count") if summary[k]]
    if noncycle:failures.append("noncycle_boundary_fan_count")
    if not len(f):failures.append("empty_face_carrier")
    return dict(schema="BUSTED.MaterialStaticCarrierTopology.v1",summary=summary,
        noncycle_boundary_fan_count=noncycle,failures=failures,
        static_topology_eligible=not failures,raw_vertex_address_preserved=True,
        physical_hem_qualified=False,product_admission=False)
