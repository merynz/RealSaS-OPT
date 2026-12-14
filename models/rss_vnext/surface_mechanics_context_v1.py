from __future__ import annotations

"""Shared H(x) -> full-width, face-addressed mechanics evidence for AXIS/MIRA.

A canonical indexed mesh is not a sufficient statistic of the image/scene.
This adapter preserves the ORIGINAL undetached H(x) in its output *as a
separate summand*.  It augments it with surface-identified role, region,
articulation/affordance, component and exact face-incidence evidence.
The Compiler is never called during this differentiable model calculation.

Semantic roles are never treated as cloth material or rig ground truth.
Component ID integers are only used to aggregate within one component;
their numeric values do not become learned category IDs.

This is a learnable v1 candidate, NOT proof of a trained release.
"""

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .animation_ready_mesh import RSSvNextStructuralMeshCandidate


class RSSvNextSurfaceMechanicsContextV1(nn.Module):
    def __init__(
        self, *,
        carrier_dim: int,
        role_count: int,
        region_count: int,
        affordance_count: int,
    ) -> None:
        super().__init__()
        if min(carrier_dim, role_count, region_count, affordance_count) < 1:
            raise ValueError("RSS_VNEXT_MECHANICS_CONTEXT_DIMENSION")
        self.carrier_dim = carrier_dim
        self.role_count = role_count
        self.region_count = region_count
        self.affordance_count = affordance_count
        # H and component H; 3 typed posteriors; normal, relative geometry,
        # degree, boundary. Same H dimension at output => existing MIRA ABI.
        width = 2 * carrier_dim + role_count + region_count + affordance_count + 8
        self.conditioner = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, carrier_dim),
            nn.GELU(),
            nn.Linear(carrier_dim, carrier_dim),
        )
        # Preserve the existing full-width raw-H MIRA input at initialization.
        # Trained context enters only via an explicitly checkpointed adapter.
        nn.init.zeros_(self.conditioner[-1].weight)
        nn.init.zeros_(self.conditioner[-1].bias)

    def forward(self, mesh: RSSvNextStructuralMeshCandidate) -> Tensor:
        mesh.validate()
        return self.forward_indexed(
            h=mesh.local_features,xyz=mesh.rest_vertices_iris,faces=mesh.faces,
            roles=mesh.presentation_role_logits,regions=mesh.semantic_logits,
            afford=mesh.affordance_logits,normals=mesh.normals,
            vertex_component_ids=mesh.vertex_component_ids,
            face_component_ids=mesh.face_component_ids,
        )

    def forward_indexed(
        self,*,h:Tensor,xyz:Tensor,faces:Tensor,roles:Tensor,regions:Tensor,
        afford:Tensor,normals:Tensor,vertex_component_ids:Tensor,
        face_component_ids:Tensor,
        native_incidence_only:bool=False,
    )->Tensor:
        """Same learned adapter on a supplied indexed query domain.

        Does not construct or qualify a product mesh. A training-only native
        query may supply its observed geometry/incidence, never GT role or
        skin labels as feature channels. Product inference calls forward().
        Native diagnostics may retain arbitrary measured indexed face
        incidence: valence is face multiplicity, and the boundary flag is
        exactly incidence-one, not a manifold/physical hem certificate.
        This flag does not qualify or repair a product mesh.
        """
        if type(native_incidence_only) is not bool:
            raise ValueError("RSS_VNEXT_MECHANICS_CONTEXT_INCIDENCE_POLICY")
        if (
            h.ndim!=3 or xyz.shape!=(*h.shape[:2],3)
            or normals.shape!=xyz.shape
            or faces.ndim!=2 or faces.shape[1]!=3 or not faces.numel()
            or faces.dtype!=torch.long
            or vertex_component_ids.shape!=(h.shape[1],)
            or face_component_ids.shape!=(len(faces),)
            or vertex_component_ids.dtype!=torch.long
            or face_component_ids.dtype!=torch.long
            or bool((faces<0).any()) or int(faces.max())>=h.shape[1]
            or bool((vertex_component_ids<0).any())
            or bool((face_component_ids<0).any())
            or vertex_component_ids.device!=faces.device
            or face_component_ids.device!=faces.device
            or not bool((vertex_component_ids[faces]==face_component_ids[:,None]).all())
        ):
            raise ValueError("RSS_VNEXT_MECHANICS_CONTEXT_INDEXED_DOMAIN")
        if (
            h.shape[0] != 1 or h.shape[-1] != self.carrier_dim
            or roles.shape != (1, h.shape[1], self.role_count)
            or regions.shape != (1, h.shape[1], self.region_count)
            or afford.shape != (1, h.shape[1], self.affordance_count)
            or any(t.device != h.device for t in (
                xyz, faces, roles, regions, afford, normals,
                vertex_component_ids, face_component_ids,
            ))
            or any(t.dtype != h.dtype for t in (
                xyz, roles, regions, afford, normals,
            ))
            or not bool(torch.isfinite(h).all())
            or not bool(torch.isfinite(xyz).all())
            or not bool(torch.isfinite(normals).all())
            or not bool(torch.isfinite(roles).all())
            or not bool(torch.isfinite(regions).all())
            or not bool(torch.isfinite(afford).all())
        ):
            raise ValueError("RSS_VNEXT_MECHANICS_CONTEXT_ADDRESS_OR_FIELD")
        v = h.shape[1]
        components, inverse = torch.unique(
            vertex_component_ids, sorted=True, return_inverse=True,
        )
        ncomp = components.numel()
        from .skin_surface_mass_v1 import tessa_vertex_surface_mass_v1
        dtype=torch.float64 if h.dtype==torch.float64 else torch.float32
        mass=tessa_vertex_surface_mass_v1(xyz,faces)[0].to(dtype)[:,None]
        counter=mass.new_zeros(ncomp,1).index_add(
            0,inverse,mass,
        ).clamp_min(torch.finfo(dtype).tiny)
        component_h=(mass.new_zeros(ncomp,self.carrier_dim).index_add(
            0,inverse,h[0].to(dtype)*mass,
        )/counter).to(h.dtype)
        component_xyz=(mass.new_zeros(ncomp,3).index_add(
            0,inverse,xyz[0].to(dtype)*mass,
        )/counter).to(xyz.dtype)
        rel_xyz = xyz[0] - component_xyz[inverse]
        face_vertices = faces.reshape(-1)
        valence = h.new_zeros(v, 1).index_add(
            0, face_vertices, h.new_ones(face_vertices.numel(), 1),
        )
        # Boundary edges: sorted vertex pairs with exactly one incident face.
        # This detects open hems without inferring garment material.
        edges = torch.cat((
            faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]],
        ), dim=0).sort(dim=-1).values
        unique_edges, edge_occurrences = torch.unique(
            edges, dim=0, return_counts=True,
        )
        if not native_incidence_only and bool((edge_occurrences > 2).any()):
            raise ValueError("RSS_VNEXT_MECHANICS_CONTEXT_NONMANIFOLD_EDGE")
        boundaries = unique_edges[edge_occurrences == 1].reshape(-1)
        on_boundary = h.new_zeros(v, 1)
        if boundaries.numel():
            on_boundary.index_fill_(0, boundaries, 1.0)
        normalized_valence = valence / (1.0 + valence)
        dense = torch.cat((
            h[0], component_h[inverse],
            F.softmax(roles[0], dim=-1),
            F.softmax(regions[0], dim=-1),
            F.softmax(afford[0], dim=-1),
            normals[0], rel_xyz,
            normalized_valence, on_boundary,
        ), dim=-1)
        # New adapter can learn differential skin at spatially coincident
        # body+cloth vertices while retaining all raw neural scene features.
        residual = self.conditioner(dense)[None]
        out = h + residual
        if out.shape != h.shape or not bool(torch.isfinite(out).all()):
            raise RuntimeError("RSS_VNEXT_MECHANICS_CONTEXT_OUTPUT_DRIFT")
        return out


__all__ = ["RSSvNextSurfaceMechanicsContextV1"]
