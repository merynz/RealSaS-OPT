from __future__ import annotations

"""Disjoint N-OPEN + signed IRIS surface assembly on ONE indexed TESSA M0.

All candidates are independently queried from the SAME shared H(x).
Source-native component/layer labels never enter this operation. Predicted
region slot indices are exchangeable hypotheses, not persistent asset IDs.
No XYZ-nearest weld, sign invention for OPEN sheets, or product admission.
"""

from dataclasses import dataclass
from hashlib import sha256

import torch
from torch import Tensor

from .hybrid_signed_open_iris_seed_v1 import SIGNED_KIND, OPEN_KIND
from .layered_iris_seed_v1 import layer_namespace_digest_v1
from .native_layer_open_boundary_v1 import exact_open_boundary_edges_v1
from .open_udf_surface_v1 import OpenUDFSurfaceCandidateV1, tensor_bytes_sha256_v1
from .tessa_seeded_surface_v1 import (
    TESSASeededSurfaceV1, build_tessa_seeded_surface_v1,
)

AUTHORITY = "ONE_IRIS_H_MULTI_OPEN_GEOMETRIC_PROPOSAL_NOT_SOURCE_TRUTH"


@dataclass(frozen=True)
class MultiComponentIRISSeedV1:
    seed: TESSASeededSurfaceV1
    component_surface_kinds: tuple[str, ...]
    open_slot_indices: tuple[int, ...]
    open_layer_names: tuple[str, ...]
    open_component_counts: tuple[int, ...]
    open_candidate_sample_sha256s: tuple[str, ...]
    signed_vertex_count: int
    signed_face_count: int
    source_authority: str = AUTHORITY
    product_admission_claimed: bool = False

    def validate(self) -> None:
        self.seed.validate()
        ids = self.seed.vertex_layer_ids
        comps = self.seed.vertex_component_ids
        kinds = self.component_surface_kinds
        open_count = len(self.open_slot_indices)
        if (
            self.source_authority != AUTHORITY
            or self.product_admission_claimed is not False
            or not 2 <= open_count + 1 <= 16
            or not all(type(i) is int and 0 <= i < 256 for i in self.open_slot_indices)
            or len(set(self.open_slot_indices)) != open_count
            or len(self.open_layer_names) != open_count
            or len(self.open_component_counts) != open_count
            or len(self.open_candidate_sample_sha256s) != open_count
            or any(c < 1 for c in self.open_component_counts)
            or any(len(h) != 64 for h in self.open_candidate_sample_sha256s)
            or self.signed_vertex_count < 3 or self.signed_face_count < 1
            or self.signed_vertex_count >= self.seed.original_vertex_count
            or self.signed_face_count >= self.seed.original_face_count
            or ids is None
            or self.seed.layer_names[-open_count:] != self.open_layer_names
            or len(kinds) != int(comps.max().item()) + 1
            or sum(self.open_component_counts) != kinds.count(OPEN_KIND)
            or kinds.count(SIGNED_KIND) == 0
            or set(kinds) != {SIGNED_KIND, OPEN_KIND}
            or any(kinds[int(i)] != SIGNED_KIND
                   for i in comps[:self.signed_vertex_count].unique().tolist())
            or any(kinds[int(i)] != OPEN_KIND
                   for i in comps[self.signed_vertex_count:].unique().tolist())
            or not bool((self.seed.original_faces[:self.signed_face_count]
                         < self.signed_vertex_count).all())
            or not bool((self.seed.original_faces[self.signed_face_count:]
                         >= self.signed_vertex_count).all())
        ):
            raise ValueError("RSS_VNEXT_MULTI_COMPONENT_INDEX_PROVENANCE_DRIFT")
        for offset, name in enumerate(self.open_layer_names):
            layer_index = len(self.seed.layer_names) - open_count + offset
            if not bool((ids == layer_index).any()):
                raise ValueError("RSS_VNEXT_MULTI_COMPONENT_EMPTY_OPEN_SLOT")
        if not torch.equal(
            comps.unique(sorted=True),
            torch.arange(len(kinds), device=comps.device),
        ):
            raise ValueError("RSS_VNEXT_MULTI_COMPONENT_NONCONTIGUOUS_IDS")


def join_multi_open_iris_seed_v1(
    *, signed: TESSASeededSurfaceV1,
    open_surfaces: tuple[OpenUDFSurfaceCandidateV1, ...],
    open_slot_indices: tuple[int, ...],
    scene_triplanes: Tensor,
    open_layer_prefix: str,
    open_presentation_roles: tuple[str, ...],
    signed_layer_name: str = "signed_solid",
    signed_presentation_roles: tuple[str, ...] = ("primary_form",),
) -> MultiComponentIRISSeedV1:
    signed.validate()
    if (
        not 2 <= len(open_surfaces) <= 15
        or len(open_surfaces) != len(open_slot_indices)
        or len(set(open_slot_indices)) != len(open_slot_indices)
        or any(type(i) is not int or not 0 <= i < 256
               for i in open_slot_indices)
        or not open_layer_prefix or not open_presentation_roles
        or scene_triplanes.ndim != 5 or scene_triplanes.shape[0] != 1
        or signed.original_vertex_count != signed.xyz.shape[1]
        or signed.original_face_count != len(signed.faces)
        or not torch.equal(signed.original_faces, signed.faces)
        or len(exact_open_boundary_edges_v1(signed.faces))
    ):
        raise ValueError("RSS_VNEXT_MULTI_COMPONENT_SIGNED_SEED_INVALID")
    scene_hash = tensor_bytes_sha256_v1(scene_triplanes)
    if signed.scene_sha256 != scene_hash:
        raise ValueError("RSS_VNEXT_MULTI_COMPONENT_SCENE_MISMATCH")
    if signed.vertex_layer_ids is not None:
        signed_names = signed.layer_names
        signed_roles = signed.layer_roles
        signed_layers = signed.vertex_layer_ids
    else:
        signed_names = (signed_layer_name,)
        signed_roles = (signed_presentation_roles,)
        signed_layers = torch.zeros(
            signed.original_vertex_count, device=signed.faces.device,
            dtype=torch.long,
        )
    open_names = tuple(
        f"{open_layer_prefix}_slot_{slot:03d}"
        for slot in open_slot_indices
    )
    names = signed_names + open_names
    roles = signed_roles + (open_presentation_roles,) * len(open_surfaces)
    if len(names) > 16 or len(set(names)) != len(names):
        raise ValueError("RSS_VNEXT_MULTI_COMPONENT_LAYER_NAMESPACE")
    xyz = [signed.xyz]
    faces = [signed.faces]
    comp = [signed.vertex_component_ids]
    layer_ids = [signed_layers]
    vertex_offset = signed.original_vertex_count
    face_count = signed.original_face_count
    comp_offset = int(signed.vertex_component_ids.max().item()) + 1
    if not torch.equal(
        signed.vertex_component_ids.unique(sorted=True),
        torch.arange(comp_offset, device=signed.faces.device),
    ):
        raise ValueError("RSS_VNEXT_MULTI_COMPONENT_SIGNED_IDS_INVALID")
    counts, hashes = [], []
    for i, candidate in enumerate(open_surfaces):
        candidate.validate()
        if (
            candidate.scene_sha256 != scene_hash
            or candidate.xyz.device != signed.xyz.device
            or candidate.faces.device != signed.faces.device
            or candidate.xyz.dtype != signed.xyz.dtype
        ):
            raise ValueError("RSS_VNEXT_MULTI_COMPONENT_OPEN_SOURCE_DRIFT")
        c = int(candidate.component_ids.max().item()) + 1
        if not torch.equal(
            candidate.component_ids.unique(sorted=True),
            torch.arange(c, device=candidate.component_ids.device),
        ):
            raise ValueError("RSS_VNEXT_MULTI_COMPONENT_OPEN_IDS_INVALID")
        v = candidate.xyz.shape[1]
        if (
            vertex_offset + v > 2_000_000
            or face_count + len(candidate.faces) > 2_000_000
        ):
            raise ValueError("RSS_VNEXT_MULTI_COMPONENT_RESOURCE_BUDGET")
        xyz.append(candidate.xyz)
        faces.append(candidate.faces + vertex_offset)
        comp.append(candidate.component_ids + comp_offset)
        layer_ids.append(torch.full(
            (v,), len(signed_names) + i,
            dtype=torch.long, device=signed.faces.device,
        ))
        vertex_offset += v
        face_count += len(candidate.faces)
        comp_offset += c
        counts.append(c)
        hashes.append(candidate.sampled_udf_sha256)
    joined_xyz = torch.cat(xyz, dim=1)
    joined_faces = torch.cat(faces, dim=0)
    joined_comp = torch.cat(comp, dim=0)
    joined_layers = torch.cat(layer_ids, dim=0)
    namespace = layer_namespace_digest_v1(names, roles)
    surface_hash = sha256((
        tensor_bytes_sha256_v1(joined_xyz)
        + tensor_bytes_sha256_v1(joined_faces)
        + tensor_bytes_sha256_v1(joined_comp)
    ).encode()).hexdigest()
    seed = build_tessa_seeded_surface_v1(
        iris_surface_xyz=joined_xyz,
        iris_surface_faces=joined_faces,
        component_ids_by_vertex=joined_comp,
        scene_sha256=scene_hash,
        original_surface_sha256=surface_hash,
        original_vertex_layer_ids=joined_layers,
        layer_names=names,
        layer_roles=roles,
        layer_namespace_sha256=namespace,
    )
    result = MultiComponentIRISSeedV1(
        seed=seed,
        component_surface_kinds=(SIGNED_KIND,) *
        (int(signed.vertex_component_ids.max().item()) + 1)
        + (OPEN_KIND,) * sum(counts),
        open_slot_indices=open_slot_indices,
        open_layer_names=open_names,
        open_component_counts=tuple(counts),
        open_candidate_sample_sha256s=tuple(hashes),
        signed_vertex_count=signed.original_vertex_count,
        signed_face_count=signed.original_face_count,
    )
    result.validate()
    return result


__all__ = ["AUTHORITY", "MultiComponentIRISSeedV1", "join_multi_open_iris_seed_v1"]
