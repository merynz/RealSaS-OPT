from __future__ import annotations

"""Canonical component ownership is topology, NOT a learned garment label."""

from dataclasses import replace
import pytest

from compiler.realsas_compiler_core.canonical_mesh_ir_v1 import (
    canonical_mesh_lineage_hash_v1, validate_canonical_mesh_domain_v1,
)
from compiler.realsas_compiler_core.canonical_component_surface_topology_v1 import (
    qualify_canonical_component_surface_topology_v1,
)
from compiler.realsas_compiler_core.types import QualificationError
from tests.compiler.test_rss_vnext_uv_texture_atlas_v1 import (
    _source_mesh_and_samples,
)


def _mesh():
    return _source_mesh_and_samples()[1]


def _seal(mesh):
    return replace(mesh,mesh_lineage_hash=canonical_mesh_lineage_hash_v1(mesh))


def test_canonical_component_open_triangular_sheet_retains_instance_identity():
    mesh=_mesh()
    receipt=qualify_canonical_component_surface_topology_v1(mesh)
    assert receipt["component_count"]==1
    assert receipt["open_component_count"]==1
    assert receipt["closed_component_count"]==0
    assert receipt["components"][0]["boundary_edge_count"]==3
    assert receipt["source_component_instance_truth_qualified"] is False
    assert receipt["editable_drawable_entity_generated"] is False
    assert receipt["court_hash"]==qualify_canonical_component_surface_topology_v1(mesh)["court_hash"]


def test_canonical_mesh_refuses_cross_component_triangle_and_edge_weld():
    mesh=_mesh()
    verts=list(mesh.vertices)
    verts[0]=replace(verts[0],component_id="SEPARATE_CAPE")
    altered=replace(mesh,vertices=tuple(verts))
    with pytest.raises(QualificationError,match="FACE_CROSS_COMPONENT_WELD"):
        validate_canonical_mesh_domain_v1(altered)
    # A separate valid triangle instance cannot be joined by an edge.
    cloned=tuple(replace(
        v,canonical_mesh_vertex_id=v.canonical_mesh_vertex_id+":WING",
        source_candidate_vertex_id=v.source_candidate_vertex_id+":WING",
        component_id="SEPARATE_WING",
        P=(v.P[0]+2.,v.P[1],v.P[2]),
    ) for v in mesh.vertices)
    bridged=replace(
        mesh,vertices=mesh.vertices+cloned,
        faces=mesh.faces+tuple(tuple(k+":WING" for k in face)
                              for face in mesh.faces),
        edges=mesh.edges+tuple(tuple(k+":WING" for k in edge)
                               for edge in mesh.edges)
              +((mesh.vertices[0].canonical_mesh_vertex_id,
                 cloned[0].canonical_mesh_vertex_id),),
    )
    with pytest.raises(QualificationError,match="EDGE_CROSS_COMPONENT_WELD"):
        validate_canonical_mesh_domain_v1(bridged)


def test_two_disconnected_shells_cannot_claim_same_persistent_component():
    mesh=_mesh()
    old_ids=[v.canonical_mesh_vertex_id for v in mesh.vertices]
    duplicate=tuple(
        replace(v,canonical_mesh_vertex_id=v.canonical_mesh_vertex_id+":COPY",
                source_candidate_vertex_id=v.source_candidate_vertex_id+":COPY",
                P=(v.P[0]+20.,v.P[1],v.P[2]))
        for v in mesh.vertices
    )
    copied=replace(mesh,vertices=mesh.vertices+duplicate,
        faces=mesh.faces+tuple(tuple(key+":COPY" for key in face)
                               for face in mesh.faces),
        edges=mesh.edges+tuple(tuple(key+":COPY" for key in edge)
                               for edge in mesh.edges),mesh_lineage_hash="")
    copied=_seal(copied)
    validate_canonical_mesh_domain_v1(copied)
    with pytest.raises(QualificationError,match="DISCONNECTED_INSTANCE_ALIAS"):
        qualify_canonical_component_surface_topology_v1(copied)
