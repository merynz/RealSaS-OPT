from __future__ import annotations

"""Native same-asset three-layer Mstar loss: signed + TWO OPEN.

Synthetic native evidence is an integration fixture, never corpus admission.
"""

from dataclasses import replace

import torch
import pytest

from models.rss_vnext.layered_iris_seed_v1 import layer_namespace_digest_v1
from models.rss_vnext.native_face_layer_truth_v1 import (
    SCHEMA as NATIVE_FACE_SCHEMA, NativeFaceLayerSamplesV1,
)
from models.rss_vnext.native_layer_open_boundary_v1 import (
    SCHEMA as OPEN_SCHEMA, DERIVATION as OPEN_DERIVATION,
    NativeLayerOpenBoundaryV1, exact_open_boundary_edges_v1,
)
from models.rss_vnext.open_udf_surface_v1 import tensor_bytes_sha256_v1
from models.rss_vnext.seeded_layer_source_court_v1 import (
    SOURCE_LAYER_AUTHORITY, SOURCE_LAYER_DERIVATION,
)
from models.rss_vnext.tessa_seeded_surface_v1 import (
    build_tessa_seeded_surface_v1,
)
from models.rss_vnext.training_seeded_tessa_v1 import (
    RSSvNextSeededTESSATrainerV1, SeededTESSASourceTeacherV1,
    SeededTESSALossWeightsV1, SCHEMA, PHASE, _digest,
)
from tests.models.test_rss_vnext_product_hybrid_open_seed_v1 import (
    _model_and_state, _signed,
)


def _qualified_source_scene(monkeypatch):
    model, state = _model_and_state(monkeypatch)
    closed = _signed(state.scene_triplanes)
    panel_a = torch.tensor([
        [-.8,-.8,.2], [.8,-.8,.2], [-.8,.8,.2], [.8,.8,.2],
    ])
    panel_b = torch.tensor([
        [-.8,-.8,.7], [.8,-.8,.7], [-.8,.8,.7], [.8,.8,.7],
    ])
    xyz = torch.cat((closed.xyz[0], panel_a, panel_b),dim=0).requires_grad_()
    faces = torch.cat((closed.faces,torch.tensor([
        [4,6,5],[5,6,7],[8,10,9],[9,10,11],
    ],dtype=torch.long)),dim=0)
    component = torch.tensor([0]*4+[1]*4+[2]*4,dtype=torch.long)
    student_layers = torch.tensor([0]*4+[1]*4+[2]*4,dtype=torch.long)
    source_layers = torch.tensor([0]*4+[2]*4+[1]*4,dtype=torch.long)
    student_names = ("body","fabric_slot_003","fabric_slot_000")
    source_names = ("body","skirt","cape")
    roles = (("primary_form",),("outer_covering",),("outer_covering",))
    student_ns = layer_namespace_digest_v1(student_names,roles)
    source_ns = layer_namespace_digest_v1(source_names,roles)
    seed = build_tessa_seeded_surface_v1(
        iris_surface_xyz=xyz[None],
        iris_surface_faces=faces,
        component_ids_by_vertex=component,
        scene_sha256=tensor_bytes_sha256_v1(state.scene_triplanes),
        original_surface_sha256="b"*64,
        original_vertex_layer_ids=student_layers,
        layer_names=student_names,layer_roles=roles,
        layer_namespace_sha256=student_ns,
    )
    mesh=model.build_seeded_mechanics_candidate_v1(
        state,seed,structural_memory=model._structural_memory(state,None),
    )["mesh_candidate"]
    sample_face_ids=[]
    bary=[]
    for vertex in range(len(xyz)):
        for index,tri in enumerate(faces.tolist()):
            if vertex in tri:
                sample_face_ids.append(index)
                b=[0.,0.,0.]
                b[tri.index(vertex)] = 1.
                bary.append(b)
                break
    face_labels=torch.tensor([0]*4+[2]*2+[1]*2,dtype=torch.long)
    face_comps=torch.tensor([0]*4+[1]*2+[2]*2,dtype=torch.long)
    native=NativeFaceLayerSamplesV1(
        vertices=xyz.detach().clone(),faces=faces.clone(),
        face_layer_ids=face_labels,face_component_ids=face_comps,
        sample_face_ids=torch.tensor(sample_face_ids,dtype=torch.long),
        sample_barycentric=torch.tensor(bary),
        source_asset_sha256="c"*64,
        layer_namespace_sha256=source_ns,
    )
    replayed,labels,components=native.replay()
    torch.testing.assert_close(replayed,xyz.detach(),atol=1e-6,rtol=0)
    assert torch.equal(labels,source_layers)
    assert torch.equal(components,component)
    edges=exact_open_boundary_edges_v1(faces)
    ids=torch.unique(edges.flatten(),sorted=True)
    assert ids.tolist()==list(range(4,12))
    native_open=NativeLayerOpenBoundaryV1(
        boundary_edges=edges,boundary_vertex_ids=ids,
        open_layer_ids=torch.tensor([1,2],dtype=torch.long),
        source_asset_sha256="c"*64,
        layer_namespace_sha256=source_ns,
    )
    teacher=SeededTESSASourceTeacherV1(
        native_face_layer_samples=native,
        native_open_boundary=native_open,
        source_asset_sha256="c"*64,
        source_qualification_key="multi-open-native",
        source_xyz=replayed.clone(),
        source_normals=mesh.normals[0].detach().clone(),
        source_point_mask=torch.ones(12,dtype=torch.bool),
        source_importance=torch.zeros(12),
        source_importance_mask=torch.ones(12,dtype=torch.bool),
        source_component_ids=component.clone(),
        source_layer_ids=source_layers.clone(),
        source_boundary_xyz=xyz.detach()[ids].clone(),
        source_boundary_mask=torch.ones(len(ids),dtype=torch.bool),
    )
    receipt={
        "schema":SCHEMA,
        "admission_status":"QUALIFIED_INDEPENDENT_SOURCE_NATIVE_3D",
        "source_asset_sha256":teacher.source_asset_sha256,
        "source_alignment_identity":teacher.source_alignment_identity,
        "required_phase":PHASE,
        "source_rights_independently_verified":True,
        "generated_view_as_3d_teacher":False,
        "source_layer_partition_authority":SOURCE_LAYER_AUTHORITY,
        "source_layer_partition_derivation":SOURCE_LAYER_DERIVATION,
        "source_layer_namespace_sha256":source_ns,
        "source_layer_native_asset_sha256":teacher.source_asset_sha256,
        "native_source_layer_partition_sha256":_digest(source_layers),
        "source_layer_independently_audited":True,
        "source_label_student_checkpoint_dependency":False,
        "source_native_face_witness_schema":NATIVE_FACE_SCHEMA,
        "source_native_face_witness_sha256":native.receipt_sha256(),
        "source_native_face_witness_derivation":
            "SOURCE_NATIVE_INDEXED_TRIANGLE_BARYCENTRIC_NOT_STUDENT",
        "source_native_open_boundary_schema":OPEN_SCHEMA,
        "source_native_open_boundary_sha256":native_open.receipt_sha256(),
        "source_native_open_boundary_derivation":OPEN_DERIVATION,
        **{k+"_sha256":_digest(v) for k,v in teacher.tensor_fields().items()},
    }
    driver=RSSvNextSeededTESSATrainerV1(
        model,torch.optim.AdamW(model.parameters(),lr=1e-3),
        weights=replace(SeededTESSALossWeightsV1(),boundary=0.5),
        trusted_source_registry={teacher.source_qualification_key:receipt},
    )
    return mesh,teacher,driver,xyz,source_ns


def test_multi_open_source_layer_permutation_reaches_mesh_and_boundary_losses(
    monkeypatch,
):
    mesh,teacher,driver,xyz,source_ns=_qualified_source_scene(monkeypatch)
    loss=driver.objective(
        mesh,teacher,source_face_budget=20,
        student_to_source_layer_ids=(0,2,1),
        source_layer_namespace_sha256=source_ns,
    )
    assert int(loss["qualified_source_layer_count"]) == 3
    assert bool(loss["boundary"].isfinite())
    assert bool(loss["rest_surface"].isfinite())
    assert bool(loss["total"].isfinite())
    loss["total"].backward()
    assert xyz.grad is not None
    assert bool(torch.isfinite(xyz.grad).all())


def test_native_and_student_namespace_must_be_distinct_and_authenticated(
    monkeypatch,
):
    mesh,teacher,driver,_,source_ns=_qualified_source_scene(monkeypatch)
    with pytest.raises(ValueError,match="SOURCE_RECEIPT_REQUIRED"):
        driver.objective(
            mesh,teacher,source_face_budget=20,
            student_to_source_layer_ids=(0,2,1),
            source_layer_namespace_sha256="e"*64,
        )
    with pytest.raises(ValueError,match="REQUIRED"):
        driver.objective(
            mesh,teacher,source_face_budget=20,
            student_to_source_layer_ids=None,
            source_layer_namespace_sha256=source_ns,
        )
    with pytest.raises(ValueError,match="SOURCE_RECEIPT_REQUIRED"):
        driver.objective(
            mesh,teacher,source_face_budget=20,
        )
