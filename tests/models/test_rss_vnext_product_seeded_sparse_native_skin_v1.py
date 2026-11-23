from __future__ import annotations

"""Exact M0->M* sparse skin is consumed by the *actual* seeded AXIS-MIRA loss."""
from dataclasses import replace

import pytest
import torch

from models.rss_vnext.native_face_layer_truth_v1 import NativeFaceLayerSamplesV1
from models.rss_vnext.native_sparse_mstar_skin_v1 import (
    NativeSparseSkinMStarTeacherV1, RECEIPT_SCHEMA,
)
from models.rss_vnext.product_axis_mira_seeded_training_v1 import (
    ProductSeededAXISMIRAWeightsV1,
)
from models.rss_vnext.seeded_mstar_teacher_address_v1 import (
    seeded_mstar_teacher_address_sha256_v1,
)
from models.rss_vnext.tessa_seeded_surface_v1 import build_tessa_seeded_surface_v1
from models.rss_vnext.training_engine import axis_teacher_sequence_sha256_v6
from tests.models.test_rss_vnext_product_seeded_axis_mira_training_v1 import _rig_case


def _case(monkeypatch):
    import models.rss_vnext.unified_character_model as unified

    net,batch,make,*_=_rig_case(monkeypatch)
    monkeypatch.setattr(
        unified, "tessa_adaptive_split_edges_v1", lambda seed, **kwargs: seed,
    )
    teacher=batch.seeded_tessa_source_teacher
    xyz=teacher.source_xyz.clone()
    faces=torch.tensor([[0,2,1],[0,3,2],[0,1,3],[1,2,3]],dtype=torch.long)
    witness=NativeFaceLayerSamplesV1(
        vertices=xyz, faces=faces,
        face_layer_ids=torch.zeros(4,dtype=torch.long),
        face_component_ids=torch.zeros(4,dtype=torch.long),
        sample_face_ids=torch.tensor([0,0,0,1],dtype=torch.long),
        sample_barycentric=torch.tensor([
            [1.,0.,0.],[0.,0.,1.],[0.,1.,0.],[0.,1.,0.],
        ],dtype=xyz.dtype),
        source_asset_sha256=teacher.source_asset_sha256,
        layer_namespace_sha256="8"*64,
    )
    seed=build_tessa_seeded_surface_v1(
        iris_surface_xyz=xyz[None],iris_surface_faces=faces,
        component_ids_by_vertex=torch.zeros(4,dtype=torch.long),
        scene_sha256="e"*64,original_surface_sha256="f"*64,
    )
    address=seeded_mstar_teacher_address_sha256_v1(seed)
    indices=torch.zeros((4,4),dtype=torch.long)
    weights=torch.zeros((4,4),dtype=xyz.dtype)
    weights[:,0]=1.
    support=NativeSparseSkinMStarTeacherV1(
        source_asset_sha256=teacher.source_asset_sha256,
        source_qualification_key=teacher.source_qualification_key,
        axis_teacher_sequence_sha256=axis_teacher_sequence_sha256_v6(batch.axis_teacher_sequence),
        native_skin_joint_order_sha256="9"*64,
        candidate_mstar_topology_address_sha256=address,
        native_rest_vertices=xyz,native_faces=faces,
        native_skin_indices_4=indices,native_skin_weights_4=weights,
        native_joint_count=1,m0_to_native_vertex=torch.arange(4),
    )
    receipt={
        "schema": RECEIPT_SCHEMA,
        "admission_status":"QUALIFIED_SOURCE_NATIVE_EXACT_M0_TO_MSTAR",
        "dataset_manifest_sha256":"f"*64,
        "source_asset_sha256":teacher.source_asset_sha256,
        "native_sparse_transport_sha256":support.receipt_sha256(),
        "mstar_topology_address_sha256":address,
        "axis_teacher_sequence_sha256":axis_teacher_sequence_sha256_v6(batch.axis_teacher_sequence),
        "native_skin_joint_order_sha256":"9"*64,
        "m0_native_reindex_independently_verified":True,
        "native_face_graph_independently_verified":True,
        "native_skin_columns_match_axis_joint_order":True,
        "source_rights_independently_verified":True,
        "generated_views_as_source_skin_truth":False,
    }
    batch=replace(
        batch,seeded_tessa_source_teacher=replace(
            teacher,native_face_layer_samples=witness,
            native_sparse_skin_transport=support,
        ),
    )
    registry={teacher.source_qualification_key:receipt}
    trainer=make(weights=ProductSeededAXISMIRAWeightsV1(
        axis_program=1.,source_skin=1.,
    ),native_skin_registry=registry)
    return batch,trainer,support,receipt


def test_real_seeded_axis_mira_consumes_independent_sparse_source_skin(monkeypatch):
    batch,trainer,support,receipt=_case(monkeypatch)
    result=trainer.objective(batch)
    assert result.product_axis_mira_parts["skin"] is not None
    assert result.product_axis_mira_parts["axis"] is not None
    assert torch.isfinite(result.total_loss)
    assert result.axis_posed_surface_loss is None


def test_seeded_sparse_source_rejects_stale_mstar_and_fake_joints(monkeypatch):
    batch,trainer,support,receipt=_case(monkeypatch)
    stale=replace(support,candidate_mstar_topology_address_sha256="0"*64)
    with pytest.raises(ValueError,match="MSTAR_TEACHER_TOPOLOGY_ADDRESS_DRIFT"):
        trainer.objective(replace(batch,seeded_tessa_source_teacher=replace(
            batch.seeded_tessa_source_teacher,native_sparse_skin_transport=stale,
        )))
    forged=replace(support,native_skin_joint_order_sha256="0"*64)
    with pytest.raises(ValueError,match="INDEPENDENT_RECEIPT_REQUIRED"):
        trainer.objective(replace(batch,seeded_tessa_source_teacher=replace(
            batch.seeded_tessa_source_teacher,native_sparse_skin_transport=forged,
        )))