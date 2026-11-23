from __future__ import annotations

"""Source-native SLR geometry resolves adjacent skin surfaces without relying
on global XYZ nearest or leaking student prediction as teacher authority.
"""

from dataclasses import replace

import pytest
import torch

from models.rss_vnext.native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1, tensor_sha256_v1,
)
from models.rss_vnext.native_spatial_skin_transport_v1 import (
    SourceSpatialSkinSupportV1,SourceNativeSpatialSkinTransportV1,
    SCHEMA, ADMISSION, DERIVATION,propose_source_bvh_support_v1,
)


def _fixture():
    vertices=torch.tensor([
        [0.,0.,0.],[1.,0.,0.],[0.,1.,0.],
        [0.,0.,.0005],[1.,0.,.0005],[0.,1.,.0005],
    ])
    faces=torch.tensor([[0,1,2],[3,4,5]],dtype=torch.long)
    witness=NativeFaceLayerSamplesV1(
        vertices=vertices,faces=faces,
        face_layer_ids=torch.tensor([0,1]),
        face_component_ids=torch.tensor([10,20]),
        sample_face_ids=torch.tensor([0,1]),
        sample_barycentric=torch.tensor([[.2,.3,.5],[.2,.3,.5]]),
        source_asset_sha256="a"*64,layer_namespace_sha256="b"*64,
    )
    source_skin=torch.zeros(6,2)
    source_skin[:3,0]=1.
    source_skin[3:,1]=1.
    component=torch.tensor([10,10,10,20,20,20],dtype=torch.long)
    layer=torch.tensor([0,0,0,1,1,1],dtype=torch.long)
    return witness,source_skin,vertices[None],faces,layer,component


def _support(witness,rest,faces,layer,component):
    return SourceSpatialSkinSupportV1(
        source_asset_sha256=witness.source_asset_sha256,
        native_face_witness_sha256=witness.receipt_sha256(),
        mstar_topology_address_sha256="c"*64,
        mstar_faces_sha256=tensor_sha256_v1(faces),
        source_face_ids=torch.tensor([0,0,0,1,1,1],dtype=torch.long),
        barycentric=torch.tensor([
            [1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
            [1.,0.,0.],[0.,1.,0.],[0.,0.,1.],
        ]),
        qualified_candidate_mask=torch.tensor([True]*6),
        source_layer_ids=layer,source_component_ids=component,
    )


def _qualified_receipt(transport,witness,faces,source_skin):
    return {
        "schema":SCHEMA,
        "admission_status":ADMISSION,
        "dataset_manifest_sha256":"d"*64,
        "source_asset_sha256":witness.source_asset_sha256,
        "native_face_witness_sha256":witness.receipt_sha256(),
        "source_bvh_proposal_sha256":transport.support.receipt_sha256(),
        "candidate_mstar_topology_address_sha256":"c"*64,
        "candidate_faces_sha256":tensor_sha256_v1(faces),
        "axis_teacher_sequence_sha256":"e"*64,
        "native_skin_joint_order_sha256":"f"*64,
        "native_skin_sha256":tensor_sha256_v1(source_skin),
        "candidate_component_and_layer_independently_verified":True,
        "source_bvh_candidate_replayed_against_native_geometry":True,
        "source_skin_columns_match_axis_joint_order":True,
        "generated_views_as_source_truth":False,
        "source_data_hidden_from_student_H":True,
        "rights_source_qualified":True,
    }


def test_separate_layers_identical_xy_keep_distinct_native_skin():
    witness,skin,rest,faces,layer,component=_fixture()
    support=_support(witness,rest,faces,layer,component)
    support.validate(
        witness=witness,candidate_faces=faces,candidate_rest=rest,
        active_mstar_topology_address_sha256="c"*64,
    )
    transport=SourceNativeSpatialSkinTransportV1(
        support=support,source_qualification_key="validated",
        native_skin=skin,axis_teacher_sequence_sha256="e"*64,
        native_skin_joint_order_sha256="f"*64,
    )
    predicted,mask=transport.replay(
        witness=witness,candidate_faces=faces,candidate_rest=rest,
        active_mstar_topology_address_sha256="c"*64,
        trusted_source_registry={
            "validated":_qualified_receipt(transport,witness,faces,skin),
        },
        dataset_manifest_sha256="d"*64,
        expected_axis_teacher_sequence_sha256="e"*64,
    )
    assert mask.all()
    assert torch.equal(predicted[0],skin)
    invalid=replace(
        support,source_face_ids=torch.tensor([1,0,0,1,1,1]),
    )
    with pytest.raises(ValueError,match="CROSS_LAYER"):
        invalid.validate(
            witness=witness,candidate_faces=faces,candidate_rest=rest,
            active_mstar_topology_address_sha256="c"*64,
        )


def test_missing_independent_receipt_fails_closed():
    witness,skin,rest,faces,layer,component=_fixture()
    transport=SourceNativeSpatialSkinTransportV1(
        support=_support(witness,rest,faces,layer,component),
        source_qualification_key="absent",native_skin=skin,
        axis_teacher_sequence_sha256="e"*64,
        native_skin_joint_order_sha256="f"*64,
    )
    with pytest.raises(ValueError,match="UNQUALIFIED"):
        transport.replay(
            witness=witness,candidate_faces=faces,candidate_rest=rest,
            active_mstar_topology_address_sha256="c"*64,
            trusted_source_registry={},dataset_manifest_sha256="d"*64,
            expected_axis_teacher_sequence_sha256="e"*64,
        )


def test_optional_source_bvh_query_respects_slr_strata():
    pytest.importorskip("trimesh")
    witness,skin,rest,faces,layer,component=_fixture()
    support=propose_source_bvh_support_v1(
        witness=witness,candidate_rest=rest,candidate_faces=faces,
        source_layer_ids_for_candidates=layer,
        source_component_ids_for_candidates=component,
        mstar_topology_address_sha256="c"*64,
    )
    assert support.qualified_candidate_mask.all()
    assert torch.equal(
        support.source_face_ids,torch.tensor([0,0,0,1,1,1]),
    )
