from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from models.rss_vnext.native_sparse_mstar_skin_v1 import (
    NativeSparseSkinMStarTeacherV1,
    RECEIPT_SCHEMA,
    replay_native_sparse_skin_on_mstar_v1,
)
from models.rss_vnext.seeded_mstar_teacher_address_v1 import (
    seeded_mstar_teacher_address_sha256_v1,
)
from models.rss_vnext.tessa_seeded_surface_v1 import build_tessa_seeded_surface_v1
from models.rss_vnext.mira_sparse_source_fsq_v1 import (
    sparse_source_ste_fsq_tokens_v1,
)
from models.rss_vnext.experts.mira.skin_fsq_codec_v6 import (
    MIRASkinFSQCodecConfig, MIRASkinFSQCodecV6,
)

DATASET = "d" * 64
AXIS = "b" * 64


def case(*, refine=True):
    xyz = torch.tensor([[0., 0., 0.], [2., 0., 0.], [0., 2., 0.]])
    faces = torch.tensor([[0, 1, 2]], dtype=torch.long)
    seed = build_tessa_seeded_surface_v1(
        iris_surface_xyz=xyz[None], iris_surface_faces=faces,
        component_ids_by_vertex=torch.zeros(3, dtype=torch.long),
        scene_sha256="c" * 64, original_surface_sha256="e" * 64,
        one_to_four_refine=refine,
    )
    # Each native vertex originally has <=4 influences, including zero pads.
    indices = torch.tensor([[0, 0, 0, 0], [1, 1, 1, 1],
                            [0, 1, 2, 2]], dtype=torch.long)
    weights = torch.tensor([[1., 0., 0., 0.], [1., 0., 0., 0.],
                            [.2, .3, .5, 0.]])
    source = NativeSparseSkinMStarTeacherV1(
        source_asset_sha256="a" * 64,
        source_qualification_key="independent-source-pieta-test",
        axis_teacher_sequence_sha256=AXIS,
        native_skin_joint_order_sha256="f" * 64,
        candidate_mstar_topology_address_sha256=(
            seeded_mstar_teacher_address_sha256_v1(seed)
        ),
        native_rest_vertices=xyz, native_faces=faces,
        native_skin_indices_4=indices, native_skin_weights_4=weights,
        native_joint_count=3, m0_to_native_vertex=torch.arange(3),
    )
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "admission_status": "QUALIFIED_SOURCE_NATIVE_EXACT_M0_TO_MSTAR",
        "dataset_manifest_sha256": DATASET,
        "source_asset_sha256": source.source_asset_sha256,
        "native_sparse_transport_sha256": source.receipt_sha256(),
        "mstar_topology_address_sha256": source.candidate_mstar_topology_address_sha256,
        "axis_teacher_sequence_sha256": AXIS,
        "native_skin_joint_order_sha256": source.native_skin_joint_order_sha256,
        "m0_native_reindex_independently_verified": True,
        "native_face_graph_independently_verified": True,
        "native_skin_columns_match_axis_joint_order": True,
        "source_rights_independently_verified": True,
        "generated_views_as_source_skin_truth": False,
    }
    return source, seed, receipt


def replay(source, seed, receipt):
    return replay_native_sparse_skin_on_mstar_v1(
        source=source, mstar=seed, candidate_rest=seed.xyz,
        active_mstar_topology_address_sha256=(
            seeded_mstar_teacher_address_sha256_v1(seed)
        ),
        trusted_source_registry={source.source_qualification_key: receipt},
        dataset_manifest_sha256=DATASET,
        expected_axis_teacher_sequence_sha256=AXIS,
    )


def test_real_sparse_source_skin_exactly_follows_m0_and_tessa_midpoints():
    source, seed, receipt = case()
    result = replay(source, seed, receipt)
    assert result.indices.shape == (1, 6, 8)
    assert result.weights.shape == (1, 6, 8)
    assert result.product_training_admitted is False
    assert result.source_positive_influences == 5
    assert result.max_positive_influences_per_vertex <= 3
    got_dense = torch.zeros((len(seed.xyz[0]), 3)).scatter_add_(
        1, result.indices[0], result.weights[0]
    )
    source_dense = torch.zeros((3, 3)).scatter_add_(
        1, source.native_skin_indices_4, source.native_skin_weights_4
    )
    expected = []
    for (a, b), (wa, wb) in zip(seed.parent_seed_edges,
                                 seed.parent_seed_weights):
        expected.append(source_dense[a] * wa + source_dense[b] * wb)
    torch.testing.assert_close(got_dense, torch.stack(expected), atol=1e-6, rtol=0)
    torch.testing.assert_close(got_dense.sum(-1), torch.ones(6), atol=1e-6, rtol=0)


def test_exact_mstar_transport_8_sparse_feeds_actual_mira_fsq_encoder():
    source, seed, receipt = case()
    result = replay(source, seed, receipt)
    torch.manual_seed(19)
    codec = MIRASkinFSQCodecV6(MIRASkinFSQCodecConfig(
        vertex_feature_dim=7, joint_feature_dim=25, hidden_dim=24,
    ))
    vf = torch.randn(1, len(result.indices[0]), 7)
    jf = torch.randn(1, 3, 25)
    mass = torch.ones((1, len(seed.xyz[0])))
    token_ids, codes, commitment = sparse_source_ste_fsq_tokens_v1(
        codec, result.indices, result.weights, vf, jf,
        surface_vertex_mass=mass, rank_window=2,
    )
    dense = torch.zeros((1, len(seed.xyz[0]), 3)).scatter_add_(
        2, result.indices, result.weights
    )
    expected_codes = codec._encode_latent(dense, vf, jf,
                                          surface_vertex_mass=mass)
    _, actual_ids, _ = codec.quantizer(expected_codes)
    assert torch.equal(token_ids, actual_ids)
    loss = (codec.decode_code_logits_v1(codes, vf, jf).square().mean()
            + commitment)
    loss.backward()
    assert codec.vertex_encode[0].weight.grad is not None
    assert torch.isfinite(codec.vertex_encode[0].weight.grad).all()
    assert torch.any(codec.latent_head.weight.grad != 0)


def test_nonqualified_source_m0_permutation_cannot_admit_skin():
    source, seed, receipt = case()
    forged = replace(source, m0_to_native_vertex=torch.tensor([1, 0, 2]))
    with pytest.raises(ValueError, match="REST_SUPPORT_DRIFT"):
        replay(forged, seed, receipt)
    with pytest.raises(ValueError, match="INDEPENDENT_RECEIPT_REQUIRED"):
        replay(source, seed, {**receipt, "m0_native_reindex_independently_verified": False})
    with pytest.raises(ValueError, match="INDEPENDENT_RECEIPT_REQUIRED"):
        replay(source, seed, {**receipt, "native_skin_columns_match_axis_joint_order": False})


def test_source_skin_and_topology_forgery_fail_closed():
    source, seed, receipt = case()
    forged = replace(source, native_skin_weights_4=source.native_skin_weights_4.clone())
    forged.native_skin_weights_4[2] = torch.tensor([.25, .25, .5, 0.])
    with pytest.raises(ValueError, match="INDEPENDENT_RECEIPT_REQUIRED"):
        replay(forged, seed, receipt)
    wrong_face = replace(source, native_faces=torch.tensor([[0, 0, 2]], dtype=torch.long))
    with pytest.raises(ValueError, match="FACE_GRAPH_MISMATCH"):
        replay(wrong_face, seed, receipt)
    changed = replace(seed, xyz=seed.xyz + torch.tensor([[[1., 0., 0.]]]))
    with pytest.raises(ValueError, match="REST_SUPPORT_DRIFT"):
        replay(source, changed, receipt)
    with pytest.raises(ValueError, match="MSTAR_TEACHER_TOPOLOGY_ADDRESS_DRIFT"):
        replay_native_sparse_skin_on_mstar_v1(
            source=source, mstar=seed, candidate_rest=seed.xyz,
            active_mstar_topology_address_sha256="0" * 64,
            trusted_source_registry={source.source_qualification_key: receipt},
            dataset_manifest_sha256=DATASET,
            expected_axis_teacher_sequence_sha256=AXIS,
        )