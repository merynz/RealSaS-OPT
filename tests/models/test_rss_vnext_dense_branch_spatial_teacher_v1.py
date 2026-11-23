from __future__ import annotations

"""Dense 495-joint causal source ordering, independent BVH layers and capacity.

No pretrained inference claims are made by these CPU tests.
"""
from dataclasses import replace

import pytest
import torch

from models.rss_vnext.contracts import RSSvNextConfig
from models.rss_vnext.axis_dense_auxiliary_curriculum_v1 import (
    branch_contiguous_joint_order_v1,
    reorder_native_joint_columns_v1,
    dense_rig_curriculum_bucket_v1,
)
from models.rss_vnext.native_face_layer_truth_v1 import (
    NativeFaceLayerSamplesV1, tensor_sha256_v1,
)
from models.rss_vnext.native_spatial_skin_transport_v1 import (
    ADMISSION, SCHEMA, SourceNativeSpatialSkinTransportV1,
    propose_source_bvh_support_v1,
)


def _dense_native_495():
    # One body trunk and 4 separate wing trees (86/86/64/64 joints),
    # with remaining helper chains that make source joint count 495.
    parents = [-1]
    positions = [[0., 0., 0.]]
    for i in range(1, 11):
        parents.append(i - 1)
        positions.append([0., 0., float(i) * .1])
    for branch, count in enumerate((86, 86, 64, 64)):
        last = 10
        for k in range(count):
            parents.append(last)
            positions.append([
                (branch - 1.5) * .5 + k * .01,
                (branch % 2) * .1 + k * .003,
                1. + k * .002,
            ])
            last = len(parents) - 1
    for i in range(184):
        parents.append(5)
        positions.append([float(i) * .002, .2, .4])
    assert len(parents) == 495
    return parents, torch.tensor(positions, dtype=torch.float32)


def test_pieta_scale_branch_reordering_reconstructs_exact_source_graph():
    parents, xyz = _dense_native_495()
    order = branch_contiguous_joint_order_v1(parents, xyz)
    assert len(order.order) == 495
    assert sorted(order.order) == list(range(495))
    assert order.remapped_parents[0] == -1
    assert all(p < i for i, p in enumerate(order.remapped_parents))
    assert sorted(
        (a, b) for a, b in enumerate(parents)
    ) == sorted(
        (order.order[i],
         -1 if p < 0 else order.order[p])
        for i, p in enumerate(order.remapped_parents)
    )
    assert any(len(path) == 86 for path in order.branch_paths)
    assert any(len(path) == 64 for path in order.branch_paths)
    assert dense_rig_curriculum_bucket_v1(
        joints=495, chains=len(order.branch_paths), source_native_qualified=True,
    ) == 512


def test_joint_reorder_preserves_source_skin_and_lbs_exactly():
    parents, xyz = _dense_native_495()
    order = branch_contiguous_joint_order_v1(parents, xyz)
    source_skin = torch.zeros(7, 495)
    source_skin[0, 10] = 1.
    source_skin[1, 30] = .25
    source_skin[1, 31] = .75
    for v in range(2, 7):
        source_skin[v, 400 + v] = 1.
    transforms = torch.eye(4).repeat(3, 495, 1, 1)
    transforms[:, :, :3, 3] = torch.arange(495).float()[None, :, None] * .001
    after_skin, after_trs = reorder_native_joint_columns_v1(
        order=order, source_skin=source_skin, source_joint_matrices=transforms,
    )
    assert after_trs is not None
    assert torch.equal(after_skin.sum(-1), source_skin.sum(-1))
    a = torch.einsum("vj,pjkl->pvkl", source_skin, transforms)
    b = torch.einsum("vj,pjkl->pvkl", after_skin, after_trs)
    assert torch.allclose(a, b, atol=1.e-6, rtol=0.)


def test_dense_profile_is_opt_in_and_checkpoint_breaking_explicitly():
    base = RSSvNextConfig()
    assert base.axis_config().max_pointer_entities == 1024
    assert base.axis_config().max_sequence_length == 4096
    dense = base.with_dense_auxiliary_capacity(
        joint_count=512, auxiliary_event_reserve=2048,
    )
    assert dense.axis_config().max_pointer_entities >= 512
    assert dense.axis_config().max_sequence_length >= 512 * 6 + 2048
    assert base.axis_config().max_sequence_length == 4096
    with pytest.raises(ValueError):
        base.with_dense_auxiliary_capacity(joint_count=4097)
    with pytest.raises(ValueError):
        replace(base, axis_dense_joint_structure_boost=-.1).validate()


def _source_layers():
    src = torch.tensor([
        [0., 0., 0.], [1., 0., 0.], [0., 1., 0.],
        [0., 0., .001], [1., 0., .001], [0., 1., .001],
    ])
    witness = NativeFaceLayerSamplesV1(
        vertices=src, faces=torch.tensor([[0,1,2], [3,4,5]]),
        face_layer_ids=torch.tensor([0,1]),
        face_component_ids=torch.tensor([0,1]),
        sample_face_ids=torch.tensor([0,1]),
        sample_barycentric=torch.tensor([[.2,.3,.5],[.2,.3,.5]]),
        source_asset_sha256="a"*64,layer_namespace_sha256="b"*64,
    )
    # Identical XY, nearly coincident surfaces with opposite bone owners.
    # The third M* vertex has no matching native surface and remains UNKNOWN.
    rest = torch.tensor([[
        [.25,.25,.0004],
        [.25,.25,.0006],
        [3.,3.,3.],
    ]])
    faces = torch.tensor([[0,1,2]])
    layers = torch.tensor([0,1,1])
    components = torch.tensor([0,1,1])
    return witness, rest, faces, layers, components


def test_bvh_layer_aware_proposal_rejects_unknown_and_wrong_joint_bleed():
    pytest.importorskip("trimesh")
    witness, rest, faces, layers, components = _source_layers()
    support = propose_source_bvh_support_v1(
        witness=witness, candidate_rest=rest, candidate_faces=faces,
        source_layer_ids_for_candidates=layers,
        source_component_ids_for_candidates=components,
        mstar_topology_address_sha256="c"*64,
    )
    assert support.qualified_candidate_mask.tolist() == [True, True, False]
    assert support.source_face_ids.tolist() == [0,1,-1]
    assert support.barycentric[2].tolist() == [0.,0.,0.]
    skin = torch.tensor([[1.,0.]]*3 + [[0.,1.]]*3)
    transport = SourceNativeSpatialSkinTransportV1(
        support=support, source_qualification_key="verified_native",
        native_skin=skin, axis_teacher_sequence_sha256="d"*64,
        native_skin_joint_order_sha256="e"*64,
    )
    expected = {
        "schema": SCHEMA,
        "admission_status": ADMISSION,
        "dataset_manifest_sha256": "f"*64,
        "source_asset_sha256": witness.source_asset_sha256,
        "native_face_witness_sha256": witness.receipt_sha256(),
        "source_bvh_proposal_sha256": support.receipt_sha256(),
        "candidate_mstar_topology_address_sha256": "c"*64,
        "candidate_faces_sha256": tensor_sha256_v1(faces),
        "axis_teacher_sequence_sha256": "d"*64,
        "native_skin_joint_order_sha256": "e"*64,
        "native_skin_sha256": tensor_sha256_v1(skin),
        "candidate_component_and_layer_independently_verified": True,
        "source_bvh_candidate_replayed_against_native_geometry": True,
        "source_skin_columns_match_axis_joint_order": True,
        "generated_views_as_source_truth": False,
        "source_data_hidden_from_student_H": True,
        "rights_source_qualified": True,
    }
    with pytest.raises(ValueError, match="UNQUALIFIED_PROPOSAL"):
        transport.replay(
            witness=witness,candidate_faces=faces,candidate_rest=rest,
            active_mstar_topology_address_sha256="c"*64,
            trusted_source_registry={},dataset_manifest_sha256="f"*64,
            expected_axis_teacher_sequence_sha256="d"*64,
        )
    target, eligible = transport.replay(
        witness=witness,candidate_faces=faces,candidate_rest=rest,
        active_mstar_topology_address_sha256="c"*64,
        trusted_source_registry={"verified_native": expected},
        dataset_manifest_sha256="f"*64,
        expected_axis_teacher_sequence_sha256="d"*64,
    )
    assert eligible.tolist() == [True, True, False]
    assert torch.allclose(target[0,0], torch.tensor([1.,0.]))
    assert torch.allclose(target[0,1], torch.tensor([0.,1.]))
    assert target[0,2].abs().sum() == 0


def test_support_refuses_wrong_mstar_or_layer_leak():
    pytest.importorskip("trimesh")
    witness, rest, faces, layers, components = _source_layers()
    support = propose_source_bvh_support_v1(
        witness=witness, candidate_rest=rest,candidate_faces=faces,
        source_layer_ids_for_candidates=layers,
        source_component_ids_for_candidates=components,
        mstar_topology_address_sha256="c"*64,
    )
    with pytest.raises(ValueError):
        support.validate(
            witness=witness,candidate_faces=faces,candidate_rest=rest,
            active_mstar_topology_address_sha256="d"*64,
        )
    bad = replace(support, source_component_ids=torch.tensor([1,0,1]))
    with pytest.raises(ValueError, match="CROSS_LAYER_OR_COMPONENT"):
        bad.validate(
            witness=witness,candidate_faces=faces,candidate_rest=rest,
            active_mstar_topology_address_sha256="c"*64,
        )
