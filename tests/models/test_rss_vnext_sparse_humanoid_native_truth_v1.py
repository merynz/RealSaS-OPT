from __future__ import annotations

from types import SimpleNamespace
import pytest
import torch

from models.rss_vnext.product_axis_mira_seeded_training_v1 import (
    ProductSeededAXISMIRAWeightsV1,
    sparse_qualified_humanoid_axis_weights_v1,
)


def _weights():
    return ProductSeededAXISMIRAWeightsV1(
        axis_program=1.,source_skin=1.,source_skin_kl=.25,
        posed_surface=1.,dynamic_surface=.2,hard_skin=.25,
        chain_skin=1.,humanoid_aux_semantic=.5,
        humanoid_body_alignment=1.,humanoid_aux_joint_owner=.5,
    )


def _batch(**kwargs):
    defaults={
        "axis_teacher_sequence":object(),
        "axis_teacher_admission_key":"native-rig",
        "source_humanoid_vertex_label_ids":None,
        "source_humanoid_vertex_label_mask":None,
        "source_humanoid_semantic_admission_key":"",
        "source_humanoid_body_joint_xyz":None,
        "source_humanoid_body_joint_mask":None,
        "source_humanoid_body_admission_key":"",
        "source_humanoid_aux_joint_label_ids":None,
        "source_humanoid_aux_joint_mask":None,
        "source_humanoid_aux_joint_admission_key":"",
        "axis_chain_joint_ids":None,
        "axis_chain_vertex_mask":None,
        "axis_chain_teacher_admission_key":"",
    }
    defaults.update(kwargs)
    return SimpleNamespace(**defaults)


def _teacher(**kwargs):
    d={
        "native_skin_transport":None,
        "native_pose_transport":None,
        "native_dynamic_importance":None,
        "source_candidate_skin":None,
        "source_candidate_posed":None,
        "source_pose_matrices":None,
        "source_pose_mask":None,
    }
    d.update(kwargs)
    return SimpleNamespace(**d)


def test_humanoid_axis_skin_codes_cannot_be_taught_without_native_skin():
    with pytest.raises(ValueError,match="SKIN_CODE_NATIVE_TRUTH_MISSING"):
        sparse_qualified_humanoid_axis_weights_v1(
            _weights(),batch=_batch(),teacher=_teacher(),
        )


def test_no_axis_sequence_can_use_geometry_only_sparse_batch():
    weights=sparse_qualified_humanoid_axis_weights_v1(
        _weights(),
        batch=_batch(
            axis_teacher_sequence=None,axis_teacher_admission_key="",
        ),
        teacher=_teacher(),
    )
    assert not weights.enabled


def test_skin_only_asset_keeps_real_skin_and_masks_missing_pose_and_labels():
    resolved=sparse_qualified_humanoid_axis_weights_v1(
        _weights(),batch=_batch(),
        teacher=_teacher(native_skin_transport=object()),
    )
    assert resolved.axis_program>0.
    assert resolved.source_skin>0.
    assert resolved.source_skin_kl>0.
    assert resolved.posed_surface==0.
    assert resolved.humanoid_aux_semantic==0.
    assert resolved.humanoid_aux_joint_owner==0.


def test_native_auxiliary_categories_do_not_need_pose_clips():
    batch=_batch(
        source_humanoid_vertex_label_ids=torch.ones((1,4),dtype=torch.long),
        source_humanoid_vertex_label_mask=torch.ones((1,4),dtype=torch.bool),
        source_humanoid_semantic_admission_key="semantic-receipt",
        source_humanoid_body_joint_xyz=torch.zeros(1,2,3),
        source_humanoid_body_joint_mask=torch.ones(1,2,dtype=torch.bool),
        source_humanoid_body_admission_key="body-receipt",
        source_humanoid_aux_joint_label_ids=torch.ones(1,2,dtype=torch.long),
        source_humanoid_aux_joint_mask=torch.ones(1,2,dtype=torch.bool),
        source_humanoid_aux_joint_admission_key="aux-receipt",
        axis_chain_joint_ids=torch.zeros(2,dtype=torch.long),
        axis_chain_vertex_mask=torch.ones(4,dtype=torch.bool),
        axis_chain_teacher_admission_key="chain-receipt",
    )
    resolved=sparse_qualified_humanoid_axis_weights_v1(
        _weights(),batch=batch,
        teacher=_teacher(native_skin_transport=object()),
    )
    assert resolved.humanoid_aux_joint_owner>0.
    assert resolved.humanoid_aux_semantic>0.
    assert resolved.humanoid_body_alignment>0.
    assert resolved.chain_skin>0.
    assert resolved.posed_surface==0.


def test_partial_native_teacher_is_not_silently_treated_as_unknown():
    with pytest.raises(ValueError,match="PARTIAL_FAMILY"):
        sparse_qualified_humanoid_axis_weights_v1(
            _weights(),batch=_batch(
                source_humanoid_body_joint_xyz=torch.zeros(1,2,3),
            ),teacher=_teacher(),
        )


def test_owned_aux_joint_truth_without_semantic_chain_is_rejected():
    with pytest.raises(ValueError,match="AUX_OWNER_NEEDS_CHAIN_AND_SEMANTIC"):
        sparse_qualified_humanoid_axis_weights_v1(
            _weights(),batch=_batch(
                source_humanoid_aux_joint_label_ids=torch.zeros(1,2,dtype=torch.long),
                source_humanoid_aux_joint_mask=torch.ones(1,2,dtype=torch.bool),
                source_humanoid_aux_joint_admission_key="receipt",
            ),teacher=_teacher(native_skin_transport=object()),
        )


def test_no_axis_teacher_rejects_partially_supplied_axis_key():
    with pytest.raises(ValueError,match="SPARSE_AXIS_PARTIAL_SEQUENCE"):
        sparse_qualified_humanoid_axis_weights_v1(
            _weights(),batch=_batch(
                axis_teacher_sequence=None,
            ),teacher=_teacher(),
        )


def test_missing_axis_sequence_cannot_hide_other_native_teacher_families():
    with pytest.raises(ValueError,match="ORPHAN_TEACHER_FAMILY"):
        sparse_qualified_humanoid_axis_weights_v1(
            _weights(),batch=_batch(
                axis_teacher_sequence=None,axis_teacher_admission_key="",
                source_humanoid_body_joint_xyz=torch.zeros(1,2,3),
                source_humanoid_body_joint_mask=torch.ones(1,2,dtype=torch.bool),
                source_humanoid_body_admission_key="body",
            ),teacher=_teacher(),
        )
