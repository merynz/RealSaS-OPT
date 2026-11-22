from __future__ import annotations

"""Independent native component identity, not neural slot ordinal."""

from dataclasses import replace

import pytest
import torch

from models.rss_vnext.component_conditioned_udf_v1 import (
    KIND_CLOSED, KIND_OPEN, SourceNativeComponentUDFFitV1,
)
from models.rss_vnext.source_multi_open_permutation_v1 import (
    match_multi_open_layers_v1,
)
from models.rss_vnext.seeded_layer_source_court_v1 import LayerCorrespondenceV1


def _source():
    teacher = SourceNativeComponentUDFFitV1(
        source_asset_sha256="a" * 64,
        source_qualification_key="native",
        original_query_xyz=torch.tensor([
            [0.,0.,0.], [1.,0.,0.], [0.,1.,0.],
        ]),
        source_component_udf=torch.tensor([
            [0.,1.,1.], [1.,0.,1.], [1.,1.,0.],
        ]),
        source_component_mask=torch.ones(3,3,dtype=torch.bool),
        source_component_open_kind=torch.tensor(
            [KIND_CLOSED,KIND_OPEN,KIND_OPEN],dtype=torch.long,
        ),
        source_component_native_ids=torch.tensor([20,42,30],dtype=torch.long),
        native_component_inventory_sha256="b"*64,
        independently_complete_inventory=True,
    )
    components = torch.tensor([20]*3+[42]*3+[30]*3,dtype=torch.long)
    labels = torch.tensor([0]*3+[2]*3+[1]*3,dtype=torch.long)
    return teacher, components, labels


def test_permutation_not_teacher_component_row_order():
    teacher, components, layers = _source()
    # Source row 1 (layer 2) learns model slot 3;
    # source row 2 (layer 1) learns model slot 0.
    perm = match_multi_open_layers_v1(
        source_component_teacher=teacher,
        source_vertex_components=components,
        source_vertex_layers=layers,
        source_layer_count=3,
        model_open_slot_indices=(3,0),
        matched_predicted_slots=(7,3,0),
    )
    assert perm == (0,2,1)
    court = LayerCorrespondenceV1(
        student_layer_ids=torch.tensor([0,0,1,1,2,2]),
        source_layer_ids=torch.tensor([0,0,1,1,2,2]),
        layer_count=3,
        namespace_sha256="c"*64,
        student_to_source_layer_ids=perm,
        native_namespace_sha256="d"*64,
    )
    assert court.source_layer_for_student(1) == 2
    pairs = court.grouped(
        torch.arange(6,dtype=torch.long),
        torch.arange(6,dtype=torch.long),
    )
    assert pairs[1][1].tolist() == [4,5]
    assert pairs[2][1].tolist() == [2,3]


def test_missing_native_component_row_address_fails():
    teacher, components, layers = _source()
    with pytest.raises(ValueError,match="MATCH_DOMAIN"):
        match_multi_open_layers_v1(
            source_component_teacher=replace(
                teacher,source_component_native_ids=None,
            ),
            source_vertex_components=components,
            source_vertex_layers=layers,
            source_layer_count=3,
            model_open_slot_indices=(3,0),
            matched_predicted_slots=(7,3,0),
        )


def test_missing_prediction_or_source_component_layer_collision_abstains():
    teacher, components, layers = _source()
    with pytest.raises(ValueError,match="PREDICTED_SLOT_SOURCE_DISAGREEMENT"):
        match_multi_open_layers_v1(
            source_component_teacher=teacher,
            source_vertex_components=components,
            source_vertex_layers=layers,
            source_layer_count=3,
            model_open_slot_indices=(3,4),
            matched_predicted_slots=(7,3,0),
        )
    with pytest.raises(ValueError,match="NATIVE_NOT_ONE_PER_LAYER"):
        match_multi_open_layers_v1(
            source_component_teacher=teacher,
            source_vertex_components=components,
            source_vertex_layers=torch.tensor([0]*3+[1]*6),
            source_layer_count=3,
            model_open_slot_indices=(3,0),
            matched_predicted_slots=(7,3,0),
        )


def test_cross_component_source_layer_label_never_becomes_free_supervision():
    teacher, components, layers = _source()
    altered = layers.clone()
    altered[3] = 1
    with pytest.raises(ValueError,match="SOURCE_COMPONENT_CROSS_LAYER"):
        match_multi_open_layers_v1(
            source_component_teacher=teacher,
            source_vertex_components=components,
            source_vertex_layers=altered,
            source_layer_count=3,
            model_open_slot_indices=(3,0),
            matched_predicted_slots=(7,3,0),
        )
