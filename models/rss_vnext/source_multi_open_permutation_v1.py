from __future__ import annotations

"""Match SOURCE native OPEN layers to unordered *model* region slots.

This is loss-only. A source component's label/face index never becomes a
student slot input. Native component row IDs are independently sealed in the
source UDF receipt; the stepwise Hungarian match is the sole correspondence.
"""

import torch
from torch import Tensor

from .component_conditioned_udf_v1 import (
    SourceNativeComponentUDFFitV1, KIND_OPEN,
)

SCHEMA = "BUSTED.SourceNativeMultiOpenSlotMatching.v1"


def match_multi_open_layers_v1(
    *, source_component_teacher: SourceNativeComponentUDFFitV1,
    source_vertex_components: Tensor,
    source_vertex_layers: Tensor,
    source_layer_count: int,
    model_open_slot_indices: tuple[int, ...],
    matched_predicted_slots: tuple[int, ...],
) -> tuple[int, ...]:
    """Return native source layer ID for each student layer (signed first).

    Exactly one native OPEN component per declared OPEN layer is supported in
    this v1 court. Multiple connected components on the same source layer
    require a future explicit many-to-one owner receipt, not a guessed match.
    A model's extra or missing OPEN slot is ABSTAIN, not a zero-label teacher.
    """
    source_component_teacher.validate()
    native = source_component_teacher.source_component_native_ids
    if (
        native is None
        or not source_component_teacher.independently_complete_inventory
        or type(source_layer_count) is not int
        or not 3 <= source_layer_count <= 16
        or len(model_open_slot_indices) != source_layer_count - 1
        or len(set(model_open_slot_indices)) != len(model_open_slot_indices)
        or not all(type(s) is int and 0 <= s < 256
                   for s in model_open_slot_indices)
        or type(matched_predicted_slots) is not tuple
        or len(matched_predicted_slots) != len(native)
        or len(set(matched_predicted_slots)) != len(matched_predicted_slots)
        or source_vertex_components.ndim != 1
        or source_vertex_layers.shape != source_vertex_components.shape
        or source_vertex_components.dtype != torch.long
        or source_vertex_layers.dtype != torch.long
        or source_vertex_components.device != native.device
        or source_vertex_layers.device != native.device
        or not len(source_vertex_layers)
        or bool((source_vertex_layers < 0).any())
        or int(source_vertex_layers.max()) + 1 != source_layer_count
        or len(source_vertex_layers.unique()) != source_layer_count
    ):
        raise ValueError("BUSTED_MULTI_OPEN_NATIVE_SOURCE_MATCH_DOMAIN")
    # Every mesh component has one native layer; source labels cannot mix
    # across a connected component even when triangles overlap in XYZ.
    native_comps = native.tolist()
    if set(source_vertex_components.unique().tolist()) != set(native_comps):
        raise ValueError("BUSTED_MULTI_OPEN_NATIVE_COMPONENT_INVENTORY_DRIFT")
    component_to_layer = {}
    for component in native_comps:
        owned = source_vertex_layers[source_vertex_components == component]
        if not len(owned) or owned.unique().numel() != 1:
            raise ValueError("BUSTED_MULTI_OPEN_SOURCE_COMPONENT_CROSS_LAYER")
        component_to_layer[component] = int(owned[0])
    slot_to_layer = {}
    for row, slot in enumerate(matched_predicted_slots):
        component = int(native[row])
        layer = component_to_layer[component]
        is_open = int(source_component_teacher.source_component_open_kind[row]) == KIND_OPEN
        if is_open != (layer != 0):
            raise ValueError("BUSTED_MULTI_OPEN_NATIVE_OPENNESS_ROLE_DRIFT")
        if is_open:
            if layer in slot_to_layer.values() or slot in slot_to_layer:
                raise ValueError("BUSTED_MULTI_OPEN_NATIVE_NOT_ONE_PER_LAYER")
            slot_to_layer[slot] = layer
    if set(slot_to_layer) != set(model_open_slot_indices):
        raise ValueError("BUSTED_MULTI_OPEN_PREDICTED_SLOT_SOURCE_DISAGREEMENT")
    result = (0,) + tuple(slot_to_layer[slot] for slot in model_open_slot_indices)
    if set(result) != set(range(source_layer_count)):
        raise ValueError("BUSTED_MULTI_OPEN_SOURCE_LAYER_PERMUTATION_INVALID")
    return result


__all__ = ["SCHEMA", "match_multi_open_layers_v1"]
