from __future__ import annotations

"""Multi-OPEN integration regression; synthetic geometry is NOT product proof."""

from dataclasses import replace

import pytest
import torch

from models.rss_vnext.product_hybrid_open_seed_v1 import (
    ProductHybridOpenM0PolicyV1, propose_product_hybrid_open_m0_v1,
)
from models.rss_vnext.multi_component_iris_seed_v1 import (
    AUTHORITY, MultiComponentIRISSeedV1,
)
from tests.models.test_rss_vnext_product_hybrid_open_seed_v1 import (
    _model_and_state, _signed,
)


def _pair(monkeypatch, *, identical=False, count=2, max_open=3):
    model, state = _model_and_state(monkeypatch)
    slots = state.region_slot_features.shape[1]
    assert slots >= 4
    logits = torch.full(
        (1, slots, 3), -9.,
        dtype=state.scene_triplanes.dtype,
        device=state.scene_triplanes.device,
    )
    logits[..., 2] = 12.  # UNKNOWN, not a negative/absent garment.
    selected = (0, 3, 4)[:count]
    for index in selected:
        logits[0, index] = torch.tensor([-9., 12., -9.])
    monkeypatch.setattr(
        model, "query_component_topology_kind_logits",
        lambda received: logits,
    )

    def udf(received, xyz, *, slot_index):
        assert received is state and slot_index in selected
        if identical or slot_index == 0:
            return xyz[..., 2].abs()
        if slot_index == 3:
            return xyz[..., 1].abs()
        return xyz[..., 0].abs()
    monkeypatch.setattr(model, "query_component_unsigned_distance", udf)
    policy = ProductHybridOpenM0PolicyV1(
        open_layer_name="fabric",
        open_presentation_roles=("outer_covering",),
        resolution=(12, 12, 12), query_chunk=256,
        max_open_components=max_open,
    )
    return model, state, policy


def test_two_open_slots_are_distinct_components_in_one_indexed_mstar(monkeypatch):
    model, state, policy = _pair(monkeypatch)
    proposal = propose_product_hybrid_open_m0_v1(
        model=model, state=state, signed_seed=_signed(state.scene_triplanes),
        policy=policy,
    )
    assert isinstance(proposal.hybrid, MultiComponentIRISSeedV1)
    assert proposal.hybrid.source_authority == AUTHORITY
    assert proposal.predicted_open_slot_indices == (0, 3)
    assert proposal.hybrid.open_slot_indices == (0, 3)
    seed = proposal.hybrid.seed
    assert seed.layer_names == (
        "signed_solid", "fabric_slot_000", "fabric_slot_003",
    )
    assert seed.layer_roles == (
        ("primary_form",), ("outer_covering",), ("outer_covering",),
    )
    assert len(seed.layer_names) > len(set(role for group in seed.layer_roles
                                          for role in group))
    assert bool((seed.vertex_layer_ids[seed.faces]
                 == seed.vertex_layer_ids[seed.faces[:, :1]]).all())
    assert bool((seed.vertex_component_ids[seed.faces]
                 == seed.face_component_ids[:, None]).all())
    assert seed.vertex_component_ids.unique().numel() >= 3
    assert len(proposal.hybrid.component_surface_kinds) >= 3
    assert proposal.product_admission_claimed is False
    candidate = model.build_seeded_mechanics_candidate_v1(
        state, seed, structural_memory=model._structural_memory(state, None),
        adaptive_refinement=True,
    )
    mesh = candidate["mesh_candidate"]
    assert mesh.seeded_surface is not None
    assert mesh.seeded_surface.layer_names == seed.layer_names
    assert mesh.vertex_component_ids.unique().numel() >= 3


def test_duplicate_slot_fields_abstain_without_double_mesh(monkeypatch):
    model, state, policy = _pair(monkeypatch, identical=True)
    with pytest.raises(ValueError, match="DUPLICATE_FIELD_ABSTAIN"):
        propose_product_hybrid_open_m0_v1(
            model=model, state=state,
            signed_seed=_signed(state.scene_triplanes), policy=policy,
        )


def test_component_capacity_abstains_instead_of_silently_dropping_a_sheet(
    monkeypatch,
):
    model, state, policy = _pair(monkeypatch, count=3, max_open=2)
    with pytest.raises(ValueError, match="COMPONENT_CAPACITY_ABSTAIN"):
        propose_product_hybrid_open_m0_v1(
            model=model, state=state,
            signed_seed=_signed(state.scene_triplanes), policy=policy,
        )


def test_compiler_serializes_model_only_multi_open_evidence(monkeypatch):
    from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import (
        _tessa_candidate_tensors_v1,
    )

    model, state, policy = _pair(monkeypatch)
    source = propose_product_hybrid_open_m0_v1(
        model=model, state=state,
        signed_seed=_signed(state.scene_triplanes), policy=policy,
    )
    mesh = model.build_seeded_mechanics_candidate_v1(
        state, source.hybrid.seed, adaptive_refinement=True,
    )["mesh_candidate"]
    proposal = {
        "mesh_candidate": mesh,
        "structural_token_proposal": torch.tensor(
            [[model.cfg.tessa.BOS]], dtype=torch.long,
        ),
        "mesh_status": "UNQUALIFIED_MESH_CANDIDATE",
        "topology_candidate_abi": "ONE_IRIS_SEEDED_MESH_V1",
        "hybrid_open_component_surface_kinds":
            source.hybrid.component_surface_kinds,
        "hybrid_open_surface_authority": source.source_authority,
        "hybrid_open_selected_slot_index": source.predicted_open_slot_index,
        "hybrid_open_selected_slot_indices":
            source.predicted_open_slot_indices,
        "hybrid_open_slot_component_counts":
            source.hybrid.open_component_counts,
        "hybrid_open_candidate_sample_sha256s":
            source.hybrid.open_candidate_sample_sha256s,
        "hybrid_open_candidate_product_qualified": False,
    }
    arrays, receipt = _tessa_candidate_tensors_v1(proposal)
    assert receipt["tessa_seed_hybrid_open_selected_slots"] == [0, 3]
    assert len(receipt["tessa_seed_hybrid_open_component_counts"]) == 2
    assert receipt["tessa_seed_hybrid_product_qualified"] is False
    import io
    import numpy as np
    from compiler.rss_vnext.workers.rss_vnext_shape_executor_v4 import (
        _tensor_archive,
    )
    from compiler.rss_vnext.workers.rss_vnext_mesh_executor_v3 import (
        _validate_candidate,
    )
    blob = _tensor_archive(
        **arrays, scene_triplanes=state.scene_triplanes,
    )
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        named = {k: archive[k] for k in archive.files}
    audited = _validate_candidate(
        named, {**receipt, "mesh_status":"UNQUALIFIED_MESH_CANDIDATE"},
    )
    assert audited["hybrid_m0_topology_court"]["open"] >= 2
    assert audited["hybrid_m0_topology_court"]["closed"] >= 1
    forged = {
        **receipt,
        "tessa_seed_hybrid_open_component_counts":[1,999],
        "mesh_status":"UNQUALIFIED_MESH_CANDIDATE",
    }
    with pytest.raises(RuntimeError,match="MULTI_OPEN_RECEIPT_COUNT"):
        _validate_candidate(named, forged)
    corrupted = dict(proposal)
    corrupted["hybrid_open_slot_component_counts"] = (500, 500)
    with pytest.raises(RuntimeError, match="HYBRID_EVIDENCE_INVALID"):
        _tessa_candidate_tensors_v1(corrupted)
