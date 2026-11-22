from __future__ import annotations

from dataclasses import replace
import pytest
import torch

from models.rss_vnext.contracts import RSSvNextConfig
from models.axis.rig_program_model_v6 import (
    AXISRigProgramModelV6, AXISSequenceV6, RigProgramEventV6,
    RigTokenKindV6,
)

PIETA_NATIVE_JOINT_SLOTS = 495


def _pieta_native_capacity_events():
    """Real Pieta counts; no learned or guessed control/DOF/skin labels."""
    n = PIETA_NATIVE_JOINT_SLOTS
    events = [RigProgramEventV6(RigTokenKindV6.BOS)]
    events.extend(
        RigProgramEventV6(
            RigTokenKindV6.JOINT,
            coord_indices=(1, 2, 3),
            pointer_a=i - 1,
        ) for i in range(n)
    )
    events.append(RigProgramEventV6(RigTokenKindV6.FRAMES_START))
    events.extend(
        RigProgramEventV6(
            RigTokenKindV6.FRAME,
            pointer_a=i,
            frame_6d=(1., 0., 0., 0., 1., 0.),
        ) for i in range(n)
    )
    for kind in (
        RigTokenKindV6.CONTROLS_START,
        RigTokenKindV6.CHAINS_START,
        RigTokenKindV6.CONSTRAINTS_START,
        RigTokenKindV6.ANCHORS_START,
        RigTokenKindV6.SKIN_START,
    ):
        events.append(RigProgramEventV6(kind))
    events.extend(
        RigProgramEventV6(RigTokenKindV6.SKIN_CODE, skin_code_id=0)
        for _ in range(n * 4)
    )
    events.append(RigProgramEventV6(RigTokenKindV6.EOS))
    return tuple(events)


def test_real_pieta_native_slot_count_fits_product_axis_v6_without_clamping():
    torch.set_num_threads(1)
    cfg = RSSvNextConfig()
    a = cfg.axis_config()
    events = _pieta_native_capacity_events()
    assert len(events) == 2978
    assert cfg.control_max_seq >= len(events)
    assert a.max_sequence_length >= len(events)
    assert a.max_pointer_entities > PIETA_NATIVE_JOINT_SLOTS - 1
    seq = AXISSequenceV6.from_events(events, device=torch.device("cpu"))
    seq.validate(a)

    small = replace(a, scene_dim=16, hidden_dim=32, heads=4, layers=1)
    net = AXISRigProgramModelV6(small)
    embedded = net._embed(seq)
    assert embedded.shape == (1, len(events), 32)
    assert torch.isfinite(embedded).all()
    assert not torch.equal(
        net.pointer_embedding.weight[257],
        net.pointer_embedding.weight[495],
    )
    assert int(seq.pointer_a.max()) == 494


def test_axis_rejects_pointer_overflow_instead_of_clamping():
    cfg = replace(RSSvNextConfig.tiny_for_test().axis_config(),
                  scene_dim=16, hidden_dim=32, layers=1, heads=4)
    net = AXISRigProgramModelV6(cfg)
    seq = AXISSequenceV6.from_events([
        RigProgramEventV6(RigTokenKindV6.BOS),
        RigProgramEventV6(RigTokenKindV6.JOINT,
                          coord_indices=(1, 2, 3),
                          pointer_a=cfg.max_pointer_entities),
    ], device=torch.device("cpu"))
    with pytest.raises(ValueError, match="POINTER_ADDRESS_OUT_OF_RANGE"):
        net._embed(seq)
