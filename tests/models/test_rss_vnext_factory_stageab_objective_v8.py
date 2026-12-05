"""CPU integration contract for F16 A/B dispatch.

Only the heavyweight diffusion objective and the independent source court
are replaced by fixtures. The real Factory dispatch, stage-specific profile,
task-state hashing, scheduler pin and review gate are exercised. This is
not pretrained graph execution or source admission.
"""
from types import SimpleNamespace

import pytest
import torch

from models.rss_vnext.factory_reference_layer_bank_v1 import digest_json
from tools.truth_foundry import native_factory_stageab_objective_v8 as ab
from tools.truth_foundry.native_factory_objective_v8 import execute_factory_actor_objective_v8


class ScheduleConfig(dict):
    __getattr__ = dict.__getitem__


def scheduler():
    return SimpleNamespace(
        config=ScheduleConfig(num_train_timesteps=1000, beta_schedule="linear",
                              beta_start=.00085, beta_end=.012, prediction_type="epsilon"),
        betas=torch.linspace(.00085, .012, 1000),
    )


def authorize(kw, profile):
    kw["registry"][profile["source_qualification_key"]+":factory_objective:"+kw["stage"]] = dict(
        schema=ab.SCHEMA, profile_sha256=digest_json(profile),
        dataset_manifest_sha256=kw["manifest"], independent_objective_input_review=True,
    )


def test_stage_a_profile_pins_scheduler_task_and_noise(monkeypatch):
    model = object.__new__(ab.NativeSingleReferenceCanonicalizerV1)
    torch.nn.Module.__init__(model)
    model.reference = torch.nn.Linear(2, 2)
    model.denoiser = torch.nn.Linear(2, 2)
    model.alpha_head = None
    schedule = scheduler()
    model._verified_native_stage_a_ancestor_sha256 = "b"*64
    model._verified_native_training_scheduler_sha256 = ab.scheduler_identity_v1(schedule)
    batch = SimpleNamespace(source_render_qualification_key="actor:A")
    calls = []
    monkeypatch.setattr(ab, "bind_factory_reference_batches_v1", lambda **kw: {})
    monkeypatch.setattr(ab.NativeSingleReferenceCanonicalizerV1, "objective",
                        lambda self, batch, **kw: (calls.append((batch, kw)) or torch.tensor(1.)))
    kw = dict(model=model, manifest="a"*64,
              registry={"actor:A": {"stage_a_pretrained_graph_sha256": "b"*64}},
              source_asset_sha256="c"*64, reference_program_sha256="d"*64,
              stage="STAGE_A", batch=batch, scheduler=schedule,
              inputs=dict(timesteps=torch.tensor([3]), noise=torch.zeros(1, 4, 1, 2, 2)))
    profile = ab.bind_factory_stageab_objective_v8(**kw)
    with pytest.raises(ValueError, match="EXTERNAL_PROFILE_HOLD"):
        execute_factory_actor_objective_v8(**kw)
    assert not calls
    authorize(kw, profile)
    result, report = execute_factory_actor_objective_v8(**kw)
    assert result["loss"].item() == 1. and calls[0][0] is batch
    assert report["objective_executed"] and not report["training_admission"]
    with pytest.raises(ValueError, match="EXTERNAL_PROFILE_HOLD"):
        execute_factory_actor_objective_v8(**{**kw, "inputs": {**kw["inputs"], "noise": torch.ones_like(kw["inputs"]["noise"])}})
    with torch.no_grad():
        model.reference.weight.add_(1.)
    with pytest.raises(ValueError, match="EXTERNAL_PROFILE_HOLD"):
        execute_factory_actor_objective_v8(**kw)
    schedule.betas[0] += .001
    with pytest.raises(ValueError, match="A_ANCESTRY_HOLD"):
        execute_factory_actor_objective_v8(**kw)
    assert len(calls) == 1


def test_stage_b_profile_pins_external_graph_level_and_local_seed(monkeypatch):
    model = ab.NativeStageBReferenceV1(SimpleNamespace(unet=torch.nn.Linear(2, 2)), (), "b"*64)
    batch = SimpleNamespace(key="actor:B")
    row = {"semantic_level": 1, "stage_b_pretrained_graph_sha256": "e"*64}
    calls = []
    monkeypatch.setattr(ab, "bind_factory_reference_batches_v1",
                        lambda **kw: {"stage_b_by_level": {1: batch}})
    def objective(model, batch, *, scheduler, level, generator):
        calls.append((level, torch.rand(4, generator=generator)))
        return torch.tensor(2.)
    monkeypatch.setattr(ab, "native_stage_b_objective_v1", objective)
    kw = dict(model=model, manifest="a"*64, registry={batch.key: row},
              source_asset_sha256="c"*64, reference_program_sha256="d"*64,
              stage="STAGE_B", batch=batch, scheduler=scheduler(), inputs={"seed": 9})
    with pytest.raises(ValueError, match="B_GRAPH_ANCESTRY_HOLD"):
        ab.bind_factory_stageab_objective_v8(**kw)
    row["stage_b_pretrained_graph_sha256"] = "b"*64
    profile = ab.bind_factory_stageab_objective_v8(**kw)
    authorize(kw, profile)
    before = torch.random.get_rng_state().clone()
    for _ in range(2):
        result, report = execute_factory_actor_objective_v8(**kw)
        assert result["loss"].item() == 2.
        assert report["objective_executed"] and not report["gradient_qualified"]
    assert calls[0][0] == calls[1][0] == 1
    assert torch.equal(calls[0][1], calls[1][1])
    assert torch.equal(before, torch.random.get_rng_state())
    with pytest.raises(ValueError, match="EXTERNAL_PROFILE_HOLD"):
        execute_factory_actor_objective_v8(**{**kw, "inputs": {"seed": 10}})
    with pytest.raises(ValueError, match="B_DOMAIN"):
        execute_factory_actor_objective_v8(**{**kw, "inputs": {"seed": True}})
    assert len(calls) == 2
