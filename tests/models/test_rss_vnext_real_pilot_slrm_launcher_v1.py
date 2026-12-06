from __future__ import annotations

"""Only synthetic policy fixtures; never counted as real-source GPU training."""

from dataclasses import replace
import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from models.rss_vnext.product_real_pilot_slrm_launcher_v1 import (
    PilotSLRMPhasePlanV1, _ProvenanceBoundSLRMTrainerV1,
    build_real_pilot_slrm_phase_v1,
)
from models.rss_vnext.product_real_pilot_execution_v1 import (
    PilotLedgerV1, SCHEMA as LEDGER_SCHEMA,
)
from models.rss_vnext.product_real_pilot_cohort_v1 import (
    RealPilotCohortReceiptV1, SCHEMA as COHORT_SCHEMA,
)
from models.rss_vnext.realsas_scene_conditioning_v1 import (
    native_single_generation_binding_v1,NativeStageBConditioningBankV1,
)
from models.rss_vnext.realsas_joint_slrm_render_v1 import (
    STAGE_1, STAGE_2, STAGE_3,
)
from models.rss_vnext.realsas_slrm_training_driver_v1 import (
    RealSaSSLRMBatchV1, RealSaSSLRMTrainingLossWeightsV1,
    RealSaSSLRMTrainerV1,
)


A_SHA = "1" * 64
B_SHA = "b" * 64
POSE_SHA = "d" * 64


def generation_pin(source_sha="c" * 64):
    return native_single_generation_binding_v1(
        stage_a_checkpoint_sha256=A_SHA,
        stage_b_checkpoint_sha256=B_SHA,
        source_binding_sha256=source_sha,
        pose_program_sha256=POSE_SHA,
    )


def plan():
    return PilotSLRMPhasePlanV1(
        nerf_single_layer_steps=2, nerf_outside_in_steps=2,
        flexicubes_multilayer_steps=1, learning_rate=1e-4,
    )


def test_slrm_c_three_subphases_are_ordered_and_nonempty():
    p = plan()
    p.validate()
    assert p.total_steps == 5
    assert tuple(p.required_stage(i) for i in range(5)) == (
        STAGE_1, STAGE_1, STAGE_2, STAGE_2, STAGE_3,
    )
    with pytest.raises(ValueError, match="CURSOR_OUT_OF_RANGE"):
        p.required_stage(5)
    for invalid in (
        replace(p, nerf_single_layer_steps=0),
        replace(p, flexicubes_multilayer_steps=0),
        replace(p, learning_rate=float("nan")),
        replace(p, clip_gradient_norm=0),
    ):
        with pytest.raises(ValueError, match="PHASE_PLAN_INVALID"):
            invalid.validate()


def test_c_must_have_real_completed_b_before_model_or_optimizer_created():
    cohort = RealPilotCohortReceiptV1(
        schema=COHORT_SCHEMA, cohort_sha256="a" * 64,
        total_assets=300, train_assets=280, val_assets=10,
        unseen_test_assets=10, lineage_groups=300,
        teacher_family_coverage_train={},
        source_evidence_bytes_verified=True,
    )
    ledger = PilotLedgerV1(
        schema=LEDGER_SCHEMA, cohort_sha256=cohort.cohort_sha256,
        completed=(),
    )
    with pytest.raises(ValueError, match="B_NOT_ADMITTED"):
        build_real_pilot_slrm_phase_v1(
            model=None, ledger=ledger, cohort=cohort,
            a_task_weights_path="/tmp/nonexistent-a.safetensors",
            b_task_weights_path="/tmp/nonexistent-b.safetensors",
            pose_program_sha256=POSE_SHA,
            plan=plan(),
            trusted_source_3d_render_registry={"not": "a source"},
            weights=RealSaSSLRMTrainingLossWeightsV1(),
        )


class _FakeSLRM:
    def __init__(self):
        self.global_step = 0
        self.model = nn.Module()
        self.model.iris = nn.Linear(1, 1)
        self.called = 0

    def train_step(self, batch):
        self.called += 1
        self.global_step += 1
        self.model.iris.weight.grad = torch.ones_like(self.model.iris.weight)
        return {"total": torch.ones((), requires_grad=True)}


def _batch(stage, b_hash):
    # The actual S-LRM trainer, unlike this policy double, independently
    # checks the tensor bytes and source 3D render admission registry.
    return RealSaSSLRMBatchV1(
        conditioning_rgba=torch.empty(1, 6, 4, 8, 8),
        conditioning_cameras=torch.empty(1, 6, 13),
        conditioning_authority="SIX_VIEW_PRIOR",
        source_binding_sha256="c" * 64,
        original_observed_view_count=1,
        generating_checkpoint_sha256=b_hash,
        original_source_rgba=torch.empty(1,1,4,8,8),
        native_stage_b_bank=NativeStageBConditioningBankV1(
            torch.zeros(1,6,3,16,16),torch.zeros(1,6,3,16,16),torch.zeros(1,6,13),"e"*64),
        ray_xyz=torch.empty(1, 2, 2, 3),
        ray_deltas=torch.empty(1, 2, 2),
        ray_depths=torch.empty(1, 2, 2),
        ray_directions=torch.empty(1, 2, 3),
        keep_roles=torch.empty(1, 2, 1),
        source_3d_render_target=SimpleNamespace(stage=stage),
        admitted_3d_render_key="fixture-only",
    )


def test_slrm_provenance_and_order_rejected_before_optimizer_step():
    fake = _FakeSLRM()
    bound = _ProvenanceBoundSLRMTrainerV1(
        fake, plan=plan(), a_checkpoint_sha256=A_SHA,
        b_checkpoint_sha256=B_SHA, pose_program_sha256=POSE_SHA,
        cohort_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="B_PROVENANCE_OR_STAGE_DRIFT"):
        bound.train_step(_batch(STAGE_1, "f" * 64))
    with pytest.raises(ValueError, match="B_PROVENANCE_OR_STAGE_DRIFT"):
        bound.train_step(_batch(STAGE_3, generation_pin()))
    with pytest.raises(ValueError,match="B_PROVENANCE_OR_STAGE_DRIFT"):
        bound.train_step(replace(_batch(STAGE_1,generation_pin()),native_stage_b_bank=None))
    assert fake.called == 0
    for stage in (STAGE_1, STAGE_1, STAGE_2, STAGE_2, STAGE_3):
        bound.train_step(_batch(stage, generation_pin()))
    assert fake.global_step == 5
    with pytest.raises(RuntimeError, match="UNSCHEDULED_STEP"):
        bound.train_step(_batch(STAGE_3, generation_pin()))


def test_slrm_shared_h_reachability_is_not_optional():
    fake = _FakeSLRM()
    original = fake.train_step
    def disconnected(batch):
        result = original(batch)
        fake.model.iris.weight.grad = None
        return result
    fake.train_step = disconnected
    bound = _ProvenanceBoundSLRMTrainerV1(
        fake, plan=plan(), a_checkpoint_sha256=A_SHA,
        b_checkpoint_sha256=B_SHA, pose_program_sha256=POSE_SHA,
        cohort_sha256="a" * 64,
    )
    with pytest.raises(RuntimeError, match="SHARED_H_GRADIENT_MISSING"):
        bound.train_step(_batch(STAGE_1, generation_pin()))

def test_c_to_d_handoff_rejects_partial_phase_and_allows_finished_phase(tmp_path):
    fake = _FakeSLRM()
    def export(path, *, target_kind):
        assert target_kind == "MIRA_CODEC"
        fake.last_export = str(path)
        return "sealed-c-d-test"
    fake.export_phase_handoff = export
    bound = _ProvenanceBoundSLRMTrainerV1(
        fake, plan=plan(), a_checkpoint_sha256=A_SHA,
        b_checkpoint_sha256=B_SHA, pose_program_sha256=POSE_SHA,
        cohort_sha256="a" * 64,
    )
    with pytest.raises(RuntimeError, match="INCOMPLETE_C_TO_D_HANDOFF"):
        bound.export_phase_handoff(tmp_path / "c-d.pt")
    for stage in (STAGE_1, STAGE_1, STAGE_2, STAGE_2, STAGE_3):
        bound.train_step(_batch(stage, generation_pin()))
    assert bound.export_phase_handoff(tmp_path / "c-d.pt") == "sealed-c-d-test"


def test_c_resume_binding_rejects_changed_b_and_phase_plan(tmp_path):
    fake = _FakeSLRM()
    def save(path, *, sampler_cursor):
        path.write_text(json.dumps({
            "step": fake.global_step, "cursor": sampler_cursor,
        }))
    def load(path):
        value = json.loads(path.read_text())
        fake.global_step = value["step"]
        return value["cursor"]
    fake.save_checkpoint = save
    fake.load_checkpoint = load
    bound = _ProvenanceBoundSLRMTrainerV1(
        fake, plan=plan(), a_checkpoint_sha256=A_SHA,
        b_checkpoint_sha256=B_SHA, pose_program_sha256=POSE_SHA,
        cohort_sha256="a" * 64,
    )
    bound.train_step(_batch(STAGE_1, generation_pin()))
    checkpoint = tmp_path / "source-c-resume.pt"
    bound.save_resume_checkpoint(checkpoint, sampler_cursor=7)

    mismatched_b = _ProvenanceBoundSLRMTrainerV1(
        fake, plan=plan(), a_checkpoint_sha256=A_SHA,
        b_checkpoint_sha256="f" * 64, pose_program_sha256=POSE_SHA,
        cohort_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="RESUME_PROVENANCE_DRIFT"):
        mismatched_b.load_resume_checkpoint(checkpoint)
    mismatched_schedule = _ProvenanceBoundSLRMTrainerV1(
        fake, plan=replace(plan(), nerf_single_layer_steps=3),
        a_checkpoint_sha256=A_SHA, b_checkpoint_sha256=B_SHA,
        pose_program_sha256=POSE_SHA, cohort_sha256="a" * 64,
    )
    with pytest.raises(ValueError, match="RESUME_PROVENANCE_DRIFT"):
        mismatched_schedule.load_resume_checkpoint(checkpoint)

    fake.global_step = 0
    assert bound.load_resume_checkpoint(checkpoint) == 7
    assert bound.global_step == 1
    assert bound._resume_attested
    checkpoint.write_text("modified checkpoint")
    with pytest.raises(ValueError, match="RESUME_PROVENANCE_DRIFT"):
        bound.load_resume_checkpoint(checkpoint)

def test_slrm_owner_gradient_gate_runs_before_optimizer_step():
    # Directly exercise the real trainer train_step without fabricating
    # a source-authoritative 3D training batch for its heavy objective.
    model = nn.Module()
    model.iris = nn.Linear(1, 1)
    model.unrelated = nn.Linear(1, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
    trainer = object.__new__(RealSaSSLRMTrainerV1)
    trainer.model = model
    trainer.optimizer = optimizer
    trainer.global_step = 0
    trainer.clip_gradient_norm = 1.
    trainer.required_gradient_prefixes = ("iris.",)
    from models.rss_vnext.realsas_slrm_training_driver_v1 import REALSAS_SIX_VIEW_TRAINING_PROFILE
    trainer.input_profile = REALSAS_SIX_VIEW_TRAINING_PROFILE
    trainer._assert_optimizer_ownership = lambda: None
    trainer.objective = lambda batch: {
        "total": model.unrelated.weight.square().sum()
    }
    old = model.unrelated.weight.detach().clone()
    with pytest.raises(RuntimeError, match="REQUIRED_OWNER_GRADIENT_MISSING"):
        trainer.train_step(None)
    assert trainer.global_step == 0
    assert not optimizer.state
    assert torch.equal(model.unrelated.weight, old)

    trainer.objective = lambda batch: {
        "total": (model.unrelated.weight.square().sum()
                  + model.iris.weight.square().sum())
    }
    trainer.train_step(None)
    assert trainer.global_step == 1
    assert not torch.equal(model.unrelated.weight, old)


def test_native_a_b_positive_launcher_reaches_actual_shared_c_trainer(tmp_path,monkeypatch):
    from hashlib import sha256
    from models.rss_vnext import RSSvNextConfig,RSSvNextPatchEncoderForTests,RSSvNextUnifiedCharacterModel
    from models.rss_vnext import product_real_pilot_slrm_launcher_v1 as launcher
    # Isolate upstream admission; exercise actual artifact-byte checks,
    # native binding and real optimizer/trainer construction.
    a=tmp_path/"a.pt"; b=tmp_path/"b.pt"
    a.write_bytes(b"fixture-a"); b.write_bytes(b"fixture-b")
    rows=tuple(SimpleNamespace(stage=stage,output_checkpoint_path=str(path),
        output_checkpoint_sha256=sha256(path.read_bytes()).hexdigest())
        for stage,path in (("A_SINGLE_REFERENCE_CANONICALIZATION_V1",a),("B_NATIVE_UNCLIP_SIX_VIEW_V1",b)))
    ledger=SimpleNamespace(validate=lambda:None,cohort_sha256="a"*64,next_stage="C_SLRM",completed=rows)
    cohort=SimpleNamespace(source_evidence_bytes_verified=True,cohort_sha256="a"*64)
    monkeypatch.setattr(launcher,"requalify_pilot_ledger_artifacts_v1",lambda *args,**kwargs:None)
    cfg=RSSvNextConfig.tiny_for_test()
    model=RSSvNextUnifiedCharacterModel(cfg,vision_encoder=RSSvNextPatchEncoderForTests(cfg.iris.image_token_dim))
    prepared=build_real_pilot_slrm_phase_v1(model=model,ledger=ledger,cohort=cohort,
        a_task_weights_path=a,b_task_weights_path=b,pose_program_sha256=POSE_SHA,plan=plan(),
        trusted_source_3d_render_registry={"fixture":{}},weights=RealSaSSLRMTrainingLossWeightsV1(lpips=0.))
    assert prepared.trainer.trainer.model is model
    assert prepared.trainer.a_checkpoint_sha256==rows[0].output_checkpoint_sha256
    assert prepared.trainer.b_checkpoint_sha256==rows[1].output_checkpoint_sha256
    assert not prepared.trainer.trainer.optimizer.state
    assert all(not p.requires_grad for p in model.mira.parameters())
    assert all(not p.requires_grad for p in model.axis.parameters())
