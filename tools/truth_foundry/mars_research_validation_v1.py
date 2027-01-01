"""Data-free research model selection and locked-test receipt helpers.

Independent source-family review and exact trainer/checkpoint ownership remain
external prerequisites. The helpers do not run optimizers, touch files, infer
admission, or modify the existing V181 training session.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import re

_SHA = re.compile(r"[0-9a-f]{64}\Z")


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _pin(x):
    return isinstance(x, str) and _SHA.fullmatch(x) is not None


def _keys(x, name):
    _need(isinstance(x, (list, tuple)) and x and
          all(isinstance(k, str) and k and len(k) <= 200 for k in x),
          f"RESEARCH_{name}_INVALID")
    _need(len(set(x)) == len(x), f"RESEARCH_{name}_DUPLICATE")
    return tuple(x)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")).hexdigest()


@dataclass
class ValidationSelectorV1:
    training_groups: tuple
    validation_groups: tuple
    test_groups: tuple
    patience: int = 5
    min_delta: float = .002
    mode: str = "max"
    selection_policy: str = "exact_best"
    best_step: int | None = field(init=False, default=None)
    best: float | None = field(init=False, default=None)
    patience_best: float | None = field(init=False, default=None)
    stop_step: int | None = field(init=False, default=None)
    wait: int = field(init=False, default=0)
    history: list = field(init=False, default_factory=list)

    def __post_init__(self):
        self.training_groups = _keys(self.training_groups, "TRAIN")
        self.validation_groups = _keys(self.validation_groups, "VALIDATION")
        self.test_groups = _keys(self.test_groups, "TEST")
        t, v, h = map(set, (self.training_groups, self.validation_groups, self.test_groups))
        _need(not (t & v or t & h or v & h), "RESEARCH_SPLIT_GROUP_LEAK")
        _need(type(self.patience) is int and self.patience > 0 and
              type(self.min_delta) in (float, int) and math.isfinite(self.min_delta) and
              self.min_delta >= 0 and self.mode in ("min", "max") and
              self.selection_policy in ("exact_best", "material_delta_best"),
              "RESEARCH_VALIDATION_POLICY_INVALID")

    def observe(self, step, metrics):
        """Record validation only. Best selection freezes when patience expires.

        Fixed-budget arms may continue recording validation after the stop step;
        those observations never mutate the early-stop-selected checkpoint.
        """
        _need(type(step) is int and step > 0 and
              (not self.history or step > self.history[-1]["step"]),
              "RESEARCH_VALIDATION_STEP_INVALID")
        _need(isinstance(metrics, dict) and set(metrics) == set(self.validation_groups),
              "RESEARCH_VALIDATION_GROUP_MISMATCH_OR_TEST_LEAK")
        _need(all(type(x) in (int, float) and math.isfinite(x) for x in metrics.values()),
              "RESEARCH_VALIDATION_METRIC_INVALID")
        score = math.fsum(metrics.values()) / len(metrics)
        _need(math.isfinite(score), "RESEARCH_VALIDATION_METRIC_INVALID")
        if self.stop_step is None:
            direction = 1 if self.mode == "max" else -1
            best_delta = None if self.best is None else direction * (score - self.best)
            pat_delta = None if self.patience_best is None else direction * (score - self.patience_best)
            # Material-delta mode preserves legacy strict threshold selection;
            # exact-best mode saves every improvement, with material patience.
            threshold = self.min_delta if self.selection_policy == "material_delta_best" else 0
            if best_delta is None or best_delta > threshold:
                self.best, self.best_step = score, step
            material_reset = (pat_delta is None or
                              (pat_delta > self.min_delta if self.selection_policy == "material_delta_best"
                               else pat_delta >= self.min_delta and pat_delta > 0))
            if material_reset:
                self.patience_best, self.wait = score, 0
            else:
                self.wait += 1
            if self.wait >= self.patience:
                self.stop_step = step
        row = dict(step=step, score=score, best_step=self.best_step, best_score=self.best,
                   wait=self.wait, early_stop_step=self.stop_step)
        self.history.append(row)
        return dict(row)

    def receipt(self):
        _need(self.best_step is not None, "RESEARCH_VALIDATION_NO_OBSERVATIONS")
        return dict(
            schema="BUSTED.MARS.ResearchValidationSelection.v1",
            split_sha256=_digest(dict(train=self.training_groups,
                                      validation=self.validation_groups,
                                      test=self.test_groups)),
            patience=self.patience, min_delta=self.min_delta, mode=self.mode,
            selection_policy=self.selection_policy,
            best_step=self.best_step, best_score=self.best, early_stop_step=self.stop_step,
            history=[dict(x) for x in self.history], training_admission=False,
            production_admission=False,
        )


def freeze_fit_receipts_v1(expected_run_ids, fit_receipts, *,
                           expected_split_sha256, expected_optimizer_steps):
    """Verifies a preregistered all-arm barrier using independently pinned receipts.

    fit_receipts: mapping run ID -> (raw JSON bytes, expected SHA256). Expected
    run list, split and fixed compute precede training. Checkpoint digests in
    receipts identify bytes separately verified by the caller; this function
    never reads checkpoints or held data and does not grant access itself.
    """
    runs = _keys(expected_run_ids, "RUN_IDS")
    _need(isinstance(fit_receipts, dict) and set(fit_receipts) == set(runs),
          "RESEARCH_FIT_BARRIER_RUN_MISMATCH")
    _need(_pin(expected_split_sha256) and type(expected_optimizer_steps) is int and
          expected_optimizer_steps > 0, "RESEARCH_FIT_BARRIER_POLICY_INVALID")
    out = {}
    for run in runs:
        item = fit_receipts[run]
        _need(isinstance(item, (tuple, list)) and len(item) == 2,
              "RESEARCH_FIT_RECEIPT_INVALID")
        raw, pin = item
        _need(type(raw) is bytes and 0 < len(raw) <= 1024 * 1024 and _pin(pin) and
              hashlib.sha256(raw).hexdigest() == pin, "RESEARCH_FIT_RECEIPT_DRIFT")
        def unique(pairs):
            result = {}
            for key, value in pairs:
                _need(key not in result, "RESEARCH_FIT_RECEIPT_DUPLICATE_KEY")
                result[key] = value
            return result
        def reject_constant(_):
            raise ValueError("RESEARCH_FIT_RECEIPT_NONFINITE_JSON")
        try:
            d = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("RESEARCH_FIT_RECEIPT_INVALID") from exc
        _need(isinstance(d, dict) and d.get("run_id") == run and
              d.get("schema") == "BUSTED.MARS.ResearchFrozenFit.v1" and
              d.get("test_opened") is False and
              d.get("split_sha256") == expected_split_sha256 and
              type(d.get("optimizer_steps")) is int and
              d["optimizer_steps"] == expected_optimizer_steps,
              "RESEARCH_FIT_RECEIPT_POLICY_MISMATCH")
        _need(type(d.get("best_step")) is int and 0 < d["best_step"] <= expected_optimizer_steps and
              _pin(d.get("best_checkpoint_sha256")) and _pin(d.get("final_checkpoint_sha256")),
              "RESEARCH_FIT_CHECKPOINT_PIN_INVALID")
        out[run] = pin
    return dict(schema="BUSTED.MARS.ResearchFitBarrier.v1",
                status="ALL_PREREGISTERED_FITS_FROZEN",
                split_sha256=expected_split_sha256,
                optimizer_steps_per_run=expected_optimizer_steps,
                fit_receipt_sha256=out, test_opened=False,
                checkpoint_bytes_reverified=False,
                training_admission=False, production_admission=False)
