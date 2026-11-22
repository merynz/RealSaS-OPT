from __future__ import annotations

import datetime as dt
import importlib.util
from pathlib import Path
from unittest import mock

import pytest


MODULE = Path(__file__).resolve().parents[2] / "tools/ci/actions_storage_gc_v1.py"
spec = importlib.util.spec_from_file_location("actions_storage_gc_v1", MODULE)
assert spec and spec.loader
gc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gc)


def stamp(days: int) -> str:
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days)).isoformat()


def test_only_exact_ci_log_names_are_disposable():
    assert gc.DISPOSABLE_NAMES == {
        "generic-strength-tests-log",
        "compiler-regressions-junit",
        "single-m-caa-main-evidence",
    }
    assert not any(x in gc.DISPOSABLE_NAMES for x in (
        "corpus370-truth-observation-123",
        "busted-pieta-v6-private-source-bundle",
        "kaykit-free-raw",
        "teacher-checkpoint",
    ))


def test_scope_guard_stops_non_main_and_push():
    for event, ref in (("push", "refs/heads/main"), ("schedule", "refs/heads/research")):
        env = {"GITHUB_REPOSITORY": gc.REPO, "GITHUB_EVENT_NAME": event,
               "GITHUB_REF": ref, "GH_TOKEN": "fake", "BUSTED_GC_APPLY": "true"}
        with mock.patch.dict("os.environ", env, clear=True), pytest.raises(RuntimeError, match="STORAGE_GC_SCOPE_GUARD"):
            gc.main()


def test_apply_deletes_only_old_extra_exact_logs_and_never_source():
    data = [
        {"id": 1, "name": "generic-strength-tests-log", "created_at": stamp(9), "size_in_bytes": 200},
        {"id": 2, "name": "generic-strength-tests-log", "created_at": stamp(8), "size_in_bytes": 200},
        {"id": 3, "name": "generic-strength-tests-log", "created_at": stamp(7), "size_in_bytes": 200},
        {"id": 4, "name": "corpus370-truth-observation-abc", "created_at": stamp(30), "size_in_bytes": 10**9},
        {"id": 5, "name": "teacher-checkpoint", "created_at": stamp(30), "size_in_bytes": 10**9},
    ]
    deletions = []

    def inv(path, key, token, max_pages=150):
        return data if key == "artifacts" else []

    def api(method, path, token):
        if method == "DELETE":
            deletions.append(path)
        return {}

    env = {"GITHUB_REPOSITORY": gc.REPO, "GITHUB_EVENT_NAME": "schedule",
           "GITHUB_REF": "refs/heads/main", "GH_TOKEN": "fake",
           "BUSTED_GC_APPLY": "true"}
    with (mock.patch.dict("os.environ", env, clear=True),
          mock.patch.object(gc, "inventory", side_effect=inv),
          mock.patch.object(gc, "api", side_effect=api)):
        gc.main()
    assert deletions == ["/actions/artifacts/1"]


def test_manual_dispatch_defaults_to_read_only():
    env = {"GITHUB_REPOSITORY": gc.REPO, "GITHUB_EVENT_NAME": "workflow_dispatch",
           "GITHUB_REF": "refs/heads/main", "GH_TOKEN": "fake",
           "BUSTED_GC_APPLY": "false"}
    with (mock.patch.dict("os.environ", env, clear=True),
          mock.patch.object(gc, "inventory", return_value=[]),
          mock.patch.object(gc, "api") as api):
        gc.main()
    api.assert_not_called()


def test_large_source_workflows_use_drive_and_tiny_actions_receipts():
    root = Path(__file__).resolve().parents[2] / ".github/workflows"
    corpus = (root / "corpus370-platform-family-input-v2.yml").read_text()
    assert "Upload immutable bundle to Drive transport" in corpus
    receipt = corpus.split("Preserve compact Drive transport receipt only", 1)[1]
    assert "path: ${{ env.SUMMARY }}" in receipt
    assert "path: |" not in receipt
    assert "retention-days: 1" in receipt

    kaykit = (root / "kaykit-free-acquire-audit-v1.yml").read_text()
    assert "path: ${{ env.KAYKIT_PACK_ROOT }}/KAYKIT_FREE_SOURCE_AUDIT_V1.json" in kaykit
    assert "path: ${{ env.KAYKIT_PACK_ROOT }}/**" not in kaykit

    gltf = (root / "corpus370-gltf2-source-rig-animation-v1.yml").read_text()
    assert "Archive source rig and animation tensors to Drive" in gltf
    assert "path: ${{ env.OUTPUT_ROOT }}/CORPUS370_GLTF2_SOURCE_RIG_ANIMATION_SWEEP_V1.json" in gltf
    assert "rig_skin_source/*.npz" not in gltf

    observation = (root / "corpus370_truth_platform.yml").read_text()
    assert "Persist complete original observation to Drive" in observation
    assert "name: corpus370-truth-observation-receipt-" in observation
