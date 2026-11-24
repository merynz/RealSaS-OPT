"""Machine-enforced RSS.vNext CI execution owner; no unreviewed per-commit court fan-out."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY = json.loads((ROOT / "canonical/CI_EXECUTION_AUTHORITY_V1.json").read_text(encoding="utf-8"))
WF = ROOT / ".github" / "workflows"


def _source(name: str) -> str:
    path = WF / name
    assert path.is_file(), name
    return path.read_text(encoding="utf-8")


def _pr_block(source: str) -> str:
    match = re.search(r"(?ms)^  pull_request:\s*\n(.*?)(?=^  [A-Za-z_][\w-]*:|^(?:permissions|concurrency|jobs):|\Z)", source)
    assert match, "Missing pull_request event"
    return match.group(1)


def test_exact_one_shared_authority_for_rss_vnext_fast_and_full():
    assert POLICY["schema"] == "RealSaS.CIExecutionAuthority.v1"
    p = POLICY["pr_policy"]
    fast = p["fast_on_synchronize"]
    full = p["full_on_open_reopen_ready_or_explicit_dispatch"]
    assert len(fast) == p["max_automatic_sync_workflows_in_rss_vnext_court"] == 10
    assert len(full) == 16
    assert len(set(fast + full)) == 26
    assert set(fast).isdisjoint(full)
    assert len(fast) == len(set(fast)) and len(full) == len(set(full))


def test_full_courts_never_relaunch_on_every_synchronize():
    for name in POLICY["pr_policy"]["full_on_open_reopen_ready_or_explicit_dispatch"]:
        content = _source(name)
        assert re.search(r"(?m)^  workflow_dispatch:\s*$", content), name
        block = _pr_block(content)
        assert re.search(r"(?m)^    types: \[opened, reopened, ready_for_review\]$", block), name
        assert "synchronize" not in block, name
        assert "concurrency:" in content and "cancel-in-progress:" in content, name


def test_fast_pr_checks_retain_cancel_and_latest_head_revalidation():
    for name in POLICY["pr_policy"]["fast_on_synchronize"]:
        content = _source(name)
        block = _pr_block(content)
        types = re.search(r"(?m)^    types:\s*\[([^]]+)\]", block)
        assert not types or "synchronize" in types.group(1), name
        assert "concurrency:" in content and "cancel-in-progress:" in content, name


def test_full_admission_is_sha_exact_and_runner_execution_is_separate():
    admission = _source("ci_pr_full_admission_v1.yml")
    assert "workflow_dispatch:" in admission
    assert "github.rest.pulls.get" in admission
    assert "head.sha" in admission and "head_sha:" in admission
    assert "full_on_open_reopen_ready_or_explicit_dispatch" in admission
    assert "fast_on_synchronize" in admission
    assert "github.rest.actions.listWorkflowRunsForRepo" in admission
    assert "run.conclusion === 'success'" in admission
    assert "actions: read" in admission
    assert "runs-on: ubuntu-latest" in admission
    assert "pull_request:" not in admission
    physical = _source("platform_developer_deploy.yml")
    assert "name: platform-developer-deployment" in physical
    assert "  workflow_dispatch:" in physical
    assert "  pull_request:" not in physical and "  push:" not in physical
    assert "if: github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'" in physical
    assert "runs-on: [self-hosted, linux, x64, realsas]" in physical


def test_zero_job_orphan_monitor_is_read_only_and_never_an_execution_owner():
    monitor = _source("ci_queue_sentinel_v1.yml")
    assert "schedule:" in monitor and "workflow_dispatch:" in monitor
    assert "actions: read" in monitor
    assert "runs-on: ubuntu-latest" in monitor
    assert "listWorkflowRunsForRepo" in monitor and "listJobsForWorkflowRun" in monitor
    assert "cancelWorkflowRun" not in monitor and "deleteWorkflowRun" not in monitor
    assert "DELETE /repos" not in monitor
    assert "  pull_request:" not in monitor and "  push:" not in monitor
    assert not (WF / "rss_vnext_pr448_queue_drain.yml").exists(), "Delete unsafe legacy cleanup"


def test_gc_and_hosted_first_historical_owners_exist():
    assert (ROOT / POLICY["gc"]["owner"]).is_file()
    assert (ROOT / POLICY["gc"]["tests"]).is_file()
    assert (ROOT / "tests/repository/test_self_hosted_execution_policy.py").is_file()
    assert (ROOT / "docs/platform/CI_EXECUTION_AUTHORITY.md").is_file()
    assert POLICY["historical_provenance"]["hosted_and_gc"].startswith("1888d9")
    assert POLICY["historical_provenance"]["physical_deploy_manual"].startswith("9f9f53")


def test_explicit_full_court_request_reaches_all_governed_pr_path_filters():
    p = POLICY["pr_policy"]
    request_path = p["explicit_full_court_request_path"]
    assert request_path == "canonical/CI_EXACT_HEAD_COURT_REQUEST_V1.json"
    request = json.loads((ROOT / request_path).read_text(encoding="utf-8"))
    assert request["schema"] == "RealSaS.CIExactHeadCourtRequest.v1"
    assert request["admission_granted"] is False
    for name in p["fast_on_synchronize"] + p["full_on_open_reopen_ready_or_explicit_dispatch"]:
        block = _pr_block(_source(name))
        assert "paths-ignore:" not in block, name
        if re.search(r"(?m)^    paths:", block):
            assert re.search(r"(?m)^      - ['\"]?" + re.escape(request_path) + r"['\"]?$", block), name


def test_private_court_is_manual_owner_bound_and_matches_public_command_owners():
    from tools.ci.private_court_jobs_v1 import groups, job_blocks, job_name, verify_or_write
    private = POLICY["pr_policy"]["private_ci"]
    assert private["manual_owner_only"] is True
    assert private["physical_runner_allowed"] is False
    assert private["private_automatic_governed_checks"] is False
    assert private["independent_main_verification_required"] is True
    assert private["runner_label"] == "realsas-private-ci"
    guard = private["guard"]
    for term in (
        "github.event.repository.private == true",
        "github.event_name == 'workflow_dispatch'",
        "github.actor == github.repository_owner",
        "github.triggering_actor == github.repository_owner",
        "github.ref_type == 'branch'",
        "github.ref != 'refs/heads/main'",
        "inputs.private_ci_head == github.sha",
        "inputs.private_ci_run_id == ''",
    ):
        assert term in guard
    source = _source(private["workflow"])
    assert "  pull_request:" not in source and "  push:" not in source
    assert "  workflow_dispatch:" in source
    verify_or_write(ROOT)
    blocks = job_blocks(source)
    expected = {job_name(i, job) for i, (_, jobs) in enumerate(groups(POLICY)) for job in jobs}
    assert len(expected) == 27
    assert set(blocks) == expected | {"verify", "private-preflight", "private-verify"}
    for name in expected:
        body = blocks[name]
        assert "    if: " + guard in body
        assert "    needs: private-preflight" in body
        assert "    runs-on: [realsas-private-ci]" in body
        assert "    permissions:\n      contents: read" in body
        assert "persist-credentials: false" in body
        assert "Verify exact private CI checkout" in body
        assert "self-hosted, linux, x64, realsas" not in body
    assert "    if: " + guard in blocks["private-preflight"]
    assert "github.ref == 'refs/heads/main'" in blocks["private-verify"]
    assert "actions: read" in blocks["private-verify"]
    assert "git push" not in source
    assert "PLATFORM_ROOT: /home/monster/realsas_platform" not in source


def test_private_court_verifier_rejects_skips_missing_jobs_wrong_runner_and_stale_head():
    from copy import deepcopy
    import pytest
    from tools.ci.private_court_jobs_v1 import groups, job_name
    from tools.ci.private_court_admission_v1 import verify_jobs, check_run
    snap = {"repo": "owner/repo", "owner": "owner", "pr": 1,
            "head": "a" * 40, "base": "b" * 40, "branch": "review/private-ci"}
    names = ["private-preflight"] + [
        job_name(i, job) for i, (_, jobs) in enumerate(groups(POLICY)) for job in jobs
    ]
    rows = []
    for i, name in enumerate(names, 1):
        rows.append({"name": name, "id": i, "head_sha": snap["head"],
                     "status": "completed", "conclusion": "success",
                     "labels": ["realsas-private-ci"], "runner_name": "isolated",
                     "steps": [{"name": "Verify exact private CI checkout", "conclusion": "success"},
                               {"name": "Verify reviewed PR and generated private court",
                                "conclusion": "success"}]})
    assert len(verify_jobs(POLICY, rows, snap)) == 26
    for field, bad in (("conclusion", "skipped"), ("head_sha", "c" * 40),
                       ("labels", ["self-hosted", "linux", "x64", "realsas"]),
                       ("steps", [])):
        corrupt = deepcopy(rows)
        corrupt[-1][field] = bad
        with pytest.raises(RuntimeError, match="ALL_26_GROUPS_NOT_VERIFIED"):
            verify_jobs(POLICY, corrupt, snap)
    with pytest.raises(RuntimeError, match="ALL_26_GROUPS_NOT_VERIFIED"):
        verify_jobs(POLICY, rows[:-1], snap)
    corrupt = deepcopy(rows)
    corrupt[0]["conclusion"] = "skipped"
    with pytest.raises(RuntimeError, match="PREFLIGHT_NOT_SUCCESS"):
        verify_jobs(POLICY, corrupt, snap)
    with pytest.raises(RuntimeError, match="CANDIDATE_VERIFICATION_EXECUTED"):
        verify_jobs(POLICY, rows + [{"name": "private-verify", "conclusion": "success"}], snap)
    run = {"id": 9, "event": "workflow_dispatch", "path": ".github/workflows/ci_pr_full_admission_v1.yml",
           "head_sha": snap["head"], "head_branch": snap["branch"],
           "head_repository": {"full_name": snap["repo"]}, "actor": {"login": "owner"},
           "triggering_actor": {"login": "owner"}, "status": "completed", "conclusion": "success",
           "display_title": f"Private court PR 1 @ {snap['head']}", "run_attempt": 1}
    check_run(run, snap, 9)
    with pytest.raises(RuntimeError, match="EXACT_RUN_DRIFT"):
        check_run(run, snap, 8)
    with pytest.raises(RuntimeError, match="OWNER_DISPATCH_REQUIRED"):
        check_run({**run, "triggering_actor": {"login": "other"}}, snap, 9)
