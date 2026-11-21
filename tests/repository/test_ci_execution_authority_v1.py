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

def test_private_hosted_courts_reject_untrusted_pr_repositories():
    """Private hosted CI works on Free; no hosted PR may accept external forks."""
    guarded = (
        "proof_service_promotion_gate.yml",
        "architecture_v4_contract.yml",
        "current_mainline_self_hosted_ci.yml",
        "platform_go_contract_v1.yml",
        "model_mainline_source_gate.yml",
        "platform_developer_contracts_hosted.yml",
        "graphics_v1_behavioral_closure_v1.yml",
        "iris_tessa_scene_memory_v1.yml",
        "single_m_caa_canonical_gate.yml",
        "vf23_production_policy_e2e_bank.yml",
        "platform_architecture_map.yml",
    )
    marker = "github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository"
    for name in guarded:
        content = _source(name)
        assert marker in content, f"Same-repository PR gate missing: {name}"
        assert "runs-on: ubuntu-" in content, name


def test_full_admission_counts_dispatch_but_never_skipped_green():
    content = _source("ci_pr_full_admission_v1.yml")
    assert "head_sha: head.sha" in content
    assert "run.head_branch !== head.ref" in content
    assert "run.event === 'pull_request'" in content
    assert "run.event === 'workflow_dispatch'" in content
    assert "run.pull_requests?.some(p => p.number === pull_number)" in content
    assert "github.rest.actions.listJobsForWorkflowRun" in content
    assert "job.conclusion === 'success'" in content
    assert "executedSuccessJobs > 0" in content
    assert "CI_PR_HEAD_DRIFT_DURING_ADMISSION" in content


def test_universal_full_courts_keep_change_scoped_automatic_triggers():
    # Explicit dispatch can still run all 26 courts on the exact PR branch.
    for name in ("iris_tessa_scene_memory_v1.yml", "platform_architecture_map.yml"):
        content = _source(name)
        assert "  workflow_dispatch:" in content, name
        assert "    paths:\n" in content, name
        assert f".github/workflows/{name}" in content, name

def test_fast_courts_can_be_dispatched_on_exact_pr_head():
    # Path-limited auto checks cannot otherwise satisfy the 26-court review
    # when an unrelated PR needs an explicit, SHA-exact full admission.
    for name in POLICY["pr_policy"]["fast_on_synchronize"]:
        source = _source(name)
        # Must be a child of top-level on:, not nested under concurrency/jobs.
        trigger = re.search(
            r"(?ms)^on:\n(.*?)(?=^(?:permissions|concurrency|jobs):|\Z)",
            source,
        )
        assert trigger is not None, name
        assert re.search(r"(?m)^  workflow_dispatch:\s*$", trigger.group(1)), name

def test_private_budget_cuts_noop_workflow_run_followups():
    # PR checks should not spawn platform/truth activation jobs that only
    # have authority to act on main. Manual dispatch remains available.
    for name in ("platform_cohort_operator.yml", "truth_calibration_measurement_retirement.yml"):
        source = _source(name)
        assert "github.event.workflow_run.head_branch == 'main'" in source
        assert "github.event.workflow_run.conclusion == 'success'" in source
        assert "github.event_name == 'workflow_dispatch'" in source


def test_pages_publish_waits_until_public_artifacts_are_deliberately_enabled():
    # GitHub Free Pages cannot publish this private source repository.
    source = _source("busted_public_site_publish_from_main.yml")
    assert "github.event.repository.private == false" in source
