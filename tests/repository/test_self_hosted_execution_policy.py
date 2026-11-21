"""Mixed execution policy for hosted CPU CI and explicit self-hosted witnesses."""
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
# Most host-independent CI follows the moving GitHub-hosted alias. A narrow
# allowlist exists for workflows whose reproducibility depends on an explicit
# hosted image after a proven runner-image regression. Expanding this set is a
# governance change, not an arbitrary workflow-local choice.
EXPLICIT_HOSTED_RUNNER_PINS = {
    "ubuntu-24.04",
}
HOSTED_FIRST = {
    "current_mainline_self_hosted_ci.yml",
    "model_mainline_source_gate.yml",
    "live_authority_map.yml",
    "completion_audit_contract.yml",
    "architecture_freeze_source_gate.yml",
    "iris_v2_source_contract.yml",
    "living_compile_v4.yml",
    "platform_go_contract_v1.yml",
    "platform_developer_contracts_hosted.yml",
    "platform_throughput_hydration_contract.yml",
    'appearance_pixel_center_behavioral_v1.yml',
    'appearance_source_contract.yml',
    'arachne_codec_v2_source_contract.yml',
    'arachne_shipping_boundary.yml',
    'architecture_v3_svg.yml',
    'architecture_v4_contract.yml',
    'candidate_stack_v1.yml',
    'complete_e2e_source_contract.yml',
    'current_runtime_self_hosted_ci.yml',
    'export_runtime_source_contract.yml',
    'geppetto_r6_teacher_projection_v1.yml',
    'geppetto_v2_source_contract.yml',
    'motion_deformation_behavioral_v1.yml',
    'motion_source_contract.yml',
    'mwb2_directional_behavioral_v1.yml',
    'mwb2_source_contract.yml',
    'native_runtime_source_gate.yml',
    'proof_engine_source_contract.yml',
    'proof_service_promotion_gate.yml',
    'quaternius_motion_external_gate.yml',
    'repair_child_attempt_gate.yml',
    'runtime_deploy_bake_promotion_gate.yml',
    'single_family_data_contract_v1.yml',
    'skin_field_codec_shipping_capacity.yml',
    'tessa_knight_static_survivor_replay_v1.yml',
    'v2_witness_orchestration_subject_free_dry_run.yml',
}


def _runner_values(text: str) -> list[str]:
    return [
        value.strip()
        for value in re.findall(r"^\s*runs-on:\s*(.+)$", text, re.MULTILINE)
    ]


def _is_explicit_self_hosted(value: str) -> bool:
    return value.startswith("[") and value.endswith("]") and "self-hosted" in value


def _is_approved_hosted_runner(value: str) -> bool:
    return value == "ubuntu-latest" or value in EXPLICIT_HOSTED_RUNNER_PINS


def test_workflow_runner_kinds_are_explicit():
    checked = 0
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        for value in _runner_values(text):
            checked += 1
            assert _is_approved_hosted_runner(value) or _is_explicit_self_hosted(value), (
                f"Implicit or unsupported runner expression: {path.name}: {value}"
            )
    assert checked > 0


def test_explicit_hosted_runner_pins_are_deliberate_and_used():
    observed = {
        value
        for path in (ROOT / ".github/workflows").glob("*.yml")
        for value in _runner_values(path.read_text(encoding="utf-8"))
    }
    assert EXPLICIT_HOSTED_RUNNER_PINS
    assert EXPLICIT_HOSTED_RUNNER_PINS <= observed
    assert all(re.fullmatch(r"ubuntu-\d{2}\.\d{2}", value) for value in EXPLICIT_HOSTED_RUNNER_PINS)


PRIVATE_READY_HOSTED = {
    "current_mainline_self_hosted_ci.yml",
    "model_mainline_source_gate.yml",
    "platform_go_contract_v1.yml",
    "platform_developer_contracts_hosted.yml",
    "architecture_v4_contract.yml",
    "proof_service_promotion_gate.yml",
}


def test_host_independent_workflows_preserve_public_or_private_policy():
    for name in sorted(HOSTED_FIRST):
        path = ROOT / ".github/workflows" / name
        text = path.read_text(encoding="utf-8")
        values = _runner_values(text)
        assert values, name
        assert all(value == "ubuntu-latest" for value in values), name
        if name in PRIVATE_READY_HOSTED:
            assert "github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository" in text, name
        else:
            assert "github.event.repository.private == false" in text, name


def test_automatic_self_hosted_pr_checks_reject_public_fork_code():
    """Every automatic PR workflow reaching a physical runner must reject fork code.

    Report the complete debt set in one failure so migrations are fixed as one wave
    instead of discovering one historical workflow per CI run.
    """
    missing = []
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        text = path.read_text(encoding="utf-8")
        if not re.search(r"^  pull_request:", text, re.MULTILINE):
            continue
        if not any(_is_explicit_self_hosted(value) for value in _runner_values(text)):
            continue
        if "github.event.pull_request.head.repo.full_name == github.repository" not in text:
            missing.append(path.name)
    assert not missing, "Self-hosted PR workflows lacking same-repository firewall: " + ", ".join(missing)


def test_automatic_pr_checks_cancel_superseded_heads():
    # Report every violation in one run. This remains fail-closed: no known
    # workflow may evade the test because a different file failed first.
    missing = []
    invalid = []
    for path in (ROOT / ".github/workflows").glob("*.yml"):
        text = path.read_text(encoding="utf-8")
        if not re.search(r"^  pull_request:", text, re.MULTILINE):
            continue
        if not re.search(r"^concurrency:", text, re.MULTILINE):
            missing.append(path.name)
        value = re.search(r"^  cancel-in-progress: (.+)$", text, re.MULTILINE)
        if not value or value.group(1) not in (
            "true", "${{ github.event_name == 'pull_request' }}"
        ):
            invalid.append(path.name)
    assert not missing and not invalid, (
        "Automatic PR concurrency violations: missing concurrency="
        + ", ".join(sorted(missing))
        + "; unsafe/missing cancellation="
        + ", ".join(sorted(invalid))
    )


def test_frozen_r6_training_replays_are_explicit():
    paths = list((ROOT / ".github/workflows").glob("r6_oracle_substrate_*.yml"))
    assert len(paths) == 4
    for path in paths:
        text = path.read_text(encoding="utf-8")
        assert "  workflow_dispatch:" in text, path.name
        assert not re.search(r"^  (pull_request|push):", text, re.MULTILINE), path.name


def test_deployment_signal_is_manual_and_hosted_ci_is_separate():
    """Successful hosted contracts cannot masquerade as a physical deployment."""
    physical = (ROOT / ".github/workflows/platform_developer_deploy.yml").read_text()
    events = physical.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
    assert "  workflow_dispatch:" in events
    assert "  pull_request:" not in events and "  push:" not in events
    assert "name: platform-developer-deployment" in physical
    assert "cancel-in-progress: false" in physical
    assert "  developer-host:\n" not in physical
    job = physical.split("  developer-host-manual:", 1)[1]
    assert "if: github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'" in job
    assert "runs-on: [self-hosted, linux, x64, realsas]" in job
    assert 'test "$(git ls-remote origin refs/heads/main | cut -f1)" = "$GITHUB_SHA"' in job

    hosted = (ROOT / ".github/workflows/platform_developer_contracts_hosted.yml").read_text()
    assert "name: platform-developer-contracts-hosted" in hosted
    assert "  pull_request:" in hosted and "  push:" in hosted
    assert "runs-on: ubuntu-latest" in hosted
    assert "self-hosted" not in hosted
    assert "github.event_name != 'pull_request' || github.event.pull_request.head.repo.full_name == github.repository" in hosted


def test_subject_free_v2_orchestration_replays_on_hosted_cpu():
    """Synthetic Stage01-08 fixture has no physical WSL or private source input."""
    text = (ROOT / ".github/workflows/v2_witness_orchestration_subject_free_dry_run.yml").read_text()
    assert "  pull_request:" in text and "  push:" in text
    assert "github.event.repository.private == false" in text
    assert "runs-on: ubuntu-latest" in text
    assert "self-hosted" not in text
    assert "python -m compiler.realsas_compiler_services.orchestrator.mainline execute" in text
    assert "--target 08_NORMALIZATION_DOMAIN_QUALIFIED" in text


def test_native_teacher_physical_witness_is_explicit_main_only():
    """A truth-foundry PR changes source contracts on hosted CI, not a WSL service."""
    text = (ROOT / ".github/workflows/truth_teacher_source.yml").read_text()
    events = text.split("\non:\n", 1)[1].split("\npermissions:", 1)[0]
    assert "  workflow_dispatch:" in events
    assert "  pull_request:" not in events and "  push:" not in events
    assert "if: github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'" in text
    assert "runs-on: [self-hosted, linux, x64, realsas]" in text


def test_historical_family_selector_preserves_frozen_checkout_boundary():
    text = (ROOT / ".github/workflows/post_freeze_family_selector_v1.yml").read_text()
    assert "  workflow_dispatch:" in text
    assert "ref: ${{ inputs.frozen_ref }}" in text
    assert not re.search(r"^  (pull_request|push):", text, re.MULTILINE)


def test_authored_oracle_research_is_explicit_and_canonical_main_only():
    text = (ROOT / ".github/workflows/authored_visual_oracle_v1.yml").read_text()
    events = text.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
    assert re.findall(r"^  (\w+):", events, re.MULTILINE) == ["workflow_dispatch"]
    assert "github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main'" in text
    assert "ref: ${{ github.sha }}" in text
    assert "EXPECTED_SHA: ${{ github.sha }}" in text
    assert "github.event.workflow_run" not in text
    assert "cancel-in-progress: false" in text


def test_truth_calibration_readback_decision_is_auditable_and_fail_closed():
    text = (ROOT / ".github/workflows/truth_calibration_readback.yml").read_text()
    assert "decision: ${{ steps.select.outputs.decision }}" in text
    assert "reason: ${{ steps.select.outputs.reason }}" in text
    assert "decision, reason = 'NOOP', 'request_not_changed'" in text
    assert "decision_receipt:" in text
    assert "if: needs.select.outputs.decision == 'RUN'" in text
    assert "finalize:" in text
    assert "if: always()" in text
    assert "READBACK_SELECTOR_INVALID_DECISION" in text
    assert "READBACK_EXPECTED_RUN_NOT_SUCCESS" in text
    assert "READBACK_EXPECTED_NOOP_NOT_SKIPPED" in text


def test_truth_calibration_platform_decision_is_auditable_and_fail_closed():
    text = (ROOT / ".github/workflows/truth_calibration_platform.yml").read_text()
    assert "decision: ${{ steps.resolve.outputs.decision }}" in text
    assert "reason: ${{ steps.resolve.outputs.reason }}" in text
    assert "decision, reason = 'NOOP', 'operator_request_not_changed'" in text
    assert "decision_receipt:" in text
    assert "if: needs.activation.outputs.decision == 'RUN'" in text
    assert "finalize:" in text
    assert "CALIBRATION_SELECTOR_INVALID_DECISION" in text
    assert "CALIBRATION_EXPECTED_RUN_NOT_SUCCESS" in text
    assert "CALIBRATION_EXPECTED_NOOP_NOT_SKIPPED" in text
