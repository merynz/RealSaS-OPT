"""Deterministic projection of the named public regression jobs onto a private VM.

The public workflow sources remain the sole test-command owners. Only reviewed
execution-envelope changes are allowed; a change in their bodies requires the
generated section to be refreshed and independently reviewed.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
POLICY = "canonical/CI_EXECUTION_AUTHORITY_V1.json"
PUBLIC = "github.event.repository.private == false"
SITE = PUBLIC + " || (github.event_name == 'workflow_dispatch' && github.ref == 'refs/heads/main')"
CHECKOUT = "      - uses: actions/checkout@v4\n"
PINNED_CHECKOUT = (
    CHECKOUT + "        with:\n"
    "          ref: $" + "{{ github.sha }}\n"
    "          persist-credentials: false\n"
    "      - name: Verify exact private CI checkout\n"
    "        working-directory: .\n"
    '        run: test "$(git rev-parse HEAD)" = "$GITHUB_SHA"\n'
)


def job_blocks(source: str) -> dict[str, str]:
    if source.count("\njobs:\n") != 1:
        raise ValueError("PRIVATE_COURT_JOB_ROOT_INVALID")
    body = source.split("\njobs:\n", 1)[1]
    matches = list(re.finditer(r"(?m)^  ([A-Za-z0-9_-]+):[ \t]*\n", body))
    result = {}
    for i, match in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(body)
        key = match.group(1)
        if key in result:
            raise ValueError("PRIVATE_COURT_DUPLICATE_JOB")
        result[key] = body[match.end():end].rstrip() + "\n"
    return result


def groups(policy: dict) -> list[tuple[str, list[str]]]:
    pr = policy["pr_policy"]
    names = pr["fast_on_synchronize"] + pr["full_on_open_reopen_ready_or_explicit_dispatch"]
    selected = pr["private_ci"]["job_groups"]
    if len(names) != 26 or len(set(names)) != 26 or set(names) != set(selected):
        raise ValueError("PRIVATE_COURT_GROUP_DRIFT")
    if any(not ids or len(set(ids)) != len(ids) for ids in selected.values()):
        raise ValueError("PRIVATE_COURT_JOB_IDS_INVALID")
    return [(name, selected[name]) for name in names]


def job_name(index: int, job: str) -> str:
    return f"private-{index + 1:02d}-{job}"


def render_job(source: str, workflow: str, job: str, index: int, guard: str) -> str:
    original = job_blocks(source)[job]
    if re.search(r"(?m)^    (needs|strategy|permissions|outputs|container):", original):
        raise ValueError("PRIVATE_COURT_UNSUPPORTED_JOB_ENVELOPE:" + workflow)
    condition = re.search(r"(?m)^    if: (.+)$", original)
    if not condition or condition.group(1) not in (
        PUBLIC, "github.event_name == 'pull_request' && " + PUBLIC, SITE,
    ):
        raise ValueError("PRIVATE_COURT_PUBLIC_GUARD_DRIFT:" + workflow)
    body = re.sub(r"(?m)^    (if|name): .+\n", "", original)
    body, count = re.subn(r"(?m)^    runs-on: (ubuntu-latest|ubuntu-24\.04)\n", "", body)
    if count != 1 or re.search(r"(?m)^    runs-on:", body):
        raise ValueError("PRIVATE_COURT_PUBLIC_RUNNER_DRIFT:" + workflow)
    if not re.search(r"(?m)^    timeout-minutes:", body):
        body = "    timeout-minutes: 20\n" + body
    if body.count(CHECKOUT) != 1 or CHECKOUT + "        with:" in body:
        raise ValueError("PRIVATE_COURT_CHECKOUT_ENVELOPE_DRIFT:" + workflow)
    body = body.replace(CHECKOUT, PINNED_CHECKOUT)
    body = body.replace("execution_lane=github_hosted_public_standard",
                        "execution_lane=isolated_private_ci")
    if re.search(r"secrets\.|github\.token|persist-credentials:\s*true", body):
        raise ValueError("PRIVATE_COURT_CREDENTIAL_BOUNDARY:" + workflow)
    key = job_name(index, job)
    return (
        f"  {key}:\n    name: {key}\n    if: {guard}\n"
        "    needs: private-preflight\n    permissions:\n      contents: read\n"
        "    runs-on: [realsas-private-ci]\n" + body
    )


def generated(root: Path, policy: dict) -> str:
    private = policy["pr_policy"]["private_ci"]
    if private["runner_label"] != "realsas-private-ci":
        raise ValueError("PRIVATE_COURT_RUNNER_LABEL_DRIFT")
    return "\n".join(
        render_job((root / ".github/workflows" / workflow).read_text(encoding="utf-8"),
                   workflow, job, index, private["guard"])
        for index, (workflow, jobs) in enumerate(groups(policy))
        for job in jobs
    )


def verify_or_write(root: Path, *, write: bool = False) -> None:
    policy = json.loads((root / POLICY).read_text(encoding="utf-8"))
    private = policy["pr_policy"]["private_ci"]
    path = root / ".github/workflows" / private["workflow"]
    marker = private["generated_section_marker"] + "\n"
    content = path.read_text(encoding="utf-8")
    if content.count(marker) != 1:
        raise ValueError("PRIVATE_COURT_GENERATED_MARKER_DRIFT")
    expected = content.split(marker, 1)[0] + marker + generated(root, policy)
    if write:
        path.write_text(expected, encoding="utf-8")
    elif content != expected:
        raise ValueError("PRIVATE_COURT_GENERATED_BODY_DRIFT")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--write", action="store_true")
    args = parser.parse_args()
    verify_or_write(ROOT, write=args.write)
    print("PRIVATE_COURT_GENERATION_PASS")
