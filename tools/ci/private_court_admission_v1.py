"""Read-only GitHub evidence court for a reviewed private PR.

No workflow dispatch, status mutation, merge, or product/scientific admission.
The private batch runs the candidate source. The independent verifier must run
from trusted canonical main on a clean verification VM, not the candidate VM.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from urllib.parse import quote, urlencode
from urllib.request import Request, urlopen

if __package__:
    from .private_court_jobs_v1 import ROOT, POLICY, groups, job_name
else:
    from private_court_jobs_v1 import ROOT, POLICY, groups, job_name

WORKFLOW = ".github/workflows/ci_pr_full_admission_v1.yml"
LABEL = "realsas-private-ci"


def require(condition, reason):
    if not condition:
        raise RuntimeError("PRIVATE_COURT_" + reason)


def sha_valid(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def positive_int(value):
    require(not isinstance(value, bool) and re.fullmatch(r"[1-9][0-9]*", str(value)) is not None,
            "POSITIVE_ID_REQUIRED")
    return int(value)


class GitHubReadOnly:
    def __init__(self, repo, token):
        require(isinstance(repo, str) and re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo),
                "REPOSITORY_INVALID")
        require(bool(token), "READ_TOKEN_REQUIRED")
        self.root = "https://api.github.com/repos/" + repo
        self.token = token

    def get(self, path="", **params):
        require(path == "" or path.startswith("/"), "API_PATH_INVALID")
        url = self.root + path + ("?" + urlencode(params) if params else "")
        request = Request(url, method="GET", headers={
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer " + self.token,
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "RealSaS-private-court-read-only-v1",
        })
        with urlopen(request, timeout=45) as response:
            return json.load(response)

    def pages(self, path, field, **params):
        rows = []
        for page in range(1, 21):
            doc = self.get(path, per_page=100, page=page, **params)
            part = doc[field]
            require(isinstance(part, list), "API_LIST_INVALID")
            rows.extend(part)
            if len(part) < 100:
                require(doc.get("total_count", len(rows)) <= len(rows), "API_LIST_TRUNCATED")
                return rows
        raise RuntimeError("PRIVATE_COURT_API_PAGE_LIMIT")


def snapshot(api, repo, pr_number):
    repository = api.get()
    require(repository.get("private") is True and repository.get("full_name") == repo,
            "PRIVATE_REPOSITORY_REQUIRED")
    owner = repository["owner"]["login"]
    pr = api.get(f"/pulls/{positive_int(pr_number)}")
    main = api.get("/branches/main")["commit"]["sha"]
    head, base = pr["head"], pr["base"]
    require(pr.get("state") == "open" and pr.get("draft") is False and not pr.get("merged", False),
            "OPEN_READY_PR_REQUIRED")
    require(head["repo"]["full_name"] == repo and base["repo"]["full_name"] == repo
            and base["ref"] == "main" and head["ref"] != "main", "SAME_REPO_PR_REQUIRED")
    require(sha_valid(main) and sha_valid(head["sha"]) and base["sha"] == main,
            "BASE_OR_HEAD_SHA_DRIFT")
    compare = api.get("/compare/" + main + "..." + head["sha"])
    require(compare.get("behind_by") == 0
            and compare.get("merge_base_commit", {}).get("sha") == main,
            "PR_MUST_CONTAIN_CURRENT_MAIN")
    return {"repo": repo, "owner": owner, "pr": positive_int(pr_number),
            "head": head["sha"], "branch": head["ref"], "base": main}


def matching_run(run, snap):
    return (run.get("event") == "workflow_dispatch"
            and run.get("path", "").split("@", 1)[0] == WORKFLOW
            and run.get("head_sha") == snap["head"]
            and run.get("head_branch") == snap["branch"]
            and run.get("head_repository", {}).get("full_name") == snap["repo"])


def latest_run(api, snap):
    runs = api.pages("/actions/runs", "workflow_runs", event="workflow_dispatch",
                     head_sha=snap["head"], branch=snap["branch"])
    candidates = [r for r in runs if matching_run(r, snap)]
    require(bool(candidates), "NO_EXACT_HEAD_DISPATCH")
    return max(candidates, key=lambda r: positive_int(r["id"]))


def check_run(run, snap, run_id):
    require(matching_run(run, snap) and run.get("id") == positive_int(run_id),
            "EXACT_RUN_DRIFT")
    require(run.get("actor", {}).get("login") == snap["owner"]
            and run.get("triggering_actor", {}).get("login") == snap["owner"],
            "OWNER_DISPATCH_REQUIRED")
    require(run.get("display_title") == f"Private court PR {snap['pr']} @ {snap['head']}",
            "PR_RUN_NAME_DRIFT")
    require(run.get("status") == "completed" and run.get("conclusion") == "success",
            "BATCH_NOT_SUCCESS")
    positive_int(run.get("run_attempt"))


def _successful_job(job, head):
    if not isinstance(job, dict):
        return False
    return (job.get("head_sha") == head and job.get("status") == "completed"
            and job.get("conclusion") == "success" and job.get("labels") == [LABEL]
            and bool(job.get("runner_name"))
            and any(step.get("name") == "Verify exact private CI checkout"
                    and step.get("conclusion") == "success" for step in job.get("steps", [])))


def verify_jobs(policy, jobs, snap):
    by_name = {}
    for job in jobs:
        name = job.get("name")
        require(isinstance(name, str) and name not in by_name, "DUPLICATE_JOB_NAME")
        by_name[name] = job
    require(_successful_job(by_name.get("private-preflight"), snap["head"]),
            "PREFLIGHT_NOT_SUCCESS")
    preflight = by_name["private-preflight"]
    require(any(step.get("name") == "Verify reviewed PR and generated private court"
                and step.get("conclusion") == "success" for step in preflight.get("steps", [])),
            "PREFLIGHT_CONTRACT_MISSING")
    rows = []
    expected = {"private-preflight", "verify", "private-verify"}
    for index, (workflow, selected) in enumerate(groups(policy)):
        names = [job_name(index, name) for name in selected]
        expected.update(names)
        passed = all(_successful_job(by_name.get(name), snap["head"]) for name in names)
        rows.append({"workflow": workflow, "jobs": names, "passed": passed,
                     "job_ids": [by_name.get(name, {}).get("id") for name in names]})
    require(set(by_name) <= expected, "UNEXPECTED_JOB")
    # The independent public and private verification jobs must never execute
    # on the candidate branch. Their absence or explicit skip is acceptable.
    for name in ("verify", "private-verify"):
        require(name not in by_name or by_name[name].get("conclusion") == "skipped",
                "CANDIDATE_VERIFICATION_EXECUTED")
    require(len(rows) == 26 and all(row["passed"] for row in rows),
            "ALL_26_GROUPS_NOT_VERIFIED")
    return rows


def verify_batch(api, policy, snap, run_id):
    run = latest_run(api, snap)
    check_run(run, snap, run_id)
    attempt = positive_int(run["run_attempt"])
    jobs = api.pages(f"/actions/runs/{run_id}/attempts/{attempt}/jobs", "jobs")
    rows = verify_jobs(policy, jobs, snap)
    require(snapshot(api, snap["repo"], snap["pr"]) == snap, "PR_DRIFT_DURING_VERIFICATION")
    again = latest_run(api, snap)
    check_run(again, snap, run_id)
    require(again.get("run_attempt") == attempt, "RUN_ATTEMPT_DRIFT")
    return {"schema": "RealSaS.PrivateExactHeadCIAdmission.v1",
            "pr": snap["pr"], "head_sha": snap["head"], "base_sha": snap["base"],
            "run_id": positive_int(run_id), "run_attempt": attempt, "passed": 26,
            "required": 26, "rows": rows, "product_release_admission": False,
            "scientific_admission": False}


def workflow_context(snap, mode, inputs):
    require(os.environ.get("GITHUB_EVENT_NAME") == "workflow_dispatch",
            "MANUAL_EVENT_REQUIRED")
    require(os.environ.get("GITHUB_ACTOR") == snap["owner"]
            and os.environ.get("GITHUB_TRIGGERING_ACTOR") == snap["owner"],
            "OWNER_CONTEXT_REQUIRED")
    if mode == "preflight":
        require(os.environ.get("GITHUB_REF") == "refs/heads/" + snap["branch"]
                and os.environ.get("GITHUB_SHA") == snap["head"]
                and inputs.get("private_ci_head") == snap["head"]
                and not inputs.get("private_ci_run_id"), "EXACT_CANDIDATE_CONTEXT_REQUIRED")
    else:
        require(os.environ.get("GITHUB_REF") == "refs/heads/main"
                and os.environ.get("GITHUB_SHA") == snap["base"]
                and not inputs.get("private_ci_head")
                and bool(inputs.get("private_ci_run_id")), "EXACT_MAIN_CONTEXT_REQUIRED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("preflight", "verify"))
    args = parser.parse_args()
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    inputs = event["inputs"]
    repo = os.environ["GITHUB_REPOSITORY"]
    api = GitHubReadOnly(repo, os.environ["GH_TOKEN"])
    snap = snapshot(api, repo, positive_int(inputs["pr_number"]))
    workflow_context(snap, args.mode, inputs)
    policy = json.loads((ROOT / POLICY).read_text(encoding="utf-8"))
    if args.mode == "preflight":
        report = {"status": "PRIVATE_COURT_PREFLIGHT_PASS", **snap,
                  "admission_granted": False}
    else:
        report = verify_batch(api, policy, snap, positive_int(inputs["private_ci_run_id"]))
    print(json.dumps(report, sort_keys=True))
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
            stream.write("\nPrivate exact-head court evidence\n\n")
            stream.write("\x60\x60\x60json\n" + json.dumps(report, indent=2) + "\n\x60\x60\x60\n")


if __name__ == "__main__":
    main()
