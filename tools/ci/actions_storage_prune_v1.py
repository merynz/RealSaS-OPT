#!/usr/bin/env python3
"""Delete ONLY old repeated disposable CAA CI report bundles.

Never touches data/source/corpus/teacher/model/checkpoints/releases, even if
duplicate-looking. Idempotent, bounded, auditable. A private same-repo PR is
needed to authorize the one-shot job; not a scheduled production workflow.
"""
from __future__ import annotations
import collections
import datetime as dt
import json
import os
import urllib.error
import urllib.request

REPO = "merynz/RealSaS-OPT"
PR_NUMBER = 664
ALLOWED_NAMES = frozenset({"single-m-caa-main-evidence"})
KEEP_NEWEST_PER_NAME = 5
MIN_AGE_DAYS = 1.0
MAX_DELETIONS_PER_RUN = 400

def api(method: str, path: str, token: str, data=None):
    request = urllib.request.Request(
        "https://api.github.com/repos/" + REPO + path,
        data=json.dumps(data).encode() if data is not None else None,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "BUSTED-Artifact-Selective-Prune-v1"
        }, method=method,
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        return json.load(response) if response.status != 204 else {}

def main():
    if os.environ.get("GITHUB_REPOSITORY") != REPO or os.environ.get("GITHUB_EVENT_NAME") != "pull_request":
        raise RuntimeError("STORAGE_PRUNE_WRONG_REPOSITORY_OR_EVENT")
    event = json.load(open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8"))
    pr = event.get("pull_request", {})
    if (pr.get("number") != PR_NUMBER
        or pr.get("head",{}).get("repo",{}).get("full_name") != REPO
        or pr.get("base",{}).get("repo",{}).get("full_name") != REPO
        or pr.get("head",{}).get("ref") != "ops/actions-storage-housekeeping-20261122"):
        raise RuntimeError("STORAGE_PRUNE_SCOPE_GUARD")
    token=os.environ["GH_TOKEN"]
    artifacts=[]
    for page in range(1,101):
        record=api("GET",f"/actions/artifacts?per_page=100&page={page}",token)
        part=record.get("artifacts",[])
        artifacts.extend(part)
        if len(part)<100: break
    by_name=collections.defaultdict(list)
    for a in artifacts:
        if a.get("name") in ALLOWED_NAMES:
            by_name[a["name"]].append(a)
    now=dt.datetime.now(dt.timezone.utc)
    candidates=[]
    for name, group in by_name.items():
        group.sort(key=lambda a:a["created_at"], reverse=True)
        for a in group[KEEP_NEWEST_PER_NAME:]:
            age=(now-dt.datetime.fromisoformat(a["created_at"].replace("Z","+00:00"))).total_seconds()/86400
            if not a.get("expired",False) and age>=MIN_AGE_DAYS:
                candidates.append(a)
    candidates.sort(key=lambda a:a["created_at"])
    print("BUSTED_STORAGE_PRUNE_ELIGIBLE",len(candidates))
    print("PRESERVED_ARTIFACTS",len(artifacts)-len(candidates))
    print("ELIGIBLE_MiB",round(sum(x["size_in_bytes"] for x in candidates)/1048576,2))
    removed=0
    freed=0
    errors=[]
    for a in candidates[:MAX_DELETIONS_PER_RUN]:
        try:
            api("DELETE",f"/actions/artifacts/{a['id']}",token)
            removed+=1
            freed+=a.get("size_in_bytes",0)
            print("DELETED_DISPOSABLE_ARTIFACT",a["id"],a["name"],a["size_in_bytes"])
        except urllib.error.HTTPError as err:
            errors.append((a["id"],err.code))
            print("DELETE_FAILED",a["id"],err.code)
            if err.code in (401,403,429): break
    print("BUSTED_STORAGE_PRUNE_RESULTS",json.dumps({
        "examined_artifacts":len(artifacts),
        "only_allowed_artifact_names":sorted(ALLOWED_NAMES),
        "eligible":len(candidates),
        "removed":removed,
        "freed_mebibytes":round(freed/1048576,2),
        "remaining_candidates":len(candidates)-removed,
        "errors":errors[:10],
        "protected_newest_per_name":KEEP_NEWEST_PER_NAME
    },sort_keys=True))
    if errors:
        raise RuntimeError("STORAGE_PRUNE_PARTIAL_ERROR")

if __name__=="__main__":
    main()
