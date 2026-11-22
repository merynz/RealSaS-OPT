#!/usr/bin/env python3
"""Bounded automatic GC for re-creatable GitHub Actions cache/CI reports only.

Never delete datasets, source archives, corpus evidence, teacher truth, model
weights, checkpoints, releases, or unknown artifact names. A source archive
requires independent, exact SHA-256-attested offsite backup and a separate
operator-approved one-shot allowlist, not this recurring job.
"""
from __future__ import annotations

import collections
import datetime as dt
import json
import os
import urllib.error
import urllib.request

REPO = "merynz/RealSaS-OPT"
DISPOSABLE_NAMES = frozenset({
    "generic-strength-tests-log",
    "compiler-regressions-junit",
    "single-m-caa-main-evidence",
})
ARTIFACT_KEEP_LATEST = 2
ARTIFACT_MIN_AGE_DAYS = 2
ARTIFACT_MAX_DELETIONS = 350
CACHE_PREFIX = "setup-python-"
CACHE_KEEP_LATEST = 10
CACHE_MIN_AGE_HOURS = 12
CACHE_TARGET_BYTES = 3 * 1024**3
CACHE_MAX_DELETIONS = 80


def api(method: str, path: str, token: str) -> dict:
    req = urllib.request.Request(
        "https://api.github.com/repos/" + REPO + path,
        headers={
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "BUSTED-Actions-DurableGC-v1",
        },
        method=method,
    )
    with urllib.request.urlopen(req, timeout=45) as response:
        return json.load(response) if response.status != 204 else {}


def inventory(path: str, key: str, token: str, max_pages: int = 150) -> list[dict]:
    entries: list[dict] = []
    for page in range(1, max_pages + 1):
        sep = "&" if "?" in path else "?"
        doc = api("GET", f"{path}{sep}per_page=100&page={page}", token)
        rows = doc.get(key, [])
        entries.extend(rows)
        if len(rows) < 100:
            return entries
    raise RuntimeError("STORAGE_GC_INVENTORY_TRUNCATED_FAIL_CLOSED")


def age_hours(value: str) -> float:
    stamp = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    return (dt.datetime.now(dt.timezone.utc) - stamp).total_seconds() / 3600


def main() -> None:
    if (os.environ.get("GITHUB_REPOSITORY") != REPO
        or os.environ.get("GITHUB_REF") != "refs/heads/main"
        or os.environ.get("GITHUB_EVENT_NAME") not in {"schedule", "workflow_dispatch"}):
        raise RuntimeError("STORAGE_GC_SCOPE_GUARD")
    token = os.environ["GH_TOKEN"]
    apply = os.environ.get("BUSTED_GC_APPLY", "").lower() == "true"

    artifacts = inventory("/actions/artifacts", "artifacts", token)
    names: dict[str, list[dict]] = collections.defaultdict(list)
    for artifact in artifacts:
        if artifact.get("name") in DISPOSABLE_NAMES:
            names[artifact["name"]].append(artifact)
    candidates: list[dict] = []
    for name, group in names.items():
        group.sort(key=lambda x: x["created_at"], reverse=True)
        for artifact in group[ARTIFACT_KEEP_LATEST:]:
            if not artifact.get("expired", False) and age_hours(artifact["created_at"]) >= ARTIFACT_MIN_AGE_DAYS * 24:
                candidates.append(artifact)
    candidates.sort(key=lambda x: x["created_at"])
    selected = candidates[:ARTIFACT_MAX_DELETIONS]

    # Cache is separate from Actions artifact storage. pip wheels can be rebuilt.
    caches = inventory("/actions/caches", "actions_caches", token, max_pages=20)
    cache_total = sum(c.get("size_in_bytes", 0) for c in caches)
    pip_caches = sorted(
        (c for c in caches if c.get("key", "").startswith(CACHE_PREFIX)),
        key=lambda c: c.get("last_accessed_at") or c.get("created_at") or "",
        reverse=True,
    )
    cache_candidates = [
        c for c in pip_caches[CACHE_KEEP_LATEST:]
        if age_hours(c.get("last_accessed_at") or c["created_at"]) >= CACHE_MIN_AGE_HOURS
    ]
    cache_selected = []
    predicted = cache_total
    for item in reversed(cache_candidates):
        if predicted <= CACHE_TARGET_BYTES or len(cache_selected) >= CACHE_MAX_DELETIONS:
            break
        cache_selected.append(item)
        predicted -= item.get("size_in_bytes", 0)

    print("BUSTED_GC_PLAN", json.dumps({
        "apply": apply,
        "inventory_artifact_count": len(artifacts),
        "exact_disposable_names": sorted(DISPOSABLE_NAMES),
        "selected_artifacts": len(selected),
        "selected_artifact_mib": round(sum(x.get("size_in_bytes", 0) for x in selected) / 1048576, 2),
        "cache_count": len(caches),
        "cache_mib_before": round(cache_total / 1048576, 2),
        "selected_pip_caches": len(cache_selected),
        "projected_cache_mib": round(predicted / 1048576, 2),
    }, sort_keys=True))
    if not apply:
        print("BUSTED_GC_DRY_RUN_NO_DELETION")
        return

    results = {"deleted_artifacts": 0, "artifact_bytes": 0, "deleted_caches": 0, "cache_bytes": 0}
    for item in selected:
        if item["name"] not in DISPOSABLE_NAMES:
            raise RuntimeError("STORAGE_GC_UNEXPECTED_ARTIFACT")
        api("DELETE", f"/actions/artifacts/{item['id']}", token)
        results["deleted_artifacts"] += 1
        results["artifact_bytes"] += item.get("size_in_bytes", 0)
    for item in cache_selected:
        if not item["key"].startswith(CACHE_PREFIX):
            raise RuntimeError("STORAGE_GC_UNEXPECTED_CACHE")
        api("DELETE", f"/actions/caches/{item['id']}", token)
        results["deleted_caches"] += 1
        results["cache_bytes"] += item.get("size_in_bytes", 0)
    print("BUSTED_GC_RESULTS", json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
