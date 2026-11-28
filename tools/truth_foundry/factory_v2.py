"""Repository-owned control plane for a private, content-addressed factory workspace.
This is source preparation, not teacher or ProductPASS authority.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter

BASE_SHA = "d9ae8481a0346c1ab7fefb2c4bbec575cab7c1938821b060c794060b545f50b7"
LEGACY_CLI_SHA = "21a69b92235829e9c6846bda605fdf691bb33ce4085caeba3ae01b25439809f8"
FIELDS = tuple(f"F{i:02d}" for i in range(17))
REVIEWABLE = set(FIELDS[:-1])
STATES = {"DIAGNOSTIC", "HOLD", "MANUAL_DECISION", "COMPUTE_PENDING", "NOT_APPLICABLE_CANDIDATE"}

def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def private_file(root, rel):
    p = (root / rel).resolve()
    if not p.is_relative_to(root) or not p.is_file():
        raise ValueError("FACTORY_MISSING_OR_ESCAPED_FILE")
    return p

def verify_workspace(root):
    root = Path(root).resolve()
    base = private_file(root, "BASE_MANIFEST.json")
    if sha(base) != BASE_SHA:
        raise ValueError("FACTORY_BASE_IDENTITY_DRIFT")
    manifest = json.loads(base.read_text())
    for name, expected in manifest.items():
        if sha(private_file(root, name)) != expected:
            raise ValueError("FACTORY_BASE_BYTES_DRIFT")
    cli = private_file(root, "factory/truth_factory.py")
    if sha(cli) != LEGACY_CLI_SHA:
        raise ValueError("FACTORY_LEGACY_OPERATOR_DRIFT")
    return cli

def invoke(root, args):
    # Never use this on untrusted PR inputs or on a public hosted runner.
    # Data and mutable private workspace state are not Git source.
    root = Path(root).resolve()
    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise ValueError("FACTORY_PRIVATE_WORKSPACE_NOT_FOR_PUBLIC_CI")
    cli = verify_workspace(root)
    subprocess.run([sys.executable, str(cli), "verify"], cwd=root, check=True)
    if args == ["verify"]:
        return
    subprocess.run([sys.executable, str(cli), *args], cwd=root, check=True)

def validate_recipe(review, evidence_hashes):
    """Independent review *request* structure; never certifies semantics.
    Evidence IDs refer to private CAS objects verified by the caller.
    """
    if set(review) != REVIEWABLE:
        raise ValueError("FACTORY_RECIPE_FIELD_COVERAGE")
    for field, row in review.items():
        if row.get("state") not in STATES or not str(row.get("reason", "")).strip():
            raise ValueError("FACTORY_RECIPE_FIELD_DECISION")
        evidence = row.get("evidence_sha256")
        if not isinstance(evidence, list) or not evidence or any(
            type(h) is not str or h not in evidence_hashes for h in evidence
        ):
            raise ValueError("FACTORY_RECIPE_EVIDENCE_REQUIRED")
    return {"field_count": len(review),
            "states": dict(Counter(r["state"] for r in review.values())),
            "manual_complete": False, "teacher_admission": False}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", required=True, type=Path)
    p.add_argument("command", choices=["verify", "status", "queue", "restore",
                   "intake", "audit-native", "evidence", "submit-recipe"])
    args, rest = p.parse_known_args()
    if args.command in {"verify", "status", "queue", "restore"} and rest:
        p.error("unexpected arguments")
    invoke(args.workspace, [args.command, *rest])

if __name__ == "__main__":
    main()
