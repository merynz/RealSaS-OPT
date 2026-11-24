# RealSaS CI / execution authority (v1)

**Normative machine contract:** `canonical/CI_EXECUTION_AUTHORITY_V1.json`  
**Enforcement:** `tests/repository/test_ci_execution_authority_v1.py` plus `tests/repository/test_self_hosted_execution_policy.py`.

This is not a replacement for the Go Platform, an independent science admission rule, or a new runner arrangement. It reconciles the existing hosted-first, local-Witness and bounded-GC decisions from #65 and #378.

## Execution ownership

- **Code and synthetic CPU PR CI:** GitHub-hosted Linux while public; private mode uses an explicit reviewed exact-head batch on a separate isolated `realsas-private-ci` runner. Its success certifies only tests on an exact SHA.
- **Physical WSL / GTX / deployment:** explicit, main-SHA-bound `workflow_dispatch` and selected local/native witness. Never treat hosted contract PASS as physical deployment.
- **Large learned research:** notebook/Colab, then exact content-hash, source-lineage and receipt verification through Go Platform. Keep GitHub Actions out of scientific state ownership.
- **Durable workflow, artifacts and product:** Go control plane, EngineRelease, Attempt, ProductRevision and CAS, not git branches or Actions history.

## PR load budget

For RSS.vNext's current 26 named checks, preserve ten fast automatic checks on `synchronize`, and run sixteen full courts on PR open/reopen/ready transition or explicit dispatch. The full court is **not removed**. After a new commit on an already-ready PR, the full court's former successes are stale. Re-dispatch the full workflows on the PR branch (or move Draft → Ready to rerun) and use the `ci_pr_full_admission_v1.yml` manual admission check on the exact latest SHA.

Do not interpret a PR-wide old green status as evidence for a new head. A branch may not merge under this operating policy without the full latest-head admission report. Repo ruleset protection, if desired, requires an administrator to configure required status checks: the source-code test alone cannot install GitHub branch protection.

Do not add broad PR synchronization triggers or new automatic checks without amending the named execution-budget policy and test together. Avoid a commit storm: batch logical changes, run narrow tests locally, then push reviewed units.

## Queue incident: 12 November 2026

543 GitHub Actions **workflow runs**, not 543 runnable jobs, remained `queued` from 21 historical PR #448 commits in a thirty-minute interval on 11 November. Every sampled stale run had **0 jobs**. Latest PR #448 SHA `75a3e4d` had 26 successful checks; the zero-job cleanup attempt failed with HTTP 403 `Could not delete the workflow run`. No evidence yet implicates WSL runner availability. Do not restart the runner as a supposed fix for zero-job records.

`ci_queue_sentinel_v1.yml` is a read-only, hosted monitor that detects stale queued records. If the GitHub scheduler refuses cancellation/force-cancellation/deletion, report the exact API responses and open a **GitHub Support** ticket. Do not bulk-delete Actions history, delete unrelated PR runs or repeat hundreds of failing API requests. The repo's GITHUB_TOKEN cannot override a GitHub service error. The failed `rss_vnext_pr448_queue_drain.yml` auto-cleanup workflow was deliberately removed; it is not a repair mechanism and must not reappear. A clean queue requires GitHub to clear these orphan records or a verified supported operation; do not report success until an API recount returns zero.

## GC is a different operation

Local persistent cache GC lives in `tools/platform_cache_gc.py`, enforced by `tests/repository/test_platform_cache_gc.py`. Entries follow temporary/incomplete → age expiry → LRU watermark; preserve active locks, atomic installed environments, disk safety floor, immutable artifact identity and verified hydration. **Never** apply local cache GC to GitHub Actions records or delete CAS authority based on an Actions status.

## Operator checklist

1. Check PR current SHA, queue counts by workflow, statuses and representative job counts.
2. Separate GitHub scheduling anomalies from real queued **jobs** waiting on `[self-hosted, linux, x64, realsas]`.
3. If there are actual self-hosted jobs, inspect online/idle labels, systemd user service, host RAM/swap, disk and OOM logs before a controlled restart.
4. For abnormal zero-job records, use read-only sentinel and GitHub Support escalation; retain current-head checks.
5. Before any merge, obtain fresh full-court PASS receipts and exact-head admission; never treat previous head/legacy experiments as authorization.


### Explicit full court request
An intentional diff to `canonical/CI_EXACT_HEAD_COURT_REQUEST_V1.json` selects all 26 governed PR checks even when their normal path filters would exclude unrelated source changes. Fast and full event types remain unchanged. Use a single reviewed batch, then reopen or mark ready to run the full court. The request is intent only; exact latest-head successful executions and the independent admission workflow remain mandatory. It does not authorize a physical runner, deployment, or private hosted budget consumption.

## Private exact-head lane (2026-11-25)

The same 26 named court groups run as 27 actual test jobs in the existing `ci_pr_full_admission_v1.yml` manual workflow. The generated job section is a deterministic projection of the original public CI job bodies (`python3 tools/ci/private_court_jobs_v1.py --check`; use `--write` only after reviewing source changes). The original PR event types and public checks remain intact. Governed automatic private test jobs skip; the private batch never includes site publishing or physical foundation provisioning. Other historical/operational workflows require separate budget review; the lane is not a repository-wide billing cap.

**Runner setup:** use a dedicated disposable Ubuntu 24.04 VM with Docker (Go's PostgreSQL service), Git, Python 3, compiler/native build support and working Actions tool cache. No host/deployment/teacher/CAS mounts, personal credential stores or production secrets. Register the runner for this private repository with `--no-default-labels --labels realsas-private-ci`. Do not use the existing `[self-hosted, linux, x64, realsas]` runner. Keep the disposable runner offline except for an explicitly reviewed batch. Do not attach it to public repositories; remove and destroy the candidate VM after the batch, before independent verification. Never expose registration tokens in chat or logs.

**Batch:** on the reviewed same-repo ready PR branch, manually dispatch `CI PR full-court exact-head admission` with `pr_number` and full `private_ci_head` (leave `private_ci_run_id` blank). Preflight checks same-repo ready PR, private visibility, owner dispatch, exact branch/SHA and current-main ancestry. Every job checks out exact SHA with credentials not persisted, and depends on successful preflight. The dedicated label has no generic default labels. No automatic PR or push trigger reaches this workflow.

**Independent acceptance:** after candidate VM destruction, use a clean verifier VM with the same isolated label; dispatch the workflow **on main** with `pr_number` and `private_ci_run_id`, leave `private_ci_head` blank. The main verifier checks the latest exact-head dispatch, current PR/base, owner, run attempt, all 26 groups, all 27 job successes, checkout witness, dedicated runner labels and preflight. The skipped public/private verifier jobs on a candidate batch are never counted as evidence. No product or scientific admission. The operator must still verify the independent result before merge. For the initial migration, the current main has public-only admission; do not merge this policy branch by treating its own preflight or batch as independent main admission. Bootstrap needs an explicit reviewed policy transition after actual tests; no silent bypass.
