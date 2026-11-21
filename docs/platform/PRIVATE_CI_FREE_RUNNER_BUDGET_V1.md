# BUSTED — Private GitHub Free CI budget admission (2026-11-21)

## Invariants

- RealSaS-OPT remains **private**. No transfer, public mirror, or GitHub plan upgrade is part of this change.
- Canonical PR authority remains 26 workflows: 10 fast and 16 full courts; all required checks must actually execute and pass against the **same current PR head SHA**.
- Public-to-private gates are *not* silently removed. The affected hosted courts only run when repository variable `BUSTED_PRIVATE_CI_ENABLED` is exactly `true`. Default absent/false means they are **skipped**, not passed.
- A green workflow with no successful, non-skipped runner job is **not** valid admission evidence.
- `workflow_dispatch` courts may satisfy admission when run against the **PR branch at its exact current SHA**; dispatching against `main` does not satisfy a different PR head.
- The optional physical WSL/self-hosted jobs are not moved onto the user's PC. Colab GPU, durable platform state, and public-site deployment remain separate.

## Billing safety before activating private hosted CI

**Account-owner action required (not available to the code agent):**

1. Open https://github.com/settings/billing and inspect the current Actions product charges, remaining included compute and budgets.
2. Open **Budgets and alerts**, configure an Actions product spending budget and select **Stop usage when budget limit is reached** (not merely email alerts). For strict zero-overage intent, use a $0 overage budget if the account allows it; test that this configuration still permits included minutes on this account before relying on it.
3. Turn on included-usage warnings at 90% and 100%. A GitHub budget can take effect after some processing delay and does not erase already-billed use; review billing after the first controlled run.
4. Only after the hard-stop behaviour is verified, set repository Actions variable `BUSTED_PRIVATE_CI_ENABLED=true`; with no confirmation, leave it unset.
5. If the configured budget blocks included work, **do not disable the hard stop to work around it without revisiting spending risk**.

The repo's CI YAML alone **cannot cap GitHub's account-level charges**. Other workflows in the large historical catalog may still use hosted minutes; the account-level stop is the primary safeguard.

## Controlled CI cycle

- Open one ready same-repository PR only after billing hard stop is verified. Avoid creating batches of speculative PRs.
- Use the existing fast controls on synchronized heads; cancellation of superseded runs remains enabled. All 10 fast workflows also expose `workflow_dispatch` for explicit exact-PR-branch replay when their path filter did not fire.
- Full courts execute on open/reopen/ready events when paths match, or explicitly via workflow_dispatch on the PR branch when admission is required.
- After all 26 expected workflows have actually succeeded on the current head, run `.github/workflows/ci_pr_full_admission_v1.yml` from `main`, entering the PR number. Admission rejects missing, stale, failed, or skipped-only evidence.
- Do **not** merge a PR merely because a workflow appears green, since skipped-only workflows may report green at the run level.
- Recheck Actions usage after the first PR and after each full admission; stop/adjust fan-out if the quota budget is being consumed too quickly.

## What this change does not prove

- This is a static/code-level preparation. It is not a live 26/26 PR admission PASS, nor a verification that GitHub billing safeguards were configured.
- The actual included-minute budget remaining for this account, and billed usage per workflow, must be obtained from GitHub Billing. Wall-clock durations in Actions are not an exact billed usage report.
- Private repository branch protection/rulesets remain unavailable on this account plan; keep manual merge discipline until account capabilities change.
