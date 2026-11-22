# BUSTED GitHub Actions storage policy (2026-11-22)

## Incident and accounting

- The merynz private-repository GitHub Free account received 90% and 100%
  Actions **artifact** storage alerts against 0.5 GB included usage.
- GitHub bills artifact storage as accrued GB-hours. Removing a file reduces
  present and future footprint but does not erase already accrued usage.
  November allowance resets on 2026-12-01.
- A read-only inventory on 2026-11-22 found 4,685 artifacts / 4,826.14 MiB
  and 51 pip caches / 10,039.53 MiB. Caches have a **separate** 10 GiB
  per-repository included allowance, not the 0.5 GB artifact allowance.

## Durable storage classes

| Class | Durable location | GitHub Actions |
| --- | --- | --- |
| Source assets, source-native reconstruction and archive ZIPs | Google Drive and immutable local authority root | No large binary duplicate |
| Model/teacher/checkpoint and scientifically unique proof | Authority/Drive with SHA-256 receipts and admission gating | Not eligible for automatic deletion |
| Per-run diagnostic JSON and CI test summaries | Repository logs / short-lived artifacts | 1 day preferred; no raw dataset |
| Re-creatable pip cache | Actions cache (separate quota) | Keep recent entries; automated bounded eviction |

Workflows fixed here:
- `corpus370-platform-family-input-v2.yml`: already ships SHA-named full ZIP to
  Drive; now uploads only summary JSON to Actions.
- `corpus370-gltf2-source-rig-animation-v1.yml`: persists the full tensor
  output to Drive; emits only index JSON in Actions.
- `corpus370_truth_platform.yml`: persists observation directory to Drive,
  retains compact receipt JSON in Actions.
- `kaykit-free-acquire-audit-v1.yml`: the within-run summarizer requires only
  per-pack source audit JSON. No repeated raw pack archives in Actions.
- `corpus370_compute_capsule_v1.yml`: large fallback upload requires explicit
  repository variable `BUSTED_ALLOW_LARGE_ACTIONS_SOURCE_BACKUP=true`,
  otherwise records short receipts.

## Automatic GC policy

`tools/ci/actions_storage_gc_v1.py`, run daily by
`.github/workflows/actions_storage_gc_v1.yml`:

- Strictly scope to `merynz/RealSaS-OPT` and `main`, schedule or manual dispatch.
- Delete only old surplus `generic-strength-tests-log`,
  `compiler-regressions-junit`, `single-m-caa-main-evidence` exact names,
  keeping two most recent, a minimum 48-hour age, maximum 350 removals/run.
- Cache cleanup touches only `setup-python-` caches, preserves ten newest,
  skips caches used within 12h, and caps deletion at 80/run, aiming below 3 GiB.
- Manual dispatch is **read only by default**; cron enables apply.
- Never auto-delete original source, teacher, checkpoint, releases, corpus,
  model evidence or unknown artifact names.

This workflow cannot revoke November's already accrued charges. Review the
account's Actions budget / payment settings separately to prevent unwanted
overage; do not silently change spending permissions.

## Historical offsite evidence

A private archive folder exists at:
https://drive.google.com/drive/folders/1jqSKmJo6izlCncxZ8Si-pM6oQW-M85NS

- Corpus370 V2 original ZIP already exists in Drive:
  `CORPUS370_PLATFORM_FAMILY_INPUT_BUNDLE_V2_4462b7f90fcff58a8d56b1a975fde4f7f91cbda51417cad5121cf55f25994c5c.zip`
  (1,639,176,870 bytes).
- Quaternius Sci-Fi Essentials and Universal Base Characters: source-member
  SHA-256 fingerprints compared across 3 historical Actions uploads per
  family. One wrapper ZIP per family uploaded in 80 MiB shards; every shard
  downloaded from Drive and SHA-256 verified.
- Corpus370 glTF2 source rig/animation and truth observation artifact ZIPs
  likewise archived in four shards each with per-shard verified readbacks.
- KayKit 19 raw packs plus catalog artifact: all 20 exact GitHub wrappers
  uploaded individually; all 20 SHA-256 verified on Drive readback.
  Receipt: `KAYKIT_ACTIONS_ARCHIVE_HASHES_20261122.json`.
- Five legacy CAA witness ZIPs also uploaded and SHA-256 verified; receipt:
  `CAA_ACTIONS_ARCHIVE_HASHES_20261122.json`.

Deletion eligibility is **exact artifact ID + name + expected byte size**,
supported by archive manifests and readback checks. No wildcard GC applies to
source packages. Former one-shot PR #664 and its housekeeping branch are
historical evidence, not a persistent automatic source-pruning system.

## Operational boundaries

- Source bytes and teacher/checkpoint authority never depend on ephemeral CI.
- If Drive upload fails, the relevant source workflow fails or retains the
  self-hosted original; a GitHub short receipt never counts as a backup.
- GitHub cache churn may increase cold dependency installation time. Keep cache
  policy separate from scientific data retention.
- GitHub's repository-level artifact/log retention default can additionally
  be set to **1 day** under Settings > Actions > General. Per-workflow
  `retention-days` overrides still need auditing.


## Final verified cleanup addendum — 2026-11-22

The full archive-backed one-shot cleanup removed **38 exact artifact IDs** in
four successful batches: **3,259.32 + 1,007.44 + 98.47 + 87.78 = 4,453.01 MiB**
(~4.35 GiB) of GitHub-hosted artifact content. Earlier failed one-shot attempts
did not delete any files; every completed batch recorded zero deletion errors.

After the first 34 removals, the independent audit run
https://github.com/merynz/RealSaS-OPT/actions/runs/45071820185
recorded **4,638 remaining artifact records, 459.48 MiB current storage**.
The additional four archived/historical proof artifacts removed by
https://github.com/merynz/RealSaS-OPT/actions/runs/45072123758
freed **87.78 MiB**, with an estimated new current footprint of
**371.70 MiB**, subject to any concurrent new artifact uploads.

The four additional Drive-archived ZIPs (each independently SHA-256 checked
after upload and download) are:
- 12154260641 — IRIS relation teacher evidence — `933e92d056451f4632d8969b79cdba825df4c2bf4056ca519dcc56dfaf632f58`
- 13105614487 — Corpus370 glTF2 rig/skin — `29dfa67d257c71a56aea042fb8c7500ae10f70d58070cfe14839bccefcc57137`
- 13227071646 — Corpus370 thin transport — `24fc86aef43ee3754219b092c2c005ace37fbcf1eb6d789292b29af17cf5eabf`
- 13226387715 — Corpus370 thin transport — `11b07cbe7df115d3e0b61e6cbdc7bbd738a54775ffb1360eb7604b2a446809e7`

**Safety boundary:** Current Pieta V6 source bundles (30 items, ~116 MiB)
were deliberately NOT included in the cleanup. The recurring GC does not
automatically delete any unique source or teacher evidence. The 0.5 GB-month
account billing value already accrued cannot be reset retroactively by this
cleanup; GitHub indicated the next period starts 2026-12-01.
