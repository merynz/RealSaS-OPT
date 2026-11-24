# RSS.vNext post-merge real-pilot readiness — 2026-11-25

## Exact canonical source status
PR #693 was independently admitted at 4bb2fec68f611e201b41db60bbf436e7b8778b0b (26/26, admission run 45509195716). Merge 23378414c0c207e72461a0e70137202acf124dd0 is the same source tree c55411139589d668b63bfc1e10620cc50f30ed40. Unified CPU court: 1602 pass, 20 skipped. Repository private again. No trained checkpoint, real-source GPU or unseen ProductPASS inferred.

## Read-only preflight
On the actual training notebook/worker checkout, use:

    PYTHONPATH=. python tools/training/busted_real_pilot_preflight_v1.py --manifest /path/to/pilot.json --receipt-root /path/to/source_receipts

The input is the existing RealSaS.RSSvNext.Real400PilotCohort.v1 schema: object with schema and assets; each asset includes every RealPilotAssetV1 field. The operator/Foundry adapter supplies the existing approved split, exact source/front/back and license/native/render receipt hashes, lineage group and actually qualified families. Do not invent missing rows, receipts, NoAI reviews or split assignments. Receipt root has source_id/license.json, native.json, render.json. Optional --e-plan supplies all five actual E stages with planned_optimizer_steps and accumulation_steps. Without it, the check measures declared family exposure feasibility only at one minimum full TRAIN exposure, not an approved training schedule.

The report reuses canonical cohort, source receipt-byte and E exposure gates, counts family availability separately in TRAIN/VAL/UNSEEN_TEST, and is deliberately not training admission. Independent issuer review and actual source/image/tensor bytes remain required. Missing families, wrong hashes and lineage leakage fail closed.

## Remaining real execution boundaries
- A/B canonical and six-view generation: exact pretrained source and trained A->B handoffs.
- C SLRM: exact A/B generation checkpoint and per-asset provenance; actual training/VAL receipts.
- D: completed codec with exact TRAIN/VAL stationary FSQ registry. E3–E5 require that registry before optimizer construction/execution.
- E: managed source order/resume/accumulation and per-family exposure gates are implemented. The actual Foundry-backed load_batch(asset, loader_seed) remains an explicit integration point; the final produced receipt/tensor layout must be inspected and bound before claiming end-to-end readiness. No invented loader or fabricated data.
- Real GPU preflight, measured per-stage execution, validation and independent unseen ProductProof remain open. No split or teacher file changed.

The private CI migration branch is not main until a new accepted court and explicit policy transition. Its isolated Python generator/verifier copies matched their Git blob SHA; 20 synthetic isolated tests passed. All 27 generated job bodies matched the source-defined jobs after the declared runner/checkout envelope changes. This is not an actual private runner execution, full checkout test, or merge admission. Existing public-mode main gate remains in force for this initial policy transition.
