# BUSTED / RSS.vNext — First 100 VRoid native source + semantic evidence court v2

**Executed:** 2026-11-23.  **Cohort:** 100 VRM source files directly copied from the first 100 entries of Drive's `BUSTED_VROID_AI_TRAINING_SOURCE_v1/raw_vrm` folder view. This cohort is frozen by the SHA-bound `FROZEN_FIRST100_SOURCE_MANIFEST.jsonl`, NOT by an assumed character split. **No source file was modified.**

## Completed, grounded observations

- **100/100 original VRM GLB binaries opened** and SHA-256 matched exact hashes present in the original acquisition download manifest. 100 unique digests; zero structural inspection errors.
- **100/100 source scene/node/mesh/primitive/skin/accessor/material maps indexed** without rewriting the raw native topology or authoritative index address. These are *source-native addressability receipts*, not normalized canonical geometry.
- **100/100 VRM0 authored humanoid bone semantic maps** preserved (53–55 entries per asset). Native authored bone meanings are not automatic body surface labels or proof of standard anatomy.
- **1,916 primitive source surface addresses** enumerated; **1,696** have a single *name-derived semantic candidate*; **120** have multiple candidate labels; **100** have no useful surface role label. Label provenance is the actual source material/mesh name, with source face/primitive index, owning node and material pointer.
- **98/100 assets** have at least one candidate source surface label. **2/100 have no such name-based candidate:** `2635720542386001918` and `6865608334380958038`. Their source geometry is present and visible in source-vertex previews; they stay in manual semantic QA, not excluded.
- Every VRM contains source-authored springBone groups; 96/100 have one or more native collider groups. None of the 100 contains a native animation clip. Source spring parameter data are **not** equivalent to XPBD teacher or verified dynamic motion.
- **100/100 four-direction *native vertex projection previews*** generated and grouped into five contact sheets (1–20, 21–40, 41–60, 61–80, 81–100); images are not full alpha/textured shader renders and do not establish motion/occlusion/semantic cut truth. They were reviewed for gross silhouette and morphology, but final anatomical and scene/skin semantic QA remains pending.
- Existing `native_asset_normalized=True` false positive in prior v1 normalizer is corrected. This version separates `source_structural_indexed=True` from **`native_asset_normalized=False`**. `training_admission=False` in every result.

## Explicitly not completed and not claimed

- No semantic face truth, source-to-M* correspondence, barycentric ray hit, canonical scale/orientation QA, LBS pose/clip replay, topology connectedness/role authority, rendering pixel/alpha parity, attachment intervention, or controlled XPBD simulation was minted by this source inspection.
- No asset is admitted for training solely on a named source material or a VRM humanoid tag. `SLR teacher` and `full normalization` remain false until independent source verification.
- The two name-uninformative sources are especially important semantic evidence cases; separate multiple mesh instances do not imply semantically separate edit components.
- The original source's licensing and NoAI claims need their own per-version legal evidence receipts; source-name classification cannot confer rights.

## Evidence inventory

- `FROZEN_FIRST100_SOURCE_MANIFEST.jsonl`: stable model ID, exact local inspected source file, expected SHA, VRoid character/version metadata where available.
- `FIRST100_SOURCE_SEMANTIC_MASTER_v2.csv`: one row per source with explicit source and semantic statuses, role coverage counts, native mechanics/camera annotations, and admission gates.
- `MANUAL_REVIEW_PRIORITY_v2.csv`: same cohort ordered by missing surface names, unusual appendages, and conflicting candidate roles.
- `structure/per_asset/*.json`: 100 source-native graph/primitive/skin/VRM/accessor evidence receipts.
- `semantics/per_asset/*.json`: 100 explicit VRM humanoid and mesh/primitive/material/face-address semantic *evidence* sidecars; no fabricated SLR labels.
- `previews/*.png`, `CONTACT_SHEET_*.png`: 100 source-vertex-only four-direction diagnostic images, grouped five sheets; not a native material renderer.
- `BUSTED_RSSVNEXT_SEMANTIC_SOURCE_AUDIT_v2.py`: deterministic source semantic audit that operates on actual GLB/VRM bytes.
- `BUSTED_RSSVNEXT_SOURCE_SHELF_NORMALIZER_v1.py`: source structural auditor with `source_structural_indexed` gate and no final normalization claim.
- `BUSTED_RSSVNEXT_SEMANTIC_SOURCE_AUDIT_TESTS_v2.py`, `BUSTED_RSSVNEXT_SOURCE_SHELF_TESTS_v1.py`: synthetic regression tests, 4 passing total.

## Admission policy

`SOURCE_OPENED` != `SOURCE_STRUCTURAL_INDEXED` != `SEMANTIC_REVIEWED` != `CANONICALLY_NORMALIZED` != `TEACHER_QUALIFIED`.

Next phase per asset: native render and semantic target QA; source component ownership/geometry connectivity; Z-up/facing/scale and rest/bind parity checks; skin on source mesh + independent pose witnesses; optional source clip and attachment geometry; only thereafter issue individual supervision masks. These are **separate pending tasks** and must not be silently moved into a teacher.