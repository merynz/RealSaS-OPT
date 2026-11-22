# BUSTED / RSS.vNext — Source-native standardization shelves (v1)

**Goal:** An asset is *really opened* before its structure is considered standardized. The normalization stage only creates a reversible, SHA-bound, source-index-preserving structural sidecar. SDF, skin retarget, source RGB/alpha parity, barycentric ray hits, physics, semantic SLR source truth, clip timing and teacher qualification are **not fabricated** here; those are separate truth workers with independent authority and loss masks.

## Status as of 2026-11-23 (local inspection)

- `11,387` unique indexed VRoid candidates (candidate index, not all downloaded).
- `3,709` unique VRoid download attempts; `2,565` marked downloaded, `1,144` marked unavailable. `7,678` indexed models have no manifest attempt.
- The `2,565` downloaded records correspond to `2,086` distinct `character_id` values and `2,562` unique source SHA digests. **These are different notions of uniqueness and no training identity or duplicate decisions have been minted.**
- **7 actual VRM binaries** were fetched, SHA-verified against Drive manifests, opened as GLB, structurally inspected, normalized, and visually reviewed using four source-vertex projection diagnostics. **Only these 7** carry `source_file_opened=true` in the packaged sample sidecars.
- `976` model-family records from `BUSTED_V1_HUMANOID_SCOPE_AUDIT_v5_5.csv` were linked to scope-review lanes and shelves. Their underlying geometry was **not opened in this current run**, hence no anatomy or mesh approval is claimed.
- Registered `77` explicit source/geometry/graphics/rig/skin/semantic/motion/physics/supervision shelves; no source gained teacher admission.

### Critical observed mismatch

The existing VRoid acquisition manifest reports `spring_chains: 0` and `spring_colliders: 0` for the inspected `840398311082267536.vrm`. The original binary **actually contains 5 VRM0 `secondaryAnimation.boneGroups` and 12 `colliderGroups`**. The new normalizer reads that authored VRM0 extension directly. Manifest summary cannot replace source inspection.

All 7 sample VRMs have authored humanoid mappings and skinned geometry, but no native animation clips. In fact the existing `2,565` downloaded manifests all report zero glTF animations. Source pose/deformation, clip loops, retarget and motion contact therefore need separate source/pose evidence. A rig with skin does not by itself prove LBS pose truth.

## Source normalization contract

For each real source:

1. Read the raw binary and verify SHA-256 against acquisition manifest; never mutate the `.vrm`/`.glb`.
2. Parse the **real** glTF 2.0 JSON/BIN, all node scenes/parents/TRS, accessors, primitive faces, attributes, materials, texture slots, source sprites/blendshapes, skinned mesh ownership, native joints, inverse-bind accessor, humanoid bone map, authored springs and colliders.
3. Produce `per_asset/{model_id}.json` with stable source pointer identities: `node:i`, `mesh:i/primitive:j`, `accessor:k`, `skin:s`, `material:m`, `image:t`, preserving source native indices. No premature mesh merging, re-UV, rebind or bone renaming.
4. Record proposed glTF/VRM-to-canonical Z-up transform (world convention) **without changing source coordinates**. Anatomical forward, origin, scale and bone axis inspection stay explicit QA gates; never silently assign teacher scale/handedness.
5. Write each shelf as `NATIVE_PRESENT`, `DERIVABLE_AFTER_COMPUTE`, `REQUIRES_REVIEW`, `UNOBSERVED`, `SOURCE_MISSING` etc, with actual source pointers, not guessed truth values. Each shelf has `teacher_qualified=false` regardless of native presence.
6. The notebook's source-vertex front/right/back/left previews are **diagnostic projections**, not material renders, 2D presentation labels, or proof of correct source LBS.
7. Teacher-specific qualification requires a distinct independent validation and explicit `source -> TESSA M*` barycentric and `source -> AXIS` joint-order mapping.

**Humanoid scope:** An anthropomorphic main body with head/trunk/pelvis and two primary arms/two primary legs; tails, wings, garment appendages, horns and weapons are retained as components/attachments. VRM humanoid naming strongly supports a candidate but visual source anatomy should still be inspected. `976` legacy native records contain separate candidate, component, alias, NoAI and nonhumanoid lanes.

**Source rights:** Publisher assertions and provenance are retained, not secretly transformed into authorization. Exact NoAI cases remain blocked. `ai_training_evidence` from acquisition is passed as evidence; `training_use_verified=false` and `training_admission=false` until separate policy review. The schema does not contradict the dataset's requested publisher-declaration/NoAI rule.

## Content and execution

- `BUSTED_RSSVNEXT_SHELF_NORMALIZER_v1.py`: source-native byte inspector/normalizer, stdlib only. Does **not** compute actual SDF, barycentric hits, IK, physics, textured RGB, or student truth.
- `BUSTED_VROID_SOURCE_PREVIEW_v1.py`: optional source POSITION projection (numpy/Pillow), used to review geometry morphology without treating it as a textured render.
- `BUSTED_VROID_2565_SOURCE_SHELF_RUNALL_v1.ipynb`: fully self-contained Google Colab Run All for the Drive source. No manual upload/copy of Python modules required. It writes to `MyDrive/BUSTED_RSSVNEXT_SOURCE_SHELF_NORMALIZED_v1/`, resumes per-asset, processes all 3,709 records: attempts to open the 2,565 native files and records unavailable items explicitly.
- `VROID_11387_MASTER_ROUTING_v1.csv`: all indexed candidates; **not the same as 11,387 inspected source files**.
- `NATIVE_976_SCOPE_SHELF_ROUTING_v1.csv`: names, native paths and review lanes for remaining mixed-format native corpus, **not yet physically opened here**.
- `SHELF_REGISTRY_v1.json`: the 77 shelf contracts.
- `per_asset/` in the sample ZIP contains the 7 truly inspected VRMs' authoritative structural sidecars, while other manifest entries have `SOURCE_MISSING` placeholders **only in the local stage**.

## Lineage and teacher separation

Source structural record and edited/compiled product are different authorities. Native primitive-face/vertex IDs are not TESSA M* IDs. Only the truth workers can derive ray-facing exact barycentric hits, closed-solid signed distances, LBS pose witnesses, SLR face semantics and mechanics attachment constraints. A task receives a supervision mask only after source IDs, teacher receipts, replay and camera parity agree. A missing semantic layer means **masked, not fabricated**.

### Immediate order

1. Run the Colab notebook with the existing `BUSTED_VROID_AI_TRAINING_SOURCE_v1/raw_vrm/` and manifest (read-only). Check all 2,565 `source_file_opened` receipts, failure list and preview gallery.
2. Resolve 3 SHA duplicate pairs, variants under same `character_id`, visible anatomy and rights; keep separate character/mesh-component/garment indexes.
3. Run independent VRoid field/render, SLR, pose/retarget and mechanic truth workers on those source-bound sidecars.
4. Adapt the exact standardization contract to FBX/GLTF/native ZIP sources and execute the 976 anatomy/owner review queue; maintain the v5.5 overrides rather than deleting records.

**No teacher data has been claimed complete by this package.**