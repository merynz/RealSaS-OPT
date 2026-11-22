# BUSTED First328 native source-truth foundry (v1)

This is a **real numeric materialization pipeline**, not an evidence inventory. It reuses only source-origin bytes in `BUSTED_NATIVE_SOURCE_TRUTH_v7`, alternate `BUSTED_SOURCE_TRUTH_v9/new20_source_numeric_v7`, source scene reports, and original source ZIP archives if available and SHA-verified. Its frozen cohort comes from the prior completed `BUSTED_FIRST328_EVIDENCE_v1/per_source` reports, with exact 328 source UUID uniqueness. It never changes raw source records or the owner's dataset split.

## Run All

`notebooks/BUSTED_FIRST328_NATIVE_TRUTH_FOUNDRY_RUNALL_v1.ipynb`

Notebook mounts Drive, installs `numba`, `trimesh` and `rtree`, attempts native Blender (Cycles CPU), embeds the two worker scripts and builds a 328 identity roster from the already generated evidence reports, then processes the complete cohort. Assets are independent, error reports are per asset, and completed identical source/worker/resolution receipts are resumed. Output root: `MyDrive/BUSTED_FIRST328_NATIVE_TRUTH_v1`.

## Real artifacts per source

- `geometry/indexed/<source_part>.npz`: original indexed local positions, source-triangle indices, UV, local normals, source skin indices/weights, canonical rest world coordinates, component/boundary/nonmanifold arrays. Stable part/face IDs are **not** replaced by ad-hoc merged mesh IDs.
- `geometry/coordinates.npz`: source glTF to canonical Z-up matrix and inverse. No guessed metric scale or front direction.
- `geometry/distance_fields/<source_part>.npz`: deterministic source near-surface 3D query XYZ, nearest actual triangle/point, exact UDF; signed distance only where trimesh validates a closed, outward, positive-volume solid.
- `mechanics/native_skin_joint_tables.npz`: exact source joint node IDs and inverse bind matrix arrays where present.
- `mechanics/clips/clip_*.npz`: original sampled source joint matrices and vertex world positions; derived per-vertex displacement and sample-time finite difference velocity. These are discrete sampled true pose observations, *not* a rebuilt continuous spline and not an IK or XPBD teacher.
- `graphics/geometry_rays_1024/<view>.npz`: six 1024×1024 virtual camera geometric G-buffers. Indexed source part+face identity, barycentric, depth, source UV, oriented geometry normal and valid hit mask. Numeric geometry ray is not same-pixel material RGBA when materials contain alpha cutout or transparency.
- `graphics/source_pose_geometry_rays_1024/<clip>/sample_NNNN/<front|right>.npz`: first and last source-sampled clip poses, 1024 geometric rays, no synthetic in-betweens.
- `scene/SCENE_SOURCE.json`: SHA-bound previously audited original scene hierarchy and source-canonical frame with exact parent/local/world evidence if present; otherwise explicit unknown and candidates only.
- `scene/NATIVE_GLTF_AUTHORING.json`: source-authored glTF node, scene, hierarchy, skin, mesh, camera, animation channel metadata and extensions, when exact source archive is locally available and its SHA passes.
- `graphics/blender_rgba_1024/<view>.png`, `RENDER_RECEIPT.json`: true 1024 native source glTF Blender material/alpha render **only** when exact source ZIP and Blender are available. No claim of native indexed pixel parity with independent NPZ without additional render/pose alignment court.
- `TRUTH_REPORT.json`: distinct source authority and qualification state; no fabricated `teacher_admitted`.

## Scope and scientific boundaries

First328 contains **328 selected sources**, not 328 fully qualified humanoid teachers. Where source bytes for 18 newly discovered assets do not exist yet, status is `SOURCE_NATIVE_NUMERIC_MISSING`. Existing 310 may have partial/failed source graph verification; those remain unknown until independent source archive audit. Rights are accepted per recorded publisher declaration absent independently observed restriction; this tool does not override the explicit NoAI policy or mark anything training-admitted. Nonexistent source IK, physics and attachment programs are not synthesized. The **SLR/StdGEN semantic taxonomy** is a different Foundry, to follow this source-structure step; four SLR roles are not labels minted by this worker.

## Validation

Real source proof outside CI: `SK190` Pieta source NPZ contained **55,794 vertices and 72,781 faces**, and its 96px newly regenerated front ray buffer matched legacy source ray truth at **every one of 1,468 valid pixels** for source face, part and depth. The same geometry produced six native 1024 ray buffers; this test is source-specific and not a claim of full 328 success. CI covers synthetic exact barycentric/UV/depth raster, source part topology preservation and scene graph SHA gating, plus notebook-worker code parity.

## 2026-11-22 total time-budget update

The original notebook invocation paused after a **100-minute overall time budget** (126/328 sources completed before `SK253`) with `PAUSED_TIME_BUDGET` and `resumable=true`. The user resumed it locally after changing the time budget to **300 minutes**. The canonical notebook and worker now use `--time-budget-minutes 300` by default, matching the user's Colab edit. The separate `--source-timeout-seconds 1800` remains active for a single hung source, preventing indefinite worker blockage. The 300-minute value is an intentional per-run pause budget, not a change to Colab's provider-imposed runtime lifetime; restart Run All after any pause, and previously completed source-bound receipts will be verified/reused. Source roster, output root and materialized data remain unchanged. An already-open Colab notebook is not live-patched by GitHub changes; the user's existing 300-minute local edit is sufficient.
