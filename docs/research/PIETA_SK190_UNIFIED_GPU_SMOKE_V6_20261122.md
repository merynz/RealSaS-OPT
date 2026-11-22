# Pieta SK190 — real data V6 unified GPU architecture smoke admission

Date: 2026-11-22. **Purpose: training-readiness / gradient integration**, not single-character overfit or product FIT.

## Source proof independent of the neural student

- V4 source numeric teacher: `source_numeric_teacher_v4.npz`, SHA-256 `34e165f241ac98908725cb3420f6160ccfee2a98d425b2176daaae386195423c`.
- Independent FIT source truth package SHA-256 `3214a1eeb1eaf2c60548db4b155a9725b288c20f77b81a370760de1b6f2995f7`.
- V3 temporal joint file SHA-256 `efc78a830a7d1079c7956694cc4faffdf6df978e424acd29e4f047da916e77d4`.
- Direct real-file CPU comparison: all 55,794 V4 rest xyz match the independent source-rest package exactly; source faces for `n00013_p000` (component 3: 3,242 vertices and 3,949 faces), native four sparse joint indices, skin weights and the 495 source joint node IDs exactly match the separate source surface package.
- All seven V3 `[7,495,3]` joint world translations equal the corresponding seven source `world_matrices_canonical_z_up` translations at the pinned 495 node IDs **bit for bit**.
- The ordered parent pointers for 495 joints satisfy the strict causal `-1 <= parent < joint slot` constraint.
- These are **source/source provenance assertions**, **not** proof that the learned/student M* topology equals the native source indexed mesh.

## Actual GPU execution to perform

- Driver: `tools/training/busted_pieta_unified_gpu_preflight_v6.py`.
- Notebook: `notebooks/BUSTED_PIETA_UNIFIED_ARCH_GPU_SMOKE_V6.ipynb`; uses repository-root `python -m` invocation, pinned private branch, frozen authentic Hugging Face DINOv2-L/Reg4 and one A100-class CUDA worker.
- Authentic two rendered source RGBA observations flow to frozen DINO/IRIS shared H. Source mesh is **explicitly teacher-forced** for the seeded-TESSA diagnostic. Genuine native JOINT/FRAME labels enter the causal AXIS teacher sequence. Source four-sparse skin is consumed by the *real MIRA FSQ encoder and decoder*. One optimizer step and source-bound gradients are measured. No repetition/overfit loop, no generated outputs promoted as truth.
- Receipt must report finite and nonzero selected shared-H / TESSA / AXIS / MIRA gradients, observed GPU peak, source/pose identity, optimizer step and limited parameter checkpoint serialization.
- Dedicated CPU tests require exact two views, SHA integrity, no extra teacher entry in inference ZIP, no CPU fallback and correct module invocation.

## Explicitly unqualified

A successful V6 smoke is not: learned six-view diffusion, model-predicted M* ↔ source correspondence, true causal controls/IK, TailorRig++ skin geodesics, XPBD, full source-pose deformation/graphics parity, all-component 55,794-vertex full product fit, complete optimizer resume, teacher-free inference or unseen-product generalization.

Original cameras remain under review, so V6 does **not** turn rendered RGB or camera reprojection into a ground-truth loss. Missing source supervision families must stay masked; do not authorize full production training based on this one-step diagnostic.

**Result status (at document creation): GPU V6 execution unverified**. Do not label PASS before an actual A100 output receipt is stored in Drive and inspected.
