# Native dual-branch reconstruction and actor-specific frame — 2026-12-02

Status: IMPLEMENTED_NOT_QUALIFIED, Factory freeze=false, admission=false.
Reference: StdGEN++ arXiv:2601.07660v1 III, IV-B, V-A; StdGEN pinned
f1b0c822689dc2539c774bb73090a67c66e2e766 infer_slrm.py and grid source.

## Published vs inferred
The paper crops and re-normalizes each actor's head for training, uses
six cropped generated RGB views at 320x320 at inference, independent rank128
LoRA branches, body grid256x256x384 and head180^3. It reports body scale
.7/.7/1.05 relative to character unit cube and head .25 on each axis.
Released StdGEN grid constructs unit side lengths and multiplies by
1.4/1.4/2.1; hence a half-extent interpretation of paper values is
a strong candidate. Head private grid implementation is unavailable:
both full extent .25 and half extent .25 (full .5) are explicit choices,
no hidden default. Verify source-to-reference bounds on real canaries.
No published exact head-camera normalization or body/head stitching found.

## Implemented
- NativeDualBranchV1 loads separate phase3 checkpoints with distinct
  LoRA/field parameters, same ancestor and training manifest, exact
  checkpoint hash and identity, unmerged load then eval. Frozen weights
  physically duplicated; sharing storage not yet implemented.
- Actual crop replay binds original generated six views, both camera16
  banks, actor/state/manifest and head-frame identity. Separate branch
  meshes and head vertices transformed back to body coordinates.
- Actor-specific positive similarity: center c, scale s, head=(body-c)/s.
  Camera translation transforms consistently, rotation unchanged; depth
  scales with s and normals unchanged. Perspective crop intrinsics
  K'=A_crop K. This is a first-party frame policy, not a claim about the
  unavailable private code. Head conditioning camera must be independently
  qualified, not automatically inferred from crop coordinates alone.
- Experimental shared-lattice implicit overlap: compact smoothstep head
  influence, explicit field scale (nonmetric fields cannot be scaled by
  spatial similarity alone), blend signed fields, appearance, displacement
  and FC cube outputs, not latent carrier dimensions. Exhaustive sign scan
  and pinned sparse FC. Distinct research output authority. No unconditional
  welding or duplicated coincident head surfaces. This shared lattice may
  lose local facial resolution; adaptive seam and topology acceptance open.
- Four fixture tests for actor-varying frames, projection, crop camera,
  overlap and outside-region invariance. No executed full native test.

## Factory and diverse data
Fixed model grid profile is not fixed anatomical coordinates. Preserve
source-to-canonical normalization, per-actor head center/size, head
similarity and inverse, six crop boxes, camera calibration, region semantics,
source support/coverage, and branch-specific render receipts for the same
actor. VRoid is useful as initial control group, but standardized skeleton
does not guarantee identical proportions or head/appendage bounds.
Use independently reviewed native geometry/rig semantics for TRAIN teacher
frame. INFERENCE must derive a corresponding frame using generated views
and predicted geometry only; current receipt-bound inference/evidence path
does not yet implement that estimator. No source geometry/rig GT may
enter product inference. Unknown/absent head, helmet, multi-head, oversized
hair, wings, tails and other out-of-domain roles need real-data coverage
checks; do not silently truncate or distort them. Keep native metric
geometry/rig/skin evidence independent. Uniform normalization only in
this candidate; no per-axis distortion of mechanical proportions.
No change to original actor rights or product scope. Facial animation
not required. No actual VRoid or heterogeneous actor inspected here.

## Qualification still open
Actual GPU checkpoint run and branch merge/neck seam comparison;
head scale and head crop camera policy from real render canaries;
local detail preservation vs global fusion grid; teacher-free head frame
estimator; physically shared frozen storage; role expansion. Reference
refinement and texture backprojection next. No main merge. No admission
or serial actor standardization. CPU tests written; no PASS claimed.
