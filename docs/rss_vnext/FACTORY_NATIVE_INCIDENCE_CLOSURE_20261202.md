# Factory native incidence closure — increment

Status REVIEW_CANDIDATE_NOT_FROZEN; dispatch=false; teacher_admission=false.
Base b795632d78f68908a0f9ae8f365c7c0e7be32327.

## Required authority distinction
Source triangle address and source render index are immutable (UV/normal/material/skin/morph and all face barycentric replay).
A geometric incidence representative map is optional; it is supplied ONLY from independently reviewed source connectivity/seam evidence. Exact XYZ equality is a necessary check for this map, NOT sufficient proof of physical equivalence. No automatic position weld, no new vertices, no face removal or reversal. A representative is an idempotent original vertex ID; the map cannot collapse a triangle or merge distinct admitted geometry components. Hash both map and reviewed evidence; require independent approval in trusted receipts. Do not assume a closed shape merely from absence of indexed boundary.
Source corner/skin/pose data never uses representative IDs for weight or posed-point interpolation. Rest/canonical incidence and deformation continuity are separate claims; skin/morph replay across seam remains a future qualification gate.

## Existing consumer integration
NativeFaceLayerSamplesV1 retains raw face barycentric replay and optional independently verified incidence.
NativeLayerOpenBoundaryV1 uses incidence faces and derives boundary role from the sole incident face; ambiguous multi-role hem vertex is rejected, not assigned arbitrarily.
Foundry component field bridge measures on same original triangle geometry with qualified incidence for topology; signed closed and UDF open routes remain distinct. Native component source court replays same topology. Native pose transport and dynamic TESSA topology sanity check use incidence; geometry/skin operations remain native vertex order.
Legacy absence of map preserves prior ABI and receipt hash, not a new proof that raw indices represent physical topology.

## Factory required review record
Native source hash and immutable corner/index/UV/skin/pose addresses; topology incidence scope ID; raw-to-representative mapping plus evidence and independent approval; boundary/edge incidence/winding/non-manifold/duplicate triangle checks, physical boundary vs render seam; separately verify deformation continuity, material ownership, sign validity/self-intersection and inside/outside per scope. Unknown stays HOLD for that supervision, no fake closure. Existing shared-raw-vertex multi-layer/component rejection and ambiguous boundary role HOLD remain; corner-level semantic extension is open. Native indexed connected shell count is not model slot count. Existing 32 component capacity remains open; no silent clipping or selection. No workers dispatched.

## Verification
Seven CPU operator tests run locally on identical helper functions: closed split tetra incidence, independent coincident components, invalid map x3, collapsed triangle, boundary label and ambiguity. Repo integration regressions added; not run against whole checkout or actual admitted actors. Real actor evidence to justify seam maps, physical sign qualification, full integration/GPU and capacity migration pending. No Actions invoked, no main merge.
