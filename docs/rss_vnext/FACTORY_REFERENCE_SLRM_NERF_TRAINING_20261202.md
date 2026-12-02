# Native reference S-LRM Stage 1/2 training — 2026-12-02

Status: implementation increment, not training admission, no real weights or
GPU run verified. Factory freeze=false. Main unchanged.
Sources: StdGEN++ IV-D eq.6–11 and V-A; StdGEN pinned f1b0c822689dc2539c774bb73090a67c66e2e766
slrm/models/renderer/utils/ray_sampler.py and prior native field/representation increments.

## Joined execution
NativeNeRFModelV1 uses the previously pinned DINO/camera AdaLN/LoRA128
representation, native XY/XZ/ZY carrier and NeRF readout. Verify ancestor
checkpoint digest again for density/RGB decoder; strict inherited decoder key
loading, only semantic readout newly initialized. No normal/source-memory
injection or additional reconstruction network. Stage 1 freezes RGB/density,
encoder and base transformer weights: only LoRA and semantic decoder train,
as IV-D specifies. Stage 2 follows hierarchical level 0/1/2 render supervision.
Stage 1 render192, Stage 2 render144; same 6x320 RGB conditioning. Actual
camera ray builder: Blender c2w, normalized perspective intrinsics, pixel
centers, Y/Z sign conversion, unit rays. Orthographic render extension not
yet admitted by this trainer. Complete raster loss, native 64+64 rays.
RGB MSE + 2 VGG-LPIPS + mask MSE (body1/head10) + semantic CE. Source
class weights hair1.255 face1.758 body.913 cloth.650 from StdGEN; use only
that exact schema. CE per-view sum uses negative log composited class mass,
an explicit interpretation because the released training code is unavailable.
LPIPS requires real VGG LPIPS type and exact state-tensor identity, never MSE.

## Explicit unpublished details / candidate choices
Optimizer AdamW lr4e-5, beta(.9,.999), eps1e-8, wd.01 is a declared candidate;
the paper only establishes LR. Phase2 trainability explicitly selected:
continue LoRA+semantic or experiment unfreezing RGB/density; no default
silent unfreeze. New optimizer at Stage1->2 handoff, same ancestry/branch/
manifest, checkpoint hash. Exact phase durations, batch/view schedule and
optimizer transition policy remain open. FP32 fixture path; AMP, distributed,
native full-scale memory and real LoRA-Torch lifecycle not qualified.
Chunked ray activation checkpointing uses independent local RNG seeds
replayed during backward. This is a memory engineering adaptation; RNG
order and bitwise parity to upstream are not claimed. Atomic checkpoint and
resume bind phase, source registries, LPIPS, ancestor, optimizer and cursor.
Gradient and optimizer-parameter ownership gates before step.

## Factory
Conditioning and render target separately authoritative: generated six level0
RGB/camera16 from pinned task checkpoint vs independently rendered source
RGB/alpha/semantic target at phase resolution. Native semantic IDs and bool
validity hash exact typed bytes; no float conversion. Actor identity, state,
manifest, branch, level, source role membership, source camera/intrinsics,
render recipe, source reference-frame digest and TRAIN split are bound.
Head branch requires normalized head receipt linked to same actor. Native
source topology, skin, open geometry and metric field evidence remain retained
outside reconstruction loss. No SDF GT, component count or watertightness
required for Stage1/2. Full raster validity and complete visible semantic
labels currently required; mixed/unknown boundary policy needs actual
Factory canaries before changing this gate. Frame transform conjugacy and
actual render bank generation/independent review remain open. Broader
semantic role policy is a separate necessary product adaptation, not a
silently remapped four-class baseline.

## Verification / next
Three targeted CPU fixture tests added (camera, loss, optimizer resume/phase
handoff). Optimizer test uses tiny representation, 8x8 raster and explicitly
mocked perceptual admission; not native weights, real VGG or full-size GPU
qualification. Local checkout remains DNS blocked. Actions push workflow
updated, connector only returns PR-triggered runs; no passing result claimed.
Next Stage3 phase handoff and render-only mesh supervision, head branch
metric transform/merge, then actual full reference baseline qualification
before expanding product domain or training admission. Native Stage A/B
training qualification remains independently open.
