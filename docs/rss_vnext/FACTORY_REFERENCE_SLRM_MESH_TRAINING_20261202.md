# Native Stage3 mesh training increment — 2026-12-02

Status: IMPLEMENTED_NOT_QUALIFIED. Factory freeze=false, teacher admission=false.
Source: StdGEN++ IV-D eq.12–14 and V-A, arXiv:2601.07660v1.
Ancestor transition: TencentARC/InstantMesh src/model_mesh.py (public
training initialization, raw density threshold10). StdGEN++ private
transition implementation not available. This is the known ancestor
mechanism, not a claim of its private training script.

## Joined phase
Strict Stage2 checkpoint identity, branch, manifest, representation and
state transfer. Reuse inherited density/RGB hidden layers in both mesh
readouts. Last SDF weight = -density row, bias = 10-density bias;
therefore initial f(x)=10-sigma_raw(x). RGB output rows unchanged,
semantic readout exactly transferred. Newly initialized deformation and
cube-weight MLPs only. Native 240D carrier remains the shared representation.
Stage3 candidate trainability LoRA + all mesh readouts; AdamW fixed LR4e-5
with library default betas/eps/decay; unpublished phase3 freeze/optimizer
details explicitly not claimed reference-exact. Resume inherited phase
checkpoint mechanism, independent optimizer, no silent legacy fallback.
Dense grid passed explicitly; body nominal reference100x100x150, extent
1.4/1.4/2.1 as in released StdGEN. ++ inference256x256x384 uses separate
proposal path. Head training lattice/physical scale and actual 180^3
head inference not yet qualified. Dense training cap1.5M cells. Chunked
activation checkpointing recomputes vertex and corner carrier queries
rather than retaining full dense 240D carrier; all cube weights retained
for original L2 option. Actual memory/throughput not measured.

## Render / objective
Pinned FC weight_scale0.5, semantic-equivalent field, learned deformation
and cube weights. Perspective raster adapts current BUSTED CPU / compiled
PyTorch3D CUDA backend with normalized intrinsics and reciprocal depth,
perspective-correct attributes. Color/semantic readout on interpolated
world point; interpolated area-weighted vertex normals; positive camera
forward depth. Top-left target ABI. Original nvdiffrast-derived code has
proprietary notices; no source copied. Current AA/visibility/normal/depth
convention differs, must be measured against reference before native
qualification. Near-camera clipping abstains. CPU backend is small-fixture
only; not a claim of 512 GPU feasibility.
RGB/mask/semantic/real VGG LPIPS as Stage2, plus normal .2, depth .5,
FC deviation .5, hole1e-4. Per-view masked means summed for normal/depth
(explicit reduction interpretation). Separate P' hole-prone subsets
(e.g. cloth), not the rendered cumulative P, with independently reviewed
receipt. Eq14 binary sign interpretation inherited. Raw cube weight L2
0 (paper ++ objective) or .1 (original reference extension) explicitly
selected; not silently add an unreported ++ coefficient.
Empty signed field currently HOLD; original code has synthetic sign
recovery and detached bad geometry. A training-only recovery with no
release/GT authority is still open, not silently removed as a solved
problem. No fake signed GT or synthetic teacher. Gradient ownership
checks require actual gradients in each native mesh readout and LoRA.

## Factory consequences
Stage3 source targets: same independently qualified native RGB/alpha/
semantic raster and camera at 512, plus independently qualified normal
and depth + validity masks. Normal signed unit world XYZ, depth positive
camera-forward in reference units; native source-to-reference transform
must be preserved. No native metric SDF/UDF target or watertightness
gate in this native Stage3 consumer. Open-source mesh is eligible for
render supervision if visibility/appearance/semantics are valid. This
does NOT prove a predicted signed shell preserves source midsurface,
seams, open boundaries, topology or deformation. Those remain separate
product acceptance/teacher evidence and representation experiments.
Unknown semantic roles and invalid raster remain HOLD; no automatic
remapping from heterogeneous role ontology. Actual Factory production
of these receipts and data not yet complete.

## Verification
Three CPU fixture tests written: exact density/color/semantic transfer,
perspective projection/barycentric gradient, explicit hole subset policy.
No true GPU extraction, native checkpoint, full trainer gradient or
real actor test executed. Local git checkout DNS unavailable. CPU push
workflow updated; connector only reports PR-triggered runs and therefore
cannot establish its result. No main merge. Next close actual native
Stage3 GPU/raster/phase qualification and full head/body integration;
run G1/G2/G3 geometry + mechanics comparison before deciding SDF/UDF.
