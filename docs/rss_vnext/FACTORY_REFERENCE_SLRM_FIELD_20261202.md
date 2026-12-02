# Reference field, renderer and metric extraction increment — 2026-12-02

Status: research baseline operators implemented; real checkpoint, GPU, full
trainer and release not qualified. Factory freeze=false, admission=false.
Source: pinned StdGEN f1b0c822689dc2539c774bb73090a67c66e2e766,
slrm/models/renderer/synthesizer{,_mesh}.py, utils/renderer.py,
utils/ray_marcher.py, geometry/rep_3d/flexicubes_geometry.py, lrm_mesh.py.
Several renderer files have NVIDIA proprietary notices; no vendoring or
runtime import of those files. Independently implement mathematical behavior
using torch. Rights review remains necessary for ancestor weights and overall
commercial dependency chain. No claim of licensed derivative source parity.

## Implemented reference mechanisms
- XY/XZ/ZY projection (third plane NOT YZ), bilinear grid sampling with zero
  padding, align_corners=false, box warp2, concatenate 3x80=240 carrier.
- NeRF RGB/sigma shared four-layer MLP and independent semantic MLP;
  mesh SDF, RGB, deformation, corner weights and semantics independent
  four-layer MLPs (three hidden layers of 64, ReLU, zero bias).
  Reference hair/face/body/cloth schema ONLY. Product role expansion remains
  a controlled adaptation, not automatically positional remapping.
- NeRF inherited decoder net keys strict from InstantNeRF checkpoint;
  semantic new parameters only. Mesh transition weight transfer/init policy
  still OPEN (do not guess density-to-SDF conversion).
- Reference RGB sigmoid*1.002-.001; midpoint density softplus(sigma-1),
  alpha, keep-mass, transmittance and white composite. Released code semantic
  epsilon-renormalization chosen explicitly rather than paper-only formula.
  Depth is unnormalized weighted midpoint sum clamped to batch depth range.
- 64 stratified +64 inverse-CDF importance samples; smoothed proposal weights,
  stop-gradient fine depths; same field for both queries, sorted merged
  samples. All-miss batch explicit white output (undefined upstream corner).
  Stable expm1 for alpha is a numerically equivalent expression, not bitwise
  parity claim. Actual reference RNG/dtype and camera ray generation remain
  unverified; caller supplies origins/directions.
- Physical extraction lattice full extent (1.4,1.4,2.1), centered; 5-decimal
  unit-grid rounding from source, 100x100x150 cells. Deformation tanh/(nz*4),
  FC raw weight *.1 and operator weight_scale .5. Reference grid is not the
  legacy normalized [-1,1] extraction box. Direct dense adapter and separate
  inference-only 256x256x384 proposal adapter use existing pinned FC.
  Compact active addresses and measured mask/sign; no invented exterior.
  Empty signed field abstains instead of reference synthetic sign repair.
  That is explicit product safety difference; training recovery still OPEN.
- Existing Eq14 and coarse proposal operators remain available; native
  training loss/isolated halo and body/head merge not integrated here.

## Factory consequences
Preserve source-native metric transform plus invertible reference-frame
normalization. Required camera16 conditioning, camera-to-world/intrinsic
render parameters and orthographic scale are distinct from native 13D
camera representation. Do not alter native geometry or skin truth to fit
the reference extent. Native mesh may be open; predicted signed field is
not proof of a watertight source. Do not require a metric SDF teacher simply
because render-supervised reference extraction predicts a signed field.
Actual admission of open native sources under render-only Stage3 is still
OPEN; legacy closed-source gate not removed yet. Reference semantic schema
must be evaluated before mapping heterogeneous roles. Retain native normal,
depth, alpha, pixel-owner, source geometry, rig and weights independently.

## Next
Connect representation + NeRF decoder ancestry as one actual model and
native Stage1/2 trainer, then mesh training/phase handoff and coordinate
qualification. Mechanical H adapter must consume the same 240 carrier,
not modify reference reconstruction or add a parallel geometry model.
No product default changed. Dense training at 1.5M cells may exceed GPU
memory; native sparse training and checkpointed active-set policy unqualified.
Five fixture tests added; no real GPU, full checkout or Actions pass claimed.
