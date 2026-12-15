# Motion surface-relation retarget refinement V1

Status: bounded deterministic implementation candidate. Not an admitted product
retarget default, automatic source correspondence, learned model or real-asset
quality result.

## Research decision

- ReConForM (CGF 2025, https://arxiv.org/abs/2502.21207) shows that sparse
  surface descriptors and adaptive importance can make contact-aware optimization
  practical across morphology differences.
- MeshRet (NeurIPS 2024, https://arxiv.org/abs/2410.20986) motivates retaining
  spatio-temporal geometric interactions, rather than only skeleton curves.
- Spatially Adaptive Interaction Guidance (SIGGRAPH 2026,
  https://arxiv.org/abs/2605.19355) motivates reachable, semantically plausible
  target anchors instead of assuming a fixed correspondence is always valid.

These are research inspirations, not reproduced algorithms or imported weights.
V1 intentionally uses explicit correspondence and measured LBS only; no dense
interaction field or learned adaptive anchors are claimed.

## Implementation

Measure source reference-frame vectors from actual canonical source LBS, at an
explicit shared time grid. The target relation names bind independently selected
canonical target vertices and a reference joint. A declared positive reference
scale normalizes source and target vectors. Reference-frame consistency and
semantic equivalence are caller responsibilities. Distinct vertex IDs and
topologies are supported; no vertex-index correspondence assumed.

Starting from existing source-retargeted control tracks, optimize bounded local
SO(3) corrections over the whole finite key sequence. The objective combines
weighted vector residuals, deviation from baseline rotations and adjacent
correction differences scaled by time spacing. Use sparse finite-difference
Jacobian least squares with an explicit resource budget. Actual Mechanics FK
and the existing LBS implementation on exact anchor rows evaluate each candidate.
The anchor-only slice is computational, never an alternate canonical artifact.

The final candidate replays keys and midpoints against piecewise-linear source
trace vectors. Reject relation error, worse key RMS, protected pose drift,
segment length/scale drift and excessive correction steps. Preserve original
unselected tracks and materialize only existing selected FK controls. Receipt
binds trace, request, baseline and target parents. Source trace hash is
integrity, not independent source provenance or rights.

## Boundaries and next work

- Finite nonlooping clips, direct unlimited spherical FK, shared 2–33 keys,
  up to four editable controls and twelve named relations. No constraint/chain
  solver, source phase resampling, hinge/limit support or loop seam yet.
- Explicit source and target anchors are currently required, with scalar
  normalization and aligned reference-frame convention. A same-named relation
  is not automatic semantic or reachability evidence. Do not equate proximity
  with observed physical contact.
- This is a sparse vector objective, not full collision/penetration or
  all-vertex deformation admission. Product final contact and deformation
  courts must still run. Existing independent contact corrections cannot be
  combined via the new source-retarget API until a joint solve/requalification
  exists; do not keep stale contact receipts.
- Source measurement currently needs a canonical source puppet. Native GLB
  posed surface trace extraction, trusted source clip identity binding, semantic
  region anchor proposals and bounded adaptive selection are separate tasks.
- No production CAS/Go worker or UI changes; library preflight and product
  worker remain unchanged. Explicit API is available at the core source
  retargeter. Test is a synthetic differently proportioned mixed-weight pair;
  actual clip and character benchmark remains open.

Next: native source mesh/skin/clip trace extraction, per-relation normal/distance
and contact semantics, automatic evidence-backed anchor candidates constrained
to SLR/AXIS/MIRA support, joint contact and geometry refinement (including
loops), full deformation/penetration/native Graphics replay, real-library
cross-morphology comparison with a fixed baseline and artist review.
