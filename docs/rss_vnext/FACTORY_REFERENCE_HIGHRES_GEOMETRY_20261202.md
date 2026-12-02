# Reference high-resolution geometry and V1 appearance scope — 2026-12-02

Status: paper-derived increment; not trained, not admitted; Factory freeze=false.
Source: https://arxiv.org/html/2601.07660v1 sections IV-B through IV-F and V-A.
Reference code for StdGEN++ is unavailable; do not claim implementation parity.

## V1 scope clarified by product owner
No facial animation or gaze control in V1. Keep facial geometry and high-quality
appearance in scope. The head reconstruction branch is not facial animation.
Keep ordinary texture reconstruction, multi-view backprojection, material/UV
authority and appearance fidelity. The separate video-diffusion facial texture
decomposition (brow/lash, skin/sclera, iris) is not a mandatory V1 teacher or
runtime dependency unless a measured appearance/geometry benefit justifies it.
Preserve native source texture information; do not discard useful evidence.
No text-to-character requirement. These are deliberate product scope distinctions.

## Geometry work
Eq.4/5 implemented in reference_signed_geometry_v1: negative coarse occupancy,
3x3x3 max dilation, nearest-neighbor upsample. Caller specifies vertex lattice
shape. Reference full-body nominal grid 256x256x384; head 180^3. Paper does not
specify exact coarse lattice or vertex-vs-cell counting convention. Reference
physical scale values are reported in V-A; reconcile with pinned StdGEN grid
coordinate convention rather than silently assigning a different full extent.
The proposal is not yet wired to extraction. Existing exhaustive scan and its
sign certificate are unchanged. A proposal-only path cannot claim exhaustive
coverage, and inactive vertices must not be treated as independently measured.

Eq.14 implemented as sum over unique directed six-neighbor sign-crossing
edges. Positive endpoint receives softplus gradient, equivalent to BCE target
0 after mapping negative sign -1 to binary 0. Paper writes sign -1 directly
as BCE target; binary conversion is our explicit interpretation, not a known
upstream implementation. Weight exactly 1e-4. Existing S-LRM Stage3 objective
consumes live semantic-equivalent signed field with opt-in role-set policy.
Policy is checkpoint-pinned and independently qualified in source receipt.
Dense lattice order verified; sparse adjacency not yet qualified. No gradient
on negative endpoints or exact zeros. Existing closed signed teacher gate remains
a legacy limitation, not proof that reference training requires watertight native
mesh. This regularizer can expand a surface even at a legitimate boundary;
no automatic application to every role, UDF or open source sheet.
No production default changed.

## Remaining gates
Full extraction bridge, fine-grid coverage experiment versus exhaustive scan,
actual high-resolution render/gradient performance, exact S-LRM reference
architecture and dual-branch training, head ROI teacher/camera transforms.
Native appearance teacher and head-specific render bank needed; no forced
face-part texture separation. G1/G2/G3 representation tests remain open.
Three regression tests added, not yet executed in whole repo. No Actions or
main merge. No actor preparation or admission. SDF/UDF decision remains open.


## Coarse-to-fine extraction integration increment
The paper Eq.4/5 proposal now runs inside RSSvNextFlexiCubesEvidenceBridge,
through explicit reference_coarse_resolution plus sparse_product_resolution.
Global coarse signed field determines occupancy; the selected semantic-equivalent
fine field is evaluated only on proposed vertices. Fine lattice coordinates,
shared cube/corner IDs, existing deformation and 21-parameter head and pinned
FlexiCubes operator are reused. Coarse/fine physical scale and parameter
normalization are still the existing BUSTED coordinate ABI, NOT yet the
reference scale. No new default grid is silently selected.
The compact adapter now has two mutually exclusive paths: exhaustive fine
sign certificate (unchanged) or research proposal with measured mask/sign.
Only cells whose eight vertices were evaluated are eligible; unknown points
are not treated as measured exterior. Negative points touching incompletely
sampled cells cause HOLD. The actual operator can still miss an entire
disconnected island. Proposal witness explicitly has no exhaustive sign hash;
it binds observed mask+sign, coarse resolution and evaluated vertex count.
It is not released through the product dispatcher. Inference only; training,
sparse halo and full coordinate parity remain open.

Analytic CPU diagnostic (standalone replay of paper mask/corner operators;
not repository-wide test): two spheres, coarse 4^3 cells, fine 32^3 cells.
125 coarse vertices; 8,000 of 35,937 fine vertices evaluated; 272 proposed
crossing cubes vs 304 exhaustive, 32 missed (small disconnected sphere).
This is a counterexample to automatic completeness, NOT evidence that the
reference fails on our real assets. Two regression tests added for this
counterexample and full-observation cell parity. Repository tests and pinned
GPU FlexiCubes not run; checkout still DNS blocked. No Actions invoked.

## Refinement correction from StdGEN++ IV-F and V-C
Reference final workflow selectively refines body only. Thin cloth and hair
use direct high-resolution meshes by default: the paper reports that extra
refinement can degrade thin geometry and cannot restore missing topology.
Preserve available normal/RGB/semantic render supervision for those layers,
but do not make a cloth/hair refinement teacher mandatory. For expanded
BUSTED roles (wing, equipment etc.), refinement eligibility is not decided
by analogy: validate actual need and mechanics. No mandatory component count
follows from this proposal. Existing refinement implementation is not changed
in this increment; final dispatcher integration remains open.
