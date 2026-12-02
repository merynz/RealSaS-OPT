# Reference body refinement and appearance projection — 2026-12-02

Status: IMPLEMENTED_NOT_QUALIFIED. Factory freeze=false; training admission=false.
Reference: StdGEN++ IV-F, V-C (https://arxiv.org/html/2601.07660v1);
StdGEN f1b0c822689dc2539c774bb73090a67c66e2e766 refine/mesh_refine.py,
refine/opt.py, refine/remesh.py, refine/func.py, infer_refine.py.

## Body-only policy and execution
++ final system applies geometry refinement only to base body. Hair and cloth
retain direct high-resolution geometry. BUSTED additional roles are not
automatically classified as body or granted refinement. Body means qualified
reference face/body subset, cumulative level2. No automatic small component
deletion, no fabricated repair. Run before final rig, skin, UV or other
address-bearing mechanical binding. Any remesh invalidates old vertex and face
addresses; no nearest-neighbor guess is a mechanics transfer certificate.

Native continuous remeshing uses released MeshOptimizer from pinned opt/remesh
blobs (external checkout, not vendored), including edge collapse/split/flip
and moment transfer. StdGEN repository Apache2.0, ancestor continuous-remeshing
MIT; retain attribution and verify dependency rights/build before shipping.
200-step initial body stage LR.08 decay.995 edge lengths .005-.02 gain.05;
100-step explicit target stage LR.03 decay.99 edge lengths .0002-.005 ramp5,
remesh each step. These are released-source schedules or source defaults,
not unpublished ++ settings. Reference Eq15 mask and normal squared objective,
expansion term .1 from released body path. The exact loss reduction, raster
AA and normal encoding are candidate mathematical adapters, not bit parity.
Second stage reprojects normal targets after every remesh to avoid invalid
vertex addresses; released implementation refreshes at interval20 after
warmup5. This is a declared implementation difference, to compare with
reference refresh behavior before freeze. No pymeshlab smoothing, component
threshold pruning or final uniform subdivision wired into this increment.
These omissions must not be called reference parity.

## Appearance
Visible-face front-facing filter, vertex projection, alpha, view-angle
weighting and confidence accumulation. Source color weights
(2,.5,0,1,0,.5), squared cosine, confidence .2; normal weights
(2,.8,.8,2,.8,.8), linear cosine, confidence .1. View order is fixed by
the separately qualified camera receipt; not inferred from camera13.
Unseen/low-confidence color preserves original reconstruction field and
retains confidence evidence instead of treating generated completion as
observed source truth. This differs from released complete_unseen fill,
which must be evaluated separately. Output is vertex color, not UV atlas
or material decomposition. The current fallback is supplied by caller;
same-field binding and final texture atlas baking remain open.
ExplicitTarget is a candidate using projected normals and detached target
render; full reference renderer and schedule parity unverified.

## Factory and mechanics contract
Generated six 1024 RGB/alpha/world-normal views and orthographic camera
receipt, with exact tensor bytes and input mesh identity. Guidance comes
from generated Stage B level2, not new native supervision. Keep original
native render bank, geometric normal, material, UV, native mesh and skin
truth independent. Texture refinement is not a facial animation teacher.
The reference camera convention must be tested against real view ordering
and reference transforms. No wrapped image offset registration, source
GT injection or mandatory independent refinement teacher. Native appearance
for cloth/hair and accessories is retained; projection may be evaluated
without remeshing them. Do not approve a puppet without topology/role/
rig/skin/texture rebinding and appearance/deformation checks.

## Verification
Three targeted tests written, not run. Local git ls-remote still DNS blocked.
CPU workflow updated; no verified Actions result. Native torch_scatter and
continuous remesh, 1024 raster and GPU runtime not tested. No main merge.
Remaining: reference refresh/smoothing/visibility equivalence, actual
VRoid + heterogeneous canaries, UV baking/renderer integration, role-aware
release dispatcher, G1/G2/G3 representation comparison, Factory freeze.
