# Hybrid scoped surface migration V3

Status: candidate field ABI implemented, NOT a released model or trainer.
Legacy product profile remains default. Do not silently activate this preset.
First97 native artifacts remain immutable. Compiler work on main is independent.

## Implemented

- RSSvNextConfig.for_busted_hybrid_candidate_v3(): distinct explicit candidate
  configuration, no mandatory native-component slot matching.
- Same IRIS triplanes and H; existing global UDF and IRIS field head (now
  closed-domain SDF for this candidate), new complement UDF and two scene
  scope presence logits. Presence reads fixed model-grid H, not source queries.
- Arbitrary loss-only normalized queries, exact receipt-bound masks and
  complete-partition distance consistency. Unknown != absent; no fake SDF
  for unknown or open surfaces. Presence is supervised only when admitted.
- Existing trainer and source-free proposal reject the new mode until their
  complete migration. New archives and trainer use the same full config
  digest; exact historical inference configs may omit the new false flag.
  No checkpoint compatibility for candidate. Historical trainer optimizer
  resume is not silently rewritten; explicit migration is required.
- Bootstrap objective is callable but not yet wired to managed First97 loader,
  generated-conditioning receipt replay or optimizer step. Caller must not
  use the field receipt as a generated-conditioning receipt.

## Evidence

Private GPU comparison: official pinned material-interface extractor at
256 yielded 97.69–98.95% area-sampled source coverage (one-cell threshold)
on four real character sources using exact global UDF. At 128 it crashed
after empty M3C on all four. Learned field, mechanics, orientation and
production admission remain unproved. The source data, exact actor names
and private paths are not included in this repository.

## Required migration, in order

1. Field bootstrap: independently admit canonical source distances and
   generated conditioning; actual optimizer/gradient test on shared H.
   For a signed scope require independently valid closed boundary; overlap/
   nested/uncertain cases must remain unsigned or receive proven scoped
   representation, not fabricated signs. Compare learned vs exact fields.
2. Isolated material-interface meshing worker (pinned external code only,
   license review before product inclusion). Preserve ordered region pairs
   and face lineage through coordinate transforms and postprocess. The
   region pair is geometric evidence, not SLR or mechanical identity.
   Guard empty topology and resource exhaustion. No silent merge_vertices.
3. Hybrid merge with FlexiCubes closed scope. Validate mutually scoped
   extraction and preserve all predicted support, no duplicate overlapping
   extraction or source-derived student topology. Use live-H differentiable
   vertex refinement; discrete interface selection has no autograd claim.
4. TESSA M0/M* surface incidence ABI, separate indexed connectivity,
   oriented sheet, presentation and mechanical addresses. Explicitly
   resolve/reject non-manifold incidence; keep compiler safety gates.
5. AXIS/MIRA and source court: replace native-slot bijection with typed
   source-independent surface support; exact native source samples remain
   loss-only. Preserve pose/skin/attachment supervision and ambiguity masks.
6. Joint trainer, managed phase launch, optimizer ownership, checkpoint,
   inference parity, raw evidence/Compiler and ProductProof migration.
7. Factory additive field/identity binder, independent admission of all
   First97 sources; no source asset pruning to fit a model capacity.

No production PASS or teacher admission from this commit.

## Interface incidence candidate implementation

`surface_incidence_v2.py` now implements a face-corner fan partition for
an extractor result carrying ordered region pairs. It preserves every
oriented raw triangle and exact parent vertex index, duplicates only
addresses at distinct interfaces/disconnected fans, and preserves
differentiability of the vertex gather. No source mesh or coordinate weld.
Same-pair >2-face edges, winding conflict, degenerate faces, duplicate
indexed faces and resource exhaustion are explicit HOLD. Multi-interface
edge and split-vertex addresses remain unresolved; the mechanical gate
rejects those candidates. This is not mechanical ownership inference and
does not resolve coincident independent sheets from a scalar UDF.
The GPU backend, actual region-pair retention through MIND postprocessing,
and shared-H scoped extraction/merge remain to be connected. No new
inference or training admission is enabled.

## Scope decision: preserve representation, remove mandatory native-slot bijection

The native indexed shell inventory, face/corner addresses, semantic roles,
existing AXIS mechanical taxonomy and MIRA joint influences are distinct.
No native component is deleted, merged, relabeled or capped to fit a model.
The mandatory one-slot-per-native-shell training dependency is the migration
target, not all component-conditioned representations. Dense per-shell
fields remain derivable if a qualified learning route actually needs them.
A coordinate-only field cannot distinguish exact coincident distinct
surface addresses; this is still open, not solved by UDF or interface labels.
Geometric chart junction evidence is not a new mechanical taxonomy or a
source teacher admission prerequisite. It may still block unsafe product
mechanics until the actual skin/constraint consequence is qualified.

`tools/truth_foundry/native_teacher_replay_v3.py` replays native face+barycentric
loss samples and exact sparse native joint influence rows, no neural slot,
student mesh, top-K or coordinate welding. It preserves the original
source files by hash; unknown skin remains unknown. Sample SLR remains
candidate-only. This does not qualify canonical frame, rights, signed
fields, model batch, geometry/skin identity at inference or product quality.
Private real-source CPU replay verified 16,384/16,384 known sample skin
rows on a 524-indexed-shell source, 33,325 selected triangles, XYZ replay
max error 6.63e-8. No native source data is committed.

Private cohort command (no GPU or source rerender required):
```sh
python -m tools.truth_foundry.native_teacher_replay_batch_v3 \
  "$NATIVE_ROOT" "$NATIVE_ROOT/TRAINER_GATE.json" "$PRIVATE_OUTPUT"
```
The output cache binds native receipt and operator bytes; each actor has
a separate HOLD or ready record. READY means numeric source target replay
only, not teacher admission. It is not yet a managed trainer adapter.

## Count-independent field decoder and optimizer bootstrap

The candidate retains an independent signed/unsigned conditional field decoder.
`query_sparse_pairs_v4` evaluates explicit point/field pairs with no fixed
semantic slot count or dense CxRxQ allocation. It does NOT generate field
contexts or qualify source-to-student correspondence. The legacy dense slot
query routes are forbidden in hybrid mode. No native identifiers are allowed
as inference inputs. Global field remains the initial reconstruction target;
separate fields remain representable, not a mandatory per-shell teacher.
The hybrid candidate checkpoint layout changes before first release.

`HybridFieldBootstrapTrainerV3` now calls the same factored, receipt-bound
generated-conditioning path as the existing structural trainer, then performs
a real field-only optimizer step with gradient checks. It does not require
M0/M*, signed scope when unknown, native shell slots, or a fabricated source
camera. This is not a managed joint trainer or a checkpoint resume contract.
Field admission still requires independently verified rights, canonical frame,
distance targets and generator receipt; native candidates cannot self-promote.

## Native scope evidence v4

Private CPU operator preserves the selected face IDs, exact original indexed
triangles, native shells and independent SLR candidates. Exact coincident
oppositely traversed boundary edges in the same primitive with compatible
skin support produce reversible seam candidates; unknown SLR is flagged,
not made known. Connected scope candidates are diagnostics, not proof of
manifoldness, signed volume, physical independence or automatic weld.
All selected triangles remain present, even in ambiguous junctions.
Three real-source replays verified 9,098/33,325/79,999 selected triangles
and 5/1,662/11 scope candidates respectively. Native counts are 549/524/12,908.
No asset bytes or identifying source records are published.

On-demand sparse UDF queries use exact AABB lower bounds and exact
triangle distances, preserve coincident distinct scopes, and never impose
a per-character field count. Bounds are replayed from source triangles.
Signed targets still require separate independently qualified volumes.
The private cohort command is:
```sh
python -m tools.truth_foundry.native_scope_and_replay_batch_v4 \
  "$NATIVE_ROOT" "$NATIVE_ROOT/TRAINER_GATE.json" "$PRIVATE_OUTPUT"
```
It reuses receipt-bound native samples, retains all HOLD reasons, and never
changes original source files or raises trainer admission.

## Global-only source bootstrap and literature closure

Missing signed evidence is neither an OPEN label nor absence. The
global-only loader keeps both scope presence values UNKNOWN and disables
both scoped masks. It accepts only independently canonicalized, admitted
query tensors; original native candidates do not self-admit.
The private cohort operator also independently probes the stored global
UDF against native triangles and records per-source numeric status.

Existing model has role-addressed body alignment, label-aware auxiliary
grounding, causal variable-chain AXIS, reciprocal hierarchical skin and
native posed-surface objectives. Retain these; no extra mechanical ownership
taxonomy. Direct predicted articulation-to-geometry decoder feedback is
not yet implemented in this migration. Do not claim that a shared H alone
proves that capability. First establish a field baseline; adding an
unqualified second rig latent or leaking teacher skeleton tokens into
geometry is not an accepted substitute. Full extraction, sparse student
context proposal/association, joint AXIS/MIRA trainer migration and
independent source admission are still outstanding. The new regression
exercises the actual tiny model's field-only optimizer, not a product pass.
