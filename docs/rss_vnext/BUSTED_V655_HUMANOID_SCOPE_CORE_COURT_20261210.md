# V65.5 humanoid V1 scope and core court — 2026-12-10

User-approved product scope: eleven humanoid V1 actors. The base anatomy retains
bilateral arms and legs, allowing native auxiliary limbs, tails, wings, equipment,
and other authored control/deformation structure. SK316 Calypso is retained in
Extended Morphology research because its lower body is a tail instead of legs.
This is not an importer, geometry, or quality failure, nor permission to discard
any source data. No synthetic anatomical roles or silent supervision masks.

Humanoid V1 diagnostic queue: SK151, SK175, SK186, SK204, SK240, SK274,
SK290, SK332, SK363, SK365, U1027. Raw F00 diagnostic passes for all twelve
(including Calypso) remain recorded in preceding experiments. All admissions false.

Combined raw-source dynamic object action + exclusive chart + constant balanced
basis court: 195363 vertices, 24 clips, 419 states including default. Independent
FP64 source replay max 3.671e-15 provisional anatomical units; after FP32 vertex
cast max 1.264e-7. This is not an actual owner/binder execution or continuous
time proof. Anatomical calibration and final render qualification are pending.

The model's existing rotation-6D bind relation cannot be assumed equivalent:
Link SK332 max 0.0522202 anatomical units, Baron SK363 max 0.00155940. Reference
relative world action W(q) W(ref)^-1 is invariant to a fixed joint-local basis.
Sampled active-joint Gram deviations: Link 0.0510741, Baron 0.000726856, Hatssut
1.34732e-5, Valkyra 1.05086e-5. The existing 1e-5 frame threshold is unchanged.
All seven remaining actors have sampled reference-relative active Gram errors
below 1e-5; that does not imply all bind frames or local offsets pass.

Parent-local offset variation is independently measured relative to the actual
default reference, not inferred from inverse bind alone. All eleven actors
have nonzero sampled edge displacement; meaning and DOF support require review.
Hawley U1027 Object_9 (89 vertices) moves far from the body (source-space
center z=44.8372 in sampled state); classify and inspect the authored clip,
not silently crop, remove, or mask it. Pumpkin Knight ground plane remains in
source scope pending explicit scene/actor separation review.

Next: qualify reference pose and charts in real owner; resolve affine and
translation-capable mechanisms with AXIS/MIRA owners, independently render
and bind real Stage A/B, then check actual training objectives and gradients.
No production thresholds changed; no merge or admission authorized by this
diagnostic document.

## Scope expansion — user decision, 2026-12-10 UTC / 2026-12-11 TRT

The user explicitly reinstated four earlier candidates into the same V65.5
qualification queue: Little Astronaut (legacy__astronaut), Knight | Hand
Painted (48bf215c0588fbe9a34b; not Cartoon Knight or Pumpkin Knight),
Hitsugaya Toshiro (legacy__hitsugaya), and Hashibira Inosuke
(legacy__hashibira_inosuke). IDs must be resolved to exact immutable source
bytes and rights receipts before execution. The historical eleven-actor court
above remains unchanged; its results must not be extrapolated to these four.
Expanded queue: 15 new humanoid candidates plus Asuka regression baseline
(16 total). Calypso remains Extended Morphology, not a rejected asset.

Earlier diagnostic findings to reproduce: Astronaut has two unweighted
ancestor bind-scale concerns; Knight has an important non-root translation
control; Hitsugaya and Inosuke need native translation behavior preserved.
These are investigation leads, not qualification or grounds for exclusion.
Apply the same F00, independent replay, native-local TRS and affine bind,
reference/appearance/SLR, camera and learner contracts to all candidates.
No forced pose, graph or topology; no silent masks, threshold relaxation or
source leakage. Admission remains false until evidence is complete.

Execution order approved: actual-source TRS binder court; learnable bind
head and existing AXIS/MIRA codec/objectives; visual and mathematical
reference/Stage A/B qualification; actual forward/backward, compiler and
held-out replay; Asuka regression and actor-level admission; PR review/merge;
then V66 multi-actor representation court. Notebook execution is requested
from the user when required, with pinned code and immutable source inputs.


## Actual native TRS binder court — 2026-12-10 UTC

Pinned execution: 07001baf0d855333b9242aa45a70092c8f93267c.
Original eleven actor court:
https://drive.google.com/drive/folders/1gkk0DKFtG8hMhF_hH989yZz26MZQBdvS
Restored four:
https://drive.google.com/drive/folders/1q1JbQZ3wiRgskNFKm0PSuvo_lWQssmvK

All 15 executed actual F00 and native TRS candidate binder, 215980 vertices,
306606 triangles, 1162 palette action addresses, 52 authored clips, 899
sampled states including defaults; zero unsupported vertices.
Max FP32 replay error 5.22e-6 (Hawley) vs unchanged 2e-5 threshold.
Restored actors max FP32: Astronaut 2.926e-7, Hand Painted Knight 2.397e-7,
Hitsugaya 3.350e-7, Inosuke 3.282e-7. Their ZIP identities were confirmed by
byte hash against the previous pins; three in V5 humanoid acquired_sources,
Knight SK391 in hand-picked native inbox. The four initial HOLDs were path
resolution failures, not mechanics failures. No recursive Drive scan required.
All 15 remain diagnostic: provisional frame, no production reference/rights
qualification, no teacher admission, no continuous-time proof. Asuka regression
is separate and pending. Geometry diagnostic images are not final textured
renders or semantic attachment reviews.

## Bind owner implementation slice

Existing MaterialBindRelationHeadV1 is expanded from 9 to 15 chart channels
within its original surface/articulation codec ownership. Input context and
output projection share the same weights for the rigid and affine subdomains.
Native output is B's translation, 6D rotation, log positive scale and static
upper-triangular shear. B^-1 is realized by the already existing differentiable
bind operator. No animated shear channel, no new mesh, no new skin format,
no second TESSA/AXIS/MIRA architecture.

Native static losses measure area-weighted same-address vertex displacement,
bind translation, realized SO(3) basis, log-scale and shear. The new loss
function is a component, not yet the admitted native objective. Existing rigid
forward remains explicitly rigid while its old consumers are being migrated.
A failed affine realization must never silently dispatch to rigid replay.
Old checkpoint parameter shapes change; the explicit local-state lift
preserves the nine old rows/columns and initializes six affine residuals to
zero, but does not migrate optimizer state, frozen graph receipts or grant
stationary authority. No automatic checkpoint migration.

Remaining connection points (not completed by this slice):
- canonical teacher admission/encode_native_context, exact projected action
  graph and same-address ordering; bind target and reference local TRS teacher;
- reference local translation/rotation/scale decode in existing AXIS owner,
  chart origin offset and frame contract, no source input at generated decode;
- native_material_training_v1 objective, chain/authored pose losses and MIRA
  indexed replay; loss/gradient ownership and stationary metrics;
- generated/reference/observation/edit replay and compiler archive/runtime
  schema, including native affine bind and local TRS rather than rigid offsets;
- Asuka regression and actual source-free forward/backward on the 15 actors.
The rigid local-offset gate must not be relaxed to accept an affine actor;
the native replacement must check the actual TRS relation. No admission
until these owners are integrated and independently tested.
