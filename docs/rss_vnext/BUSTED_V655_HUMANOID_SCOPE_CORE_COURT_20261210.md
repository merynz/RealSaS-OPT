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


## Native AXIS reference readout / differentiable mechanics component

The existing AXIS JOINT causal feature at position event_index-1 feeds
the new native local reference readout (translation 3, rotation6d 6, log
positive scale 3). The existing FRAME event is an anatomical world-frame
descriptor, NOT the local native mechanical rotation. Do not overwrite its
meaning with the local TRS chart or use a polar projection of world shear
as mechanically exact local rotation. Native local scale is not static
bind chart shear. The pooled causal joint features predict one actor-level
output-origin offset, applied after the indexed LBS. Joint world positions
plus this offset must close against the separately predicted reference pivots.
The offset is a candidate gauge parameter, not an anatomical control or
a new vertex identity. Its identifiability and encoder conditioning must
be tested before stationary learning.

Unified config exposes material_native_local_trs_readout, disabled by
default, with an explicit serialized AXIS capability. The existing
native_material_training owner now exposes the reference mechanics
component using actual bind and AXIS heads and supplied predicted indexed
skin. Losses: static affine bind, local TRS, chart offset, reference joint
closure, predicted reference surface cycle and independent reference
surface error. Targets are detached at the model component loss boundary;
replay uses only predicted quantities. No source target matrix in decode.
This is not the admitted native trainer or a second model architecture.
Old rigid teacher admission and generated runtime explicitly HOLD if the
new capability is requested; no silent fall back to rigid.
A causal AXIS -> affine bind -> indexed LBS unit court checks backward,
target perturbation/no-source-leakage and wrong parent order rejection.
It uses synthetic data and predicted skin logits, not a full MIRA codec
or the 15 actual teacher records. CI must establish execution.

Open next: native reference target admission and shared encoder context
(including local TRS and actor-chart gauge); native canonical geometry
and AXIS structural/semantic frame separation; full native objective,
actual MIRA FSQ and sampled authored-pose replay, stationary state and
gradient ownership, generated/observation/edit runtime/Compiler
schema. Preserve all source address identity and keep old rigid checks
until their replacement is validated. Training admission remains FALSE.


## Native TRS record / encoder transport slice

Real Hand Painted Knight legacy source comparison (SK391, 48bf215c0588fbe9a34b):
restored4 binder 8001219a96a08c13375b94481fc43a8ac34fa1e89726caa84a749a5ae0409c9c;
4390 native vertices, 5654 oriented triangles, 53 palette actions, 18 states.
The legacy NATIVE_GEOMETRY triangles/native_face_ids match exactly.
The legacy NATIVE_SKIN primitive raw source_position times binder input_scale
equals the binder bind_vertices bit-for-bit. Raw decoded weights remapped by
explicit source node IDs into binder order equal binder dense weights exactly;
legacy normalized weights differ by up to 7.41234e-8. The legacy vertices_gltf
are posed world coordinates, NOT raw bind chart input: simply scaling them
produces a max component error 0.1880944. Applying the binder's world-to-reference
similarity to those world vertices instead yields max point difference 6.31e-8.
The old selected_face_ids contain 5316 of 5654 faces; no selection is allowed
to silently replace full native topology.

New tools/truth_foundry/native_trs_record_v1.py checks the externally pinned
candidate identity, exact dtype/array hashes, native vertex/face IDs, CSR
support and duplicate addresses, projected forest, unique state IDs and
sampled replay. An explicit F00 join checks raw source hash, raw chart scale,
all original addresses, native coefficients and exact palette permutation.
The witness uses the current NativeFaceLayerSamplesV1 ABI; FP32 source
coefficient casting is bounded without normalization. The reference model
dense LBS operator is independently invoked before transport, with the existing
2e-5 threshold and existing dense skin capacity limit. No legacy selected-face
subset, no inferred semantic labels and no guessed source identity.
All carrier labels, sample addresses and semantic/anatomical axes still require
independent review. No evidence is promoted by a numeric PASS.

The existing MaterialBindRelationHeadV1 joint input is now 30 channels:
15 static affine bind chart values, 12 local reference TRS values and 3
actor-chart origin values repeated across action rows. Same latent and
output head; explicit legacy rigid zero-padding and local-state lift updated.
Full native record encode routes to the original _encode_record_payload_v1,
not a new codec. A separate diagnostic entry point explicitly accepts the
pinned record and native witness, verifies vertex/face/skin/address equality
and requires externally supplied semantic frames (never a projected world
shear). Role and DOF labels are not produced by the binder.
The old admission remains fail-closed; the diagnostic API is not a qualified
trainer, stationary receipt, or production inference route.
Unit cases added to the existing F00/encoder tests; real full model execution
and fresh CI are pending. Next: complete the carrier/semantic/frame review
and wire the new record into the existing admitted geometry/AXIS/material
objective, with MIRA FSQ and authored motion losses. No admission granted.


## Core codec objective and authored reference-relative TRS slice

The existing material record reconstruction (including the original pointer
topology objective) is shared by the rigid and TRS diagnostic paths through
one internal helper. native_material_trs_diagnostic_objective_v1 runs the
actual coupled encoder/decoder, causal AXIS structural objective and the
existing MIRA source-FSQ hard STE fit, indexed skin/influence losses, affine
bind and local reference TRS losses. It consumes the pinned F00/chart payload
and exact diagnostic review fields (witness/skin/sequence/adapter/state IDs).
Those fields are consistency pins, NOT independent review authority.
This diagnostic uses a structural-only AXIS sequence with externally supplied
semantic frame values and no role/control/DOF claims. It intentionally cannot
train SLR/appearance/controls or grant production permission yet.
Native stage must be configured, FLOW frozen; old trainer admission remains
closed when the native TRS capability is selected.

Authored pose loss uses explicit local intervention commands:
T_pred(t) = T_pred(0) + (T_src(t)-T_src(0));
R_pred(t) = R_pred(0) [R_src(0)^T R_src(t)];
log S_pred(t) = log S_pred(0) + (log S_src(t)-log S_src(0)).
These are commands in the fixed native chart, NOT cross-actor retargeting or
a learned motion generator. Execution uses predicted reference TRS, predicted
affine inverse bind, predicted indexed skin, and predicted output-origin offset
once after LBS. Source inverse bind and source posed world matrices never enter
this replay. Source commands/observed target are detached. LBS at native triangle
corners precedes barycentric interpolation. No rigid chain intervention fallback.
The new loss is not a replacement proof of procedural edit/chain behavior.

Independent local NumPy algebra check on the actual Knight TRS NPZ:
all 17 authored states recovered from source reference with the relative
commands, max rotation component residual 5.55e-16, translation 1.23e-32,
log-scale 2.47e-32, max surface point replay error 1.16e-15. This is an oracle
algebra check using source parameters, not learned replay or execution of the
new repo objective. Exact fit/holdout state IDs must partition all non-default
states; no overlap; at most eight states transferred each objective step.
Holdout execution/report is pending (a split alone is not generalization).
Initial new loss weights are explicit provisional values, not calibrated.

Added full unified synthetic F00 -> actual material codec/AXIS/MIRA -> authored
loss backward test, including wrong state split and gradients to real owners.
Latest CI and local full repository execution not verified. No real actor
model training, no stationary/FSQ receipt, no optimizer run, no admission.
Next: resolve independent anatomical/semantic FRAME and full carrier review,
execute actual diagnostic objective on real actor records, inspect per-owner
gradients and held-out state replay, then bind reviewed native teacher authority
into existing production trainer. Preserve optional channels; don't turn the
structural-only test into the final factory contract. Compiler runtime remains
HOLD for native TRS capability.


## Real core execution diagnostic — 2026-12-10 UTC

Run: https://drive.google.com/drive/folders/1r6kqCpV0MqKGVvj_VV1gzNpdz1uvXc1C
Commit 0134d02f39a9c0c021636b205473f745a43c1d89, GPU. Targeted pytest 15 passed.
11/15 exact F00 rejoin and model dense LBS; 167896 vertices, 239216 faces,
839 actions, 12213 records. Max dense reference L2 3.39494e-7 (SK363),
unchanged 2e-5 threshold. SK186, SK240, SK332, U1027 HOLD at
F00_REPLAY_IDENTITY_DRIFT after archive and dependency checks; earlier binder
PASS remains historical evidence. F00 Python blob identical at the original
and new commits; actual differing identity field/array hash not captured.
Do not repin, relax or discard the four actors. Investigate field-level
identity determinism and preserve/rebind complete source evidence.

Physical axis normalization diagnostic: 787/839 orthogonal rows in 11 actors.
Hatssut 153/154, Baron 26/75, Astronaut 33/35. No semantic/anatomical
qualification, no substitution of polar-projected world frames.
Knight full selected V8 capacity profile: 610948802 total parameters,
137129925 trainable; forward/backward 29.52 s including actor preparation,
peak allocated GPU bytes 4676928512. Total 22 loss terms; authored-pose
gradient norms bind joint 11.5296, AXIS local TRS 76.1328, origin 10.4258,
MIRA latent 1.25634; all finite and nonzero. Full gradient inventory:
971 nonzero tensors, 20 connected zero, 120 disconnected. Some missing
routes are expected from absent optional supervision and stage policy, others
require later exact owner audit; do not infer complete gradient coverage.
No optimizer step, no holdout evaluation, no Asuka regression, no admission.

User reaffirmed sequence: Asuka-style full actor standardization (visual
AND mathematical), source/reference/anatomical/attachment/appearance/SLR
qualification, Stage A/B and actual teacher binding FIRST, then formal
forward/backward audit, independent actor fits, then shared learning.
This prematurely run integration diagnostic is useful only for engineering
debug; it cannot replace any binding or qualification gate. Return to
real actor standardization, starting from the actual source and manifest,
not another model fitting notebook.


## Binding-first return: F00 exact snapshot evidence and Knight scope audit

Reopened all four held actors' original TRS_TARGETS.npz and BINDER_IDENTITY
from the actual pinned court. Independently rehashed all 84 arrays (21 per
actor) and each full binder identity; no corruption. Independent NumPy
rotation6d -> local TRS -> parent-first FK -> stored inverse-bind -> CSR
LBS, all 293 states: SK186 18 states max L2 9.0022e-16, SK240 239 states
8.4427e-16, SK332 18 states 1.0981e-15, U1027 18 states 2.3106e-14.
This is an oracle check of the retained numerical record, NOT a new raw
source import, model execution or resolution of F00 identity drift.
The exact F00 call kwargs, source pins and code blob agree between the
two previous notebooks. Original F00 identity and raw arrays were not
persisted. Thus the exact historic differing field is not yet identifiable.
F00 hashes computed float matrices/gauges and raw arrays bytewise; BLAS/
environment precision variation is a hypothesis, not a proven cause.

Added native_f00_snapshot_v1.py with strict seal/read of full existing
F00 identity and all arrays, explicit expected SHA and field-level audit
(including byte equality vs numerical equality, dtype, shape and float
max abs difference). Tampering or foreign candidate ID fails. Comparison
never grants authority or replacement. Synthetic exact roundtrip / single
ULP difference / tamper test added; fresh CI pending. Do not rerun derived
F00 identity across unrelated environments as a substitute for retained
snapshot bytes. Do not auto-repin the historical binder.

Prepared CPU-only F00 standardization evidence notebook pinned to
f3fa9a14b2284e72c5ee4642d44389fdc2b53b1e. Exact 15 original archive
resolution paths, no scanning. Four HOLD actors first. Retains complete
F00 snapshots; on HOLD actors or mismatch, compare one/two BLAS thread
settings and independently replay actual authored glTF states using the
prior frozen frame and exact state IDs. Verify exact native face/vertex/
CSR/graph/weight addresses and old/new observed surface error, retain
both historical and recomputed identities; no automatic rebind/admission.
All 15 get full F00 snapshots and primitive inventory. No model, GPU,
optimizer or training. Output MyDrive/BUSTED_V655_F00_STANDARDIZATION_EVIDENCE.
Notebook syntax/format checked, Colab execution pending; local clone
network inaccessible and four archive IDs not exposed through mounted
folder listing, despite exact Colab paths having worked previously.

Knight actual old native truth reinspection:
old MANUAL_DECISION.json is a candidate review (frame_accepted=False,
pose_accepted=False, notebook_ready=False, teacher_admission=False);
old native geometry has all 5654 exact oriented triangles; 5316 host +
338 separate polearm faces. The polearm uses 699 distinct native vertex
rows, zero shared host vertex rows, every row has exactly one CSR influence,
weight exactly 1.0, original source node 159. This proves authored
exclusive source action, NOT contact/grip/attachment semantic truth.
Old selected_face_ids equals host subset exactly; old viewed 1024
textured REMOVE_HAIR, REMOVE_HAIR_GARMENT, ISOLATE_EQUIPMENT,
ISOLATE_GARMENT images do not show polearm. New full native geometry
projection with same face IDs shows the polearm at 0/45/90 degrees.
Old SLR labels: 2726 unknown, 92 garment candidate, 2836 equipment
candidate (including polearm); trainer_mask false for all 5654.
Do not turn unknown concealed body into invented anatomy or label
every armor surface as separately held accessory. Need independent
carrier/SLR/attachment review on full native scope, plus proper textured
renders with material alpha, independent frame and observation receipts.
Rights declaration CC-BY-4.0 LYRIST is present, independent review false.
No qualified teacher, no change to production training. Continue full
actor standardization before formal binding/fit.


## F00 snapshot recovery — 2026-12-11 UTC

Actual CPU run: https://drive.google.com/drive/folders/1ofuLAQn4KNb8hUtIam93d88gijS15Ffi
Pinned commit f3fa9a14b2284e72c5ee4642d44389fdc2b53b1e.
15/15 original F00 candidate digests recovered exactly; 0 HOLD, 0 repin.
All 15 recorded independent raw-address PASS. 215980 vertices, 306606
oriented triangles, 1162 palette actions, 126 primitives (15 unskinned),
70 materials, 94 images, zero unsupported vertices. Full identity, arrays
and receipt stored under each actor/F00_BLAS1. Four previous HOLD actors
also have F00_BLAS2 and field comparison: both thread settings equal the
original identity exactly. Historic GPU identity drift root cause remains
unproven; do not claim BLAS thread count caused it.

Independently downloaded complete F00 snapshots for SK186, SK240, SK332,
U1027 and Knight. Rehashed all 98 arrays, five identity JSONs and matched
their receipts to original pinned digest, all exact. For four previously
held actors directly compared retained original TRS NPZ against recovered
F00: exact faces, native vertex and face IDs, primitive owner, CSR indptr,
raw coefficients, source action node addresses after permutation, and exact
bind_vertices after original input scale. Thus original binder remains usable
with the recovered exact F00 parent; no automatic replacement required.
New four-actor binder recomputation observed reference/motion XYZ max L2
difference vs original = 0 for all four; recomputed binder digests differ,
retained separately. New maximum FP32 errors: SK186 3.40376e-7, SK240
3.89610e-7, SK332 4.85468e-7, U1027 5.22156e-6, all below 2e-5.
No model, optimizer, teacher admission. F00 source foundation restored;
next full reference/anatomical, full-scope textured appearance, carrier,
SLR and attachment review on actual actors before Stage A/B and binding.


## Binding-first actual Knight anatomical/reference audit — 2026-12-11 UTC

Actor evidence: docs/rss_vnext/evidence/v655/KNIGHT_REFERENCE_CANDIDATE_20261211.json.
Actual exact F00 snapshot, original pinned TRS arrays, prior manual body
group decisions, source node names/ancestry, original ZIP/dependency bytes.
Independently executed the existing notebook raw glTF evaluator on source
default and all 17 sampled clip states; old chart XYZ max L2 3.51084e-16.
All 19 A19 candidate anchors have native palette addresses and compatible
role ancestry. Chest is the source common shoulder parent (142); no
mechanical joint count reduction. Default reference is preserved, zero
reposing, not A-pose. Visual anchor overlay in full native 5654 triangles.
No independent anatomical authority minted. Using existing A19 calibration
formula in independent NumPy, 10/11 source chord ratios remain stable
under 1e-5 relative drift over those states; pelvis-chest changes .465655%.
For this diagnostic only exclude that chord from scale median, not
from anatomical landmarks. Scale 1.2680051947205828, proper rotation
det 0.9999999999999998. Threshold and edge choice provisional; do not
interpret a sampled clip as proof of legal DOF or future invariance.

Under old-to-new anatomical similarity, Q=R_new^T R_old and k=s_old/s_new,
fixed scalar gauge yields x'=kx, local t'=kt, root R'=Q R, nonroot local
R and logscale unchanged, inverse bind translation scales by k and
linear part unchanged, output offset=-R_new^T o_new/s_new. Exact
native addresses and weights untouched. Independent oracle experiment
on all 18 states max L2 1.61746e-15; FP32 matrix cast and accumulation
3.03811e-7 (not full FP32 model or new sealed binder). Existing production
frame/binder owner still needs to be invoked with reviewed inputs and
fresh independent source worlds/XYZ. No new binder identity authorized.

Actual unlit source textured diagnostic, all 5654 face UVs valid,
repeat/bilinear basecolor sampling and alpha MASK/OPAQUE, full native
scope, fixed common orthographic extent, four views 0/45/90/180.
Polearm visible in every view (4652/2786/8643/3540 pixels). Camera at
positive rotated Z gives back at 0 and front at 180 by visual inspection.
Keep camera front separate from A19 frame; no anatomy flip for image.
This is not final F08, normal/appearance or SLR evidence.

Weapon exclusive source node 159 is child of right forearm 156, sibling
of anatomical wrist candidate 157, not reparented. 18 sampled states
relative forearm/weapon max translation change 3.52e-16, max linear
Frobenius change 2.10e-8; relative wrist/weapon 7.14e-10, 2.16e-8.
Vertex-only proximity to right hand majority-skin triangles (176) is
misleading (.505102 source units). Subdivision 32 barycentric samples
on weapon native triangles within hand AABB + .1 source units give
fixed address witness weapon face 5549 bary [0,.34375,.65625] and
hand face 3151 bary [.49008021,.45249618,.05742361]; sampled distance
.0072175946--.0072175952 source units across all 18 states. This
is proximity/relative action evidence, not exact closest surface pair,
collision, contact proof or a production attachment. Do not assume
rigid wrist parenting or invent an anatomical axis from it.

Baron actual TRS default physical-axis normalization: 26/75 orthogonal,
max Gram residual .015043809; cannot use all world columns as SO(3)
anatomical frames. Still need independent role/semantic FRAME evidence
and unknown handling; never polar-project mechanical shear into
anatomical truth. Other actors still require full standardization.
No optimizer, training, or teacher admission.


## Binding-first reference owner integration and Baron actual audit

The existing native_trs_supervision_candidate_v1 owner now exposes
bind_native_trs_default_reference_candidate_v1. It calls the existing
A19 calibration/role-subset/reference-selection owners and the original
TRS binder; not an alternate pose solver. Review binds exact source state
world/XYZ/evaluator digests, role addresses and per-role evidence, selected
chords and evidence, visual evidence and explicit calibration-only review.
Default-only, no template edits, missing role stays unknown, all action
nodes/coefficients preserved. New candidate frame and state review are
pinned, no authority minted. Synthetic sheared world / missing-head /
tamper / insufficient-scale-support test added, not yet run against full
repository. New wrapper has not been executed on actual actors.

Knight: fresh independent raw source evaluator (exact evaluator SHA
7e943f90e6305973a7e26ae56de7867a27272fbc25940fb239e547355348b365)
on actual archive and all 18 states. Local isolated extraction of actual
original binder, native local TRS and affine bind Python files, each
verified by matching Git blob SHA; graph/validation/hash dependencies
copied into a minimal isolated harness (not full repo import).
Using previous A19 diagnostic frame, new candidate 980a2f6998b597dde55ecc6af72e23a124922367bd3a2f720442b3025f1556a6:
FP64 2.45209e-15, full FP32 factor/replay 5.49929e-7, all nine
discrete/weight fields exact and original source graph equality.
Separate new candidate identity and all arrays retained, old binder
not replaced. Candidate review prepared for actual wrapper invocation,
digest afeffd51415360a17b300dc72854a6ec49f55bb786ad9b8281dbc5e97ab25799.
Local artifact KNIGHT_ANATOMICAL_BINDER_CANDIDATE.zip SHA256
e68d54f76673cb39d6abf31db90696066276d60bce910f483644146303e92a76.
Evidence JSON KNIGHT_ANATOMICAL_BINDER_ISOLATED_COURT_20261211.json.
Local full clone still blocked by DNS. No qualified F07/teacher receipt.

Baron SK363: recovered legacy authoring JSON with exact pinned archive
SHA e1e810e744c001f4189a4779ed1a4ebd4eef1fd68dcf497feaab173b90477461
and full 91-node parent array equal to F00. Actual F00 and prior binder
used; original raw ZIP not available locally. 18/19 candidate anatomical
anchors, no ancestry conflict, visual three-view full native geometry
overlay. Head withheld: nodes 25/72 same source pivot, both positive
skin support (1148/116 vertices), no distinct supported head role yet.
All 75 actions retained. Four leg chords of eleven have sampled relative
drift <1e-5; torso up to 1.8222%, selected four-leg scale median
12.89643234621969 for diagnostic only; not legal-DOF proof. No reposing.
Reframe all 18 retained states FP64 max point L2 2.96257e-15.
World normalized-axis Gram residual remains .015043809 (26/75 orthogonal),
change after similarity 4.30e-16. Rotation-only hierarchy product is
proper SO(3) (2.89e-15 Gram residual), but neither the actual affine
action nor independently established anatomical frame/DOF. Do not use
it to auto-qualify semantic frames. Evidence BARON_REFERENCE_CANDIDATE_20261211.json.
Baron textured material rendering and raw evaluator rebind still pending.
Next continue full per-actor reference/appearance/SLR/attachment review,
and exact source-side binding; no model fitting until Asuka-style
standardization complete.


## Restored three actual actor reference audit — binding first

Fresh independent raw glTF evaluation, archive/dependency pins and exact
F00/old binder hashes for Astronaut, Hitsugaya and Inosuke. 462 total sampled
states, all 57 anatomical role candidates address native palette nodes,
zero ancestry conflicts. Geometry overlays visually inspected; explicitly
checked state/role indexing against F00 default pivot array to avoid NumPy
advanced-index axis transposition. Existing A19 frame formula, no reposing.
All native face/vertex/CSR/skin/graph fields preserved in rebind. Astronaut
all 11 chords initially drift 81.7%; actual source root node 7 has proper
uniform similarity factor .183000145--1 (relative singular-value residual
4.44e-16). Compensate ONLY for chord diagnostic, not motion execution.
Seven chord residuals <1e-5 after compensation; residual torso/hip variation
retained. Hitsugaya and Inosuke eight limb chords stable. No automatic
edge qualification, no mandatory shared pose or rigid invariance rule.

Both swords are detached in source default (visual and sampled distances).
Actual native hand-subtree and weapon majority-skin triangles, explicit
barycentric lattice denominator 3, 188 states each: Hitsugaya right-hand
default sampled distance 1.25954, min .00107653; Inosuke max across two
hand/weapon pairs default .176585, min .000729799. Minimum-distance state
alone is unsuitable reference selection: death/attack poses. Inspected
actual idle frames with source textures and chose first authored idle
sample as a provisional reference candidate (distances .00107681 and
.00111933). No inferred contact, no reparenting. Inosuke idle is bent with
swords near face; still needs full visual/occlusion and attachment review.

Existing TRS binder now permits explicit nondefault reference state ID
with external evidence pin; actual F00 default MUST remain first and
all states preserve order. The selected state drives static scalar chart
and reference_xyz. V2 candidate identity binds selected index, source
world and independent XYZ hashes; V1 default identity unchanged. Current
default-only reader rejects V2; no production path can silently consume
it. Fresh local isolated execution of same binder patch on actual idle
states: Hitsugaya 188/188 FP32 7.61602e-7, Inosuke 188/188 7.55780e-7,
Astronaut default 86/86 1.19962e-6. No full repo import or wrapper
execution. Source basecolor + alpha 420px diagnostic on all faces, three
views each; front candidate 180 in these chosen frames, no final F08.
Evidence docs/rss_vnext/evidence/v655/RESTORED3_REFERENCE_CANDIDATES_20261211.json;
local RESTORED3_REFERENCE_CANDIDATES.zip SHA in evidence, three complete
selected tensor packages and historical alternative JSONs, audit scripts.
Prior e818177 CI 2100 passed, 23 skipped, one synthetic fixture failure:
NumPy separated advanced indices reversed state/vertex order; fixed
85cfe65 with explicit palette-axis selection and shape assertion.
New CI not verified. Still require source/reference authority, remaining
10 actor reference audits (five have candidate review), full material/
SLR/attachment, selected-reference reader/receipts migration, Stage A/B
and teacher binding. No learning or optimizer step.


## Four retained actor anatomical transport audits — binding first

SK186 Ardeth, SK240 Kettle Samurai, SK332 Link, U1027 Hawley. Verified
all array digests of F00 and prior binder, exact original candidate receipts,
authoring archive SHA against diagnostic manifest, full source node parents,
native face/vertex/primitive/CSR coefficients and palette address remap.
No raw ZIP reevaluation this turn; retained actual source-evaluated states.
All 293 states independent NumPy FK and sparse LBS after anatomical chart
transport, including nonzero root translation. Full default geometry
projections and explicit skinned-extent diagnostic crops visually inspected.
Evidence FOUR_RETAINED_REFERENCE_CANDIDATES_20261211.json, local complete
V655_FOUR_REFERENCE_AUDIT.json and review images/scripts; not a new binder
or anatomical/attachment authority. 19 role candidates each, 8/6/10/8
sampled stable scale chords at provisional 1e-5 threshold. FP64 point
max 1.44e-15/1.73e-15/2.45e-15/3.48e-14.

Important correction to earlier chart-transport description: Q=R_new^T R_old,
k=s_old/s_new. Root translation transforms as kQ t, not merely kt; only
nonroot translations are kt. Original standalone diagnostic forgot Q on
root translation, caught by Kettle residual .19991; corrected and independently
replayed all 239 states, max 1.73e-15. Existing actual binder already uses
T@world before local factorization and does not have this omission.
Regression fixture now uses translated root and rotated anatomical frame;
fresh CI pending. Do not use diagnostic transport to repin source arrays.

Ardeth: upper-arm and forearm anatomy nodes 29/30/54/55 have zero direct CSR
support but exactly coincide across all 18 states with weighted twist nodes
49/47/74/72 (476/721/260/721 positive CSR entries). Native role graph and
skin-owner graph are distinct; no deleting zero-weight anatomical nodes,
no transferring skin or fabricating a new joint. Full source default shows
both weapon primitives; precise attachment review still needed.

Kettle: actual skin-bearing ankle nodes 87/95 (142/140 positive CSR entries)
are independent root-side control branches, six A19 ancestry conflicts.
Unweighted leg-chain endpoints 60/67 coincide approximately at default but
deviate up to .02588697/.01311681 source units over 239 states; no substitution
by those endpoints just to satisfy AXIS role grammar. Control nodes 86/94
are separate addresses with tiny but nonzero ankle position differences.
Existing calibration-only role review is the appropriate candidate mechanism
for roles 15/18, but no qualified receipt yet; keep full 90 action graph
and separately inspect constraint/control semantics. Kettle strict
role ancestry remains HOLD; frame transport itself passes.

Hawley: Object_9 (node 9, 89 native vertices, 98 faces) visually resembles
an arrow at default and during flight; explicit body and object zooms
reviewed alongside full scope. Centroid distance to skinned body primitive
11 goes .400776 -> 17.300159 old chart units at clip:0:t:1.6250000596046448.
Full extent Z 17.7487 versus body Z .726618 in that state; extent-driven
framing across all authored states would make actor tiny. Preserve the
geometry and motion; body calibration, reference camera and whole-scene
motion bounds are distinct. Arrow semantics remains candidate; no cropping
or deleting supervision to pass. No final textured render or F08 for these
four. Nine of fifteen reference candidates reviewed (one strict ancestry
HOLD), six remaining; four actual new binder executions from prior turns.
Production teacher admission remains false. Continue actor standardization,
not model fit.


## Last six retained reference reviews — full cohort candidate inventory

SK151 Pumpkin Lantern, SK175 Epona, SK204 Hatssut, SK274 Lizardman,
SK290 Pumpkin Knight, SK365 Valkyra. Actual F00 and prior TRS array
digests, source archive SHA in old authoring JSON, full parent arrays,
native oriented face/vertex/CSR/skin addresses and bind input chart
verified. All 108 retained authored/default states replayed after
independent anatomical similarity transport; FP64 max L2 respectively
1.22e-15, 4.69e-15, 2.96e-15, 1.81e-15, 3.01e-15, 3.23e-15.
Sampled stable scale chords 10/8/9/9/11/8 of 11 at provisional 1e-5.
Full multi-view geometry overlays actually inspected. No fresh raw
archive evaluation or new sealed binder for these six. All 15 actors
now have a first anatomical reference candidate review, not qualification.
Baron missing head role; Kettle ankles and Lizardman head have explicit
ancestry conflicts. Keep those native action nodes. Existing calibration-
only mechanism is a candidate for the conflicted role addresses, not
approval. Evidence SIX_RETAINED_REFERENCE_CANDIDATES_20261211.json.

Lizardman: head node 77 (duplicate 85) is a separate branch under source
node 5, not a descendant of neck 29/30; 4 A19 ancestry conflicts. Head
branch positive skin support 3707 vertices; 4838 majority-support faces.
Tail chain 67..70 (root parent 26), 1601 positive vertices, 1279 exclusive,
2615 faces all corners >=.5 aggregate tail influence. Visual support
matches head/tail; do not convert skin ownership directly to SLR truth.
No reparenting, no forced neutral, no deleting anatomical appendages.

Pumpkin Knight: Object_18 is exactly faces 17148/17149, vertices
10023..10026. Source material Ground, BLEND alpha factor .5103809789,
Ground_baseColor texture. All four vertices have weight 1 to node 68.
Motion delta max 1.3541e-5 old chart units. Full-scope geometric view and
explicit visual-only plane-hidden view inspected. Existing source scope
review excludes only unskinned, unhosted scene meshes; it correctly
refuses to remove this skinned primitive automatically. Need explicit
scene-vs-actor surface review and downstream supervision scope decision;
no F00 edit, no label of Ground as anatomy/accessory, no false empty
SLR target. Full original 17150 faces remain preserved.

Valkyra: two chest-hosted native wing candidate subtrees roots 92/113,
parent 27, 21 actions each; each has 1092 positive vertices, 1088
exclusive and 1642 all-corner majority-support faces; zero shared
positive vertices. Visual overlays match two wings. This validates
separate native appendage support but does not qualify biological
anatomy vs equipment, joint function, legal DOF or semantic SLR.
No A19 mapping of the 42 wing actions, no reduction of native rig.

Next: exact source-archive reevaluation and actual existing A19/TRS
owner execution on all 15 with frozen candidate role addresses/edge
selections and selected authored idle IDs for the two weapon actors.
Full reference textured diagnostic for all 15 (retain all faces;
report unsupported material paths and scene-scope cases), then review
appearance/SLR/attachment, exact selected-reference ABI migration and
teacher binding. No training or model execution. As of checked
ff38dde CI four workflows pass, current-mainline in progress.


## Full reference candidate CPU court — actual run 2026-12-11

Run https://drive.google.com/drive/folders/1w9GQWRUgP7VoUpTWvD8NkKhoLfJQ4U76
at 7de37d2071f61f18f3739ad925e40478078610e5. All five CI workflows
for this commit completed successfully (including current-mainline and
unified integration). CPU run 15/15 binder and 15/15 diagnostic render
PASS, no holds. 899 states, 215980 vertices, 306606 oriented native faces,
1162 actions. Re-evaluated previous observed XYZ max L2 exactly zero
for every actor. All report exact native graph and weights. Worst FP64
3.4865952660806204e-14 (Hawley), worst FP32 7.99119427988682e-6
(Hawley), below unchanged 2e-5 threshold. All 13 default candidates
use the existing A19/TRS wrapper, two authored idle candidates use the
A19 owner and selected-state binder directly (V2). New binder SHA
identities are separately retained; no historical parent repinning.

Independently downloaded four critical new tensor packs (SK240, U1027,
legacy__hitsugaya, legacy__hashibira_inosuke). Verified all 84 array
hashes, four full binder IDs, exact frame_evidence hashes, original
nine native discrete/weight fields, and reference_xyz equals the
selected state row. Original default remains first. Independent NumPy
FK/LBS over all 633 states max FP64 L2 respectively 1.80864e-15,
3.18880e-14, 2.56949e-15, 2.31022e-15. Kettle role subset excludes
ankles 15/18 from causal role targets, preserves native nodes 87/95;
Lizardman calibration-only head role 4 per run summary. Baron missing
head remains unknown. These are candidate reviews, not admission.

Visual review: downloaded all 15 four-view contact sheets and all
15 render/frame reports, inspected all 60 views. All contain visible
actors, no empty scenes. 180-degree side is visual front candidate
throughout; retain separate camera qualification. All 60 use all F00
faces, 384px basecolor/diffuse, alpha MASK/BLEND depth composite,
no lighting/PBR/normals or final F08. Pumpkin Knight shadow plane
visibly shrinks body framing and contributes partial alpha: 11371/17315
(65.67%) at 0, 11611/17315 (67.06%) at 180. Keep source plane until
explicit actor-scope decision, do not mistake shadow for actor opacity.
Epona large weapon near ground: attachment configuration needs review;
no automatic inference of detached or incorrect. Inosuke idle swords
obscure head, require deliberate reference/observability review. Hatssut
appendages, Valkyra wings, Hawley bow/quiver and arrow, Knight polearm
visible; physical class and attachment semantics remain unqualified.
Scale leave-one-out relative delta max Hatssut 11.98%, Epona 7.88%,
Astronaut 6.76%, Inosuke 6.70%, Valkyra 6.61%, Baron 6.30%.
These are sensitivity diagnostics, not exclusion rules. No frame or
appearance authority granted by the run.

Next binding-first: actual full-face carrier/component and membership
bounds evidence, reference scope (skinned ground), attachment addresses,
camera/appearance/SLR qualification. First resolve V2 reader and
reference-relative authored state policy before teacher binding; no
optimizer, no fit, no model execution. No new notebook needed for
initial review. All admission flags remain false.


## Knight F04 membership and selected-reference reader migration

Knight actual F00 parent 079d095dfeb69152c63f25f6a7126e3d44d9e48ce789518ad6340d3b5c500447,
actual full CPU court binder a28676a2b98339ff2919685ed30319c32a31478768bc4d117f4e2f86bbb043d8.
Rehashed complete F00/TRS arrays and verified source ZIP/scene/dependencies,
native face/vertex/primitive/CSR addresses. Rendered 44 individual primitive
isolates with source texture and alpha at four angles, inspected front and
side in the actual 44-row inventory sheet. Underlying node 52 is a complete
dark body/undersuit-shaped 2400-face surface; naked anatomy is NOT established.
Other worn armor/gloves/boots/straps/cape 2904 faces kept for dressed candidate,
not automatically full-only because of historical equipment label. Helmet
plume 12 faces has unresolved dressed membership. Weapon nodes 128..136
exact 338 faces, visually isolated polearm and previously verified exclusive
action node 159; full-only candidate. No fabricated under-clothing surface.

Existing F04 interval candidate input
docs/rss_vnext/evidence/v655/KNIGHT_F04_MEMBERSHIP_CANDIDATE_INPUT_20261211.json
has 44 exhaustive nonoverlapping source face ranges with per-range visual
evidence digests. Bounds [1,2] inner suit, [0,1] plume, [1,1] worn surfaces,
[0,0] weapon. All level review SHA values null. Independent NumPy and
isolated exact existing F04 function bodies (compile/replay/build) agree:
guaranteed counts 5654/5304/0, possible counts 5654/5316/2400, unresolved
per level 0/12/2400. Candidate SHA 89b622551a6c4c48940b7bf05a99b2886e66af946e89b7415e38cbadf83d64c3.
Tamper and overlapping-range tests rejected. All three level_valid false.
Four actual same-state/same-camera/extent 4-view interventions rendered and
visually inspected: full, guaranteed dressed, possible dressed, possible
anatomical inner surface. Last is deliberately NOT anatomy truth.
Subset local hit indices remapped to original native face IDs; no source
face deletion. This is not final appearance/F06 or Stage B. No physical
role/instance authority minted.

Raw indexed vertex-connectivity audit: 280 connected components, all
4390 vertices referenced, face labels deterministic in first native face
order. Hash a7495bf25e43a71404c58d6576c62858adc3a74afb885ec4cdbff9b656bc96e9.
This is NOT physical instance count or independently reviewed carrier;
do not automatically assign to the model's semantic component channel
or weld UV seams. Carrier layer/instance, qualified attachment and normal
appearance still open. Complete local evidence archive
KNIGHT_F04_MEMBERSHIP_EVIDENCE.zip sha256
0734a6c02421ebc19c51998abba5c9d5dbb2d903179b3b7385b976939bcc1a1d
contains individual front/side visual evidence, face decisions, arrays,
F04 receipts, same-camera interventions, scripts, selected-reference audit.

NativeTRSRecordV1 now explicitly reads both V1 default and V2 selected
reference records, verifies the externally pinned candidate SHA and selected
state fields, exact reference_xyz row, and all existing graph/array/replay
conditions. reference_targets reads the pinned selected index. Original
default retained at row zero; motion_state_ids excludes both source default
and selected reference (when authored). Diagnostic objective now checks
disjoint fit/holdout against motion_state_ids, not all nondefault states.
V1 backward compatibility maintained, V2 fields in V1 rejected; malformed
selected state and requested default/reference motion targets rejected.
Synthetic regression updated to include another valid authored state.
New repository CI not yet verified, production teacher admission still HOLD.

Actual new CPU court V2 records rehashed and independent NumPy relative
local command composition with exact extracted FK and affine-bind owners:
Hitsugaya binder ca7184f2c61bdd4a99d0895e0785f729676b4adb4598f12df832230b90c58aaf,
selected row 103, default/reference XYZ max L2 1.9923082256,
186 other authored states, relative replay FP64 max 2.66815e-15;
Inosuke binder 85901f5c0af5aeb49e4ceeea03e669a5102a29127820f0ac79e9f6a47b361730,
selected row 120, default/reference XYZ max L2 2.0633983418,
186 other authored states, relative replay FP64 max 3.07373e-15.
372/372 actual motion rows, no optimizer/model fit. This is numerical
oracle evidence, NOT execution of the newly patched full reader or
production binding. Continue actor-scope, carrier/physical SLR,
attachment, appearance and Stage A/B supervision before any fit.


## Knight native surface, F12 and directed attachment candidates

Existing F12 blocker found on actual Knight: material 2 carries
KHR_materials_emissive_strength, which does not change the scoped
baseColor/opacity parameter but was rejected by the material extension
allowlist. Added only this non-basecolor extension; unknown material
features still HOLD, no full shader qualification. Existing F12 binder
also compared raw bind vertices to the scaled TRS witness bytewise.
Extracted the existing exact F00/TRS source join into
verify_native_trs_source_join_v1 and reused it in the same F12 owner.
The optional native_trs_record parameter proves original source identity,
full native address/skin/graph join and exact common scalar chart.
Witness vertices must equal the verified FP32 chart cast. F12 mass
uses witness bind area times explicit quadrature fraction; UV and
effective opacity remain original face-addressed source quantities.
Legacy exact raw path unchanged. Provenance pins binder, chart scale
and selected state. Regression fixture with emissive-strength, a
0.5 input scale, area .125 vs .5, same RGBA and tampered chart rejection.
Full new repo CI pending; no manual workflow launch.

Actual Knight archive/dependencies and all raw F00/TRS digests reverified.
Independently read indices/UV/normal accessors from raw glTF buffer
bytes (including stride); exact native oriented indices and F00 corner
UV on 5654/5654 faces. Symmetric 3-point per triangle, 16962 rows,
each triangle's quadrature fractions sum 1. Vectorized F12-policy
formula vs independent scalar sampler of direct source corner UV and
decoded texels: max UV interpolation error 1.11e-16, RGBA 3.62e-14.
Linear RGB filtering then sRGB conversion, OPAQUE/MASK semantics;
23 of 36 plume samples alpha zero, other 16926 samples opaque.
Prior diagnostic sRGB interpolation differs max .01520, mean 5.59e-5
RGB; do not use diagnostic renders as F12 source truth. Source area
9.9830764561, FP32 witness chart area 6.2090065882 and quadrature
mass 6.2090065882, C=.7886401210; per-face area scale residual max
4.60e-8 due to FP32 vertex cast. All 16962 raw normal corners retained,
unit norm residual <1.4e-7, no normalTexture on this actor. This is
authoring normal inventory, not independent camera geometric-normal
render, F06 or final F08. Full repository F12 bridge not executed yet.
3-point quadrature is coverage candidate, not high-frequency texture
sufficiency or convergence. All authority flags false.

Actor-local carrier partition candidate explicitly addresses the same
44 visually inspected source primitive ranges: inner host surface 2400
faces, worn outer surfaces 2904, helmet plume 12, polearm 338.
Neither a universal SLR ontology nor naked anatomy claim. 280 raw
vertex-incidence components (8/65/1/206 by group), 2576 raw border
edges, zero nonmanifold edges/duplicate indexed triangles, all 4390
vertices referenced. Only 2981 exact unique raw positions even within
individual primitives: split seams/flat-shaded fragments must not be
treated as separate physical objects or physical hems. No incidence
weld authorized. 16962 FP32 barycentric witness-shaped samples cover
every face, no shared-index layer/component conflict; independently
computed bind XYZ max component error 1.60e-7. Actual witness/teacher
owner execution and incidence review still pending.

Revalidated fixed material address pair held face 5549 (mesh node 136,
component 278, source action 159 exact unit weight), holder face 3151
(mesh node 68, component 21). Barycentric weighted skin diagnostic
.9714277569 wrist 157, .0285722393 forearm 156. Native source parent
of weapon is 156, not rewritten. LBS-then-barycentric pair distance
in actual new anatomical chart .0056920859736--.0056920864724 over
all 18 states. Positive proximity and source mechanical action
evidence, not legal grip/contact or independent AXIS anchor event.
Do not submit NO_FACE or a fabricated anchor; indexed socket owner
requires actual reviewed source event ordering and face receipts.

Evidence docs/rss_vnext/evidence/v655/KNIGHT_CARRIER_F12_ATTACHMENT_CANDIDATES_20261211.json
and complete KNIGHT_CARRIER_F12_ATTACHMENT_EVIDENCE.zip, SHA
c3e549b87c11d09e4516862e7eae3c28326805cdab4ee6fcaea6e73639890594.
Contains source samples, carrier candidate arrays and namespace, raw
normal corners, attachment distances, scripts and two visual maps.
Next: actual repository carrier/witness/F12 execution and reference
render parity/SLR qualification, explicit source AXIS event review,
source rights/split, Stage A/B and production teacher binding.
No optimizer/model fit. All admission flags remain false.


## Knight selected-source F05/F06 bridge and independent ray audit

The existing native_reference_render_geometry_v1 owner now has
build_native_trs_reference_render_geometry_candidate_v1 (0724f0b).
It joins the exact F00/TRS record, external binder and frame-evidence
pins, selected source evaluator world/XYZ row hashes, original native
faces/primitive/material/UV, and existing F04 reviewed membership
candidate to the existing F05 source observation plan. No rigid
canonical geometry fallback. Cameras transport from anatomical to source
world through the same fixed similarity; selected reference state and
program evidence are explicit, no geometry/pose edit. Only geometric
normals and non-vertex-color source are supported by this bridge;
unsupported inputs HOLD. No qualification/registry output.
Scoped observation material_specs permits emissive-strength consistent
with F12 (db3d647). Regression (9bb15c2) covers actual existing default
and authored selected state reader, F05 plan replay, withheld levels,
projection invariance and foreign selected source state rejection.

Actual Knight raw archive/dependencies and F00/TRS/frame hashes
reverified. Fresh independent evaluator on all 18 states: default
world and default XYZ exact historical hash match; whole sampled
world/XYZ bank hashes differ in this local environment, maximum
anatomical XYZ component difference 7.77156e-16. Do not repin
historical whole-motion identities. F05 uses exact selected state
bytes, not numerical-equivalence substitution.

Local independent 512x512 six-view pixel-centre raster of actual
5654 native faces with explicit camera bases, linear color texture
filter, source MASK/OPAQUE, material doubleSided, and oriented
triangle normals (not authored smooth normal equivalence). 650077
geometric ray hits; every hit reprojects with max abs 1.51601e-13.
Independent 3D Moller-Trumbore ray test on 2400 sampled pixels
(300 foreground + 100 background per view), 8793 compared hits,
zero hit-set mismatches, max barycentric 4.05231e-13 and depth
4.44089e-14. Unit normal error <=4.44e-16. All six RGB/normal
pairs visually inspected. Alpha equality is BY CONSTRUCTION in this
diagnostic, not independent renderer/footprint parity. No final F08
or Stage B authority. Diagnostic report SHA a39364d9aa1b19ec0106a3866863745db8be98eb108658110634cac645552eb8,
visual SHA 00e69ccfca954cc856594ce304cdccef8b797e1e2e2b2f547915befa4d9c1db2.
Full local clone remains blocked by DNS and bpy absent.

Prepared BUSTED_V655_KNIGHT_SOURCE_OWNER_CPU.ipynb pinned to 9bb15c2,
notebook SHA 7f1bfb3a8bd238377f275504ff170ced006cde3e7de392aebc1736adfb50b85e.
Contains existing exact Drive F00/binder paths, embedded separately
hashed actual reviewed carrier and F12 sample arrays. Executes actual
current witness, dense LBS, two V2 readers, exact selected source state,
F12 appearance bridge, F05 plan and F06 ray owner; only level0 candidate
is enabled with actual visual evidence. Peeled levels remain WITHHELD.
Actual existing Blender RGB/normal owner and F06 observation measurement
execute only if bpy is installed; otherwise explicit BLENDER_RENDER HOLD.
No substitute pixels, no manual workflow or optimizer/model execution.
Syntax/nbformat validated; Colab execution pending. Output
MyDrive/BUSTED_V655_KNIGHT_SOURCE_OWNER_COURT. No authority granted.
Next after source-owner execution: resolve independent renderer parity,
actual role/frame/attachment evidence and production binding. Do not
turn geometric ray/normal diagnostics into full Stage B supervision.


## Actual Knight Source Owner CPU court — 2026-12-11

Run https://drive.google.com/drive/folders/1njrDUS6NHh8F6LMM5_ygCFY04ssQuv50
at 9bb15c22df03c9755df3c9dd74dab3fb897614ff. Five candidate stages PASS:
WITNESS, V2_READER, SOURCE_STATE, F12, F05_F06. Blender only HOLD
(ModuleNotFoundError: bpy). No model execution, optimizer or admission.
Actual native witness SHA 6bd91dd69d22132a65b66c8cdf2dac42eb9123b35de60a4612c4514a0949a7af,
16962 samples, exact sample XYZ, dense reference LBS max L2 3.328324463e-7.
Both V2 readers PASS, Hitsugaya row103 and Inosuke row120, 186 other
authored motion states each. Selected Knight source world and XYZ exact
historical pins, chart residual zero. Actual F12 candidate
ecfa739b1ba037175fba022b972c95475ed62e6858a96aec40e9d43d2fd2d52a,
16962 samples, quadrature mass 6.209006588160322, mass error zero.

Downloaded actual F05/F12 and all six F06 NPZ artifacts. Independent
NumPy/hash audit of selected world/XYZ, F05 base and geometry hashes,
F12 target and UV/quadrature hashes, actual RGBA vs independent sampled
RGBA, recomputed FP32 witness area mass, and all ray CSR addresses.
All tested pins exact, RGB/UV/mass differences zero. F05 plan
b695839ac8b8c5356584da054eac43cdb07084324e84e43d3e185806647886a4,
only full level render candidate, two peeled levels withheld.
650077 total hits (110891/111462/105552/110891/105552/105729),
all independent local diagnostic counts equal. All stored hits
replayed independently, max coordinate residual 1.318042897e-13,
zero recorded depth ties or parallel uncertain pixels. This is not
pixel-footprint or independent renderer parity. All flags false.
At 41f17e6 four CI workflows pass, mainline in progress.

Prepared render-only resume notebook BUSTED_V655_KNIGHT_BLENDER_RESUME_CPU.ipynb,
SHA256 985b1c93d40ae9caf3ea1208ad082ab987984112e09d1cf5a4d1616d7a409629.
It pins actual prior output files and exact repo commit, installs scoped
Blender 4.5.17 in separate CPython3.11 runtime, reopens source bytes
and existing F05 plan, invokes existing Blender RGB/normal and observation
ray owners. No repeat witness/F12/binder/model/optimizer. Syntax checked
including child worker; runtime setup and render not yet executed.
Fresh runtime may require substantial download. Outputs
MyDrive/BUSTED_V655_KNIGHT_BLENDER_RESUME_COURT. Candidate only.


## Cohort-wide execution correction and actual Blender resume

Sir explicitly requests channel-wise execution across all 15 actors,
not serial completion of each actor. Knight was a useful owner debug,
but no further single-actor notebook as the default execution unit.
Keep distinct per-actor channel PASS/HOLD/MISSING and continue other
actors; no silent exclusion, no premature fit. Next whole-cohort
surface inventory/appearance measurement -> visual carrier/F04 review
-> witness/F12 binds and observation renderer across cohort -> AXIS
role/frame/attachment -> Stage A/B and teacher binding. Preserve existing
Knight results; repair only affected channels on failure.

Actual Knight Blender resume at 9bb15c2:
https://drive.google.com/drive/folders/1lsb9r4hTA32zVTr_7RrOR7aHZMufI8iu
runtime PASS, Blender actual RGB/normal candidate PASS, six views.
Downloaded all 12 PNGs; exact receipt SHA and image hashes verified,
contact sheet visually inspected. Projection max 2.8927643e-7.
650077 geometric hits; alpha mismatch zero in all 6 views. 137276
foreground pixels, 6623 without centre hit, 122298 opaque centre
candidates; no claim of footprint truth. The remaining 14978 foreground
pixels without opaque centre candidate are not negative supervision.
Normal transport, transmittance and Stage B qualification remain false.

Actual independent local audit of all 15 retained F00 identity JSONs
and complete array hashes; 306606 faces, 126 primitive ranges, all faces
have UVs, zero raw zero-area faces. 6919 raw vertex-incidence face
components and 113760 boundary edges. Raw components per actor:
SK151 187, SK175 1734, SK186 263, SK204 410, SK240 1074, SK274 646,
SK290 63, SK332 93, SK363 369, SK365 192, U1027 280, astronaut 264,
Knight 280, Hitsugaya 620, Inosuke 444. Epona has two duplicate
indexed triangles and two nonmanifold edges; preserve exact addresses,
inspect instead of claiming physical open-hem authority or deleting.
34 material normalTexture entries. SK274 and SK363 use
KHR_materials_pbrSpecularGlossiness; current F12/observation owner
correctly holds rather than equating diffuse and metallic basecolor.
Other 13 material extension inventories are within F12 allowlist,
not yet full source/material capability proof.
Local cohort inventory JSON SHA d2ee57ef9b89ba11806c750a4f279984929630912c1f62168beaabecf1014660.

Prepared BUSTED_V655_COHORT_SURFACE_CPU.ipynb pinned to 6d11bc6,
SHA256 7a222bd0ad0905e473a65f4f95bdaec400dd5b737461d0d3619d19e3ca66d526.
All 15 exact F00 and new reference binder pins, no dataset scans.
Reopen source archives and exact source/dependency/face/UV addresses,
existing source join/reader, per-primitive native incidence and skin
owner inventory, 3-view isolated source-textured atlas of every
primitive (including oblique for planar geometry), F12 independent
raw-accessor point sampler vs actual F12 evaluator, original face
quadrature and chart mass, observation capability report. Each channel
records independent HOLD; no auto carrier/SLR or physical hem labels,
no fake witness, no training. Existing reference render not repeated.
Smoke-tested independent sampler on actual four restored archives
(64977 samples, exact UV vs prior F00; Knight RGBA vs retained
independent scalar output max 3.62488e-14); actual Knight primitive
three-view atlas smoke passed. Syntax/nbformat validated. Full 15
actor execution pending; F12 measurement is not teacher witness
binding. Output MyDrive/BUSTED_V655_COHORT_SURFACE_COURT.


## Actual cohort surface court and targeted gauge-schema repair

Run https://drive.google.com/drive/folders/1UfrfPtzu-Vgensuokf8LZH9Lglj17joE
at 6d11bc6. All 15 source joins and surface inventories PASS. Six
(SK186, SK204, SK240, SK332, SK365, U1027) raw source, primitive atlas,
F12 point measurement and observation capability PASS. Their 119925
faces / 359775 three-point samples: independently sampled RGBA and UV
max abs difference zero in all six run reports. Downloaded all six
atlases and examined all 30 isolated primitives. Hatssut twin weapon
primitives, Link sword/shield and separate eyes, Valkyra wings and
weapon, Hawley bow/arrow and head/eye surfaces visibly identifiable.
Atlas inspection is not physical role, attachment or F12 witness
authority. No full production carrier labels minted.

All nine other RAW_SOURCE HOLD receipts have exactly the same notebook
KeyError 'raw_primitive_vertices' (not source hash or numerical drift).
Notebook incorrectly assumed the extended object-action gauge fields
on every F00 snapshot. Actual six extended
NATIVE_OBJECT_ACTION_CHART_DIAGNOSTIC_V1 records store
raw_primitive_vertices and primitive_source_to_common; nine
COMMON_RAW_MESH_LOCAL_LBS records store source mesh-local vertices
directly as bind_vertices. Corrected notebook with explicit gauge
dispatch, strict field presence/absence and unknown-gauge HOLD.
No approximate fallback, no altered source pins.
Executed corrected dispatch on all 15 actual retained snapshots.
Reopened all four locally available restored raw archives, verified
scene/dependency pins, exact raw position, oriented triangle and UV
addresses: Astronaut, Knight, Hitsugaya, Inosuke PASS. Remaining five
raw archive reruns require Colab.

BUSTED_V655_COHORT_SURFACE_RESUME_CPU.ipynb SHA256
bd657443b8e3edd10b734d1ef9b94822dc4c0f1b3fe02ddc4450538a4d0e6a74.
Same repo commit and original source pins, only retries the nine
schema holds. Retains prior six PASS reports by explicit pinned
RESULTS.json and artifact path (not new execution), reports full
15 cohort with artifact_root per actor. Outputs
MyDrive/BUSTED_V655_COHORT_SURFACE_RESUME_COURT.
Notebook syntax/format validated. Lizardman/Baron specular-glossiness
remains deliberately unsupported in F12/observation; separate visual
diffuse diagnostic atlas can proceed. No model, optimizer, teacher
admission. Next complete cohort visual membership/physical carrier
review, F12 typed workflow handling, existing witness binding and
render bank. Do not revert to one-actor execution.


## Cohort surface resume and first all-actor F04 membership review

Actual resume court https://drive.google.com/drive/folders/1inhtJDLvBbF9kAVy5v_fezQx4cco3lxY
at 6d11bc6; retained six prior successful actor reports, retried nine.
15/15 exact source join, raw source verification, surface inventory and
primitive atlas. F12 measurement and observation capability 13/15.
All thirteen measurement reports have zero UV/RGBA difference:
235430 native faces, 706290 three-point samples. No F12 witness
qualification implied. SK274 and SK363 actual HOLD receipts confirm
required specular-glossiness extension. Their already retained F00
typed material-workflow evidence identifies DIFFUSE_RGBA rather than
metallic-roughness BASE_COLOR. Do not remove required extension or
relabel diffuse as qualified basecolor. Keep these actors in other
channels; a deliberate typed appearance decision is still needed.

Reviewed remaining nine primitive atlases (96 primitive rows) in addition
to prior six (30); Knight retains its previous 44 individually reviewed
ranges. All 126 native primitive ranges now have provisional F04
membership bounds, not physical role or instance authority. Each range
pins the actual atlas, source/binder identity and explicit visual decision;
mixed surfaces retain [0,2] where needed. Rechecked complete source
identity and face order, all ranges cover exactly 306606 faces; compiled
and replayed all 15 via isolated exact existing F04 function bodies
(previously copied from ac2184a), independently counted NumPy intervals.
No full repository F04 execution yet. All level_review_sha256 null
and all level_valid false. Candidate counts:
level 0 full SOURCE (not necessarily qualified actor scope) 306606;
dressed guaranteed 152861 / possible 279206 / unknown 126345;
anatomical guaranteed 18419 / possible 245159 / unknown 226740.
These are bounds on retained native surfaces, not completeness of
unobserved anatomy. Pumpkin Knight scene-scope HOLD retained (2 ground
faces, full source level includes them, not authorized actor scope).
Epona separate visible skin, eyes/teeth, garments/hair and unclear
ornaments; mixed primitives on Link, Hatssut, Inosuke, Hitsugaya and
Valkyra require finer native face review. No source edits or invented
physical carrier labels. Candidate identity pins and complete decision
evidence in local BUSTED_V655_COHORT_F04_REVIEW.zip
SHA a729c9d9358b3814bdf34464f08973059b43b0c856c76f364f4da3a1d1b9a7a2;
embedded COHORT_F04_CANDIDATES.json SHA
153a3a72f1723a8e805df12c3b813ef7cf8f7478a13f726c2ab1be049155e94b.
Existing Knight F04 identity unchanged.

Prepared BUSTED_V655_COHORT_F04_CPU.ipynb at 6d11bc6, SHA
9c89bc85cef468eb44b4a6dd04d58ec188e60d099690692f93ecf2a45f4b1a0a.
Exact pinned combined results, atlas bytes, F00, TRS binder and
embedded review candidates; actual F04 owner compile/replay; render
five membership-bound interventions using same full vertex framing
and existing source diagnostic renderer at 256px, deduplicate identical
face selections; empty bound explicitly marked (not absence truth).
Retains exact native selected face IDs. All 15, channel-specific holds,
no repeat F12 measurement or model execution. Syntax/nbformat validated,
not yet Colab executed. Output MyDrive/BUSTED_V655_COHORT_F04_COURT.
Next inspect intervention visuals, resolve mixed carrier/SLR membership
and source scope, then actual cohort witness/F12 and RGB/normal banks.
No qualification or training granted. At c81bb24 four workflows
successful, mainline in progress.


## Actual cohort F04 court and mixed-primitive weapon refinement

Run https://drive.google.com/drive/folders/1w3yxVRuOxyjuS3opeIgzSpnXsrleZ7wc
at 6d11bc6. SOURCE_JOIN, F04_OWNER and INTERVENTIONS all 15/15.
Downloaded all 15 identity, selection, bounds and intervention reports
and contact sheets. Independently verified 15 F04 candidate digests,
all 306606 ordered face addresses and bounds, all 75 native subset
array digests, and original local candidate equality. All level_valid
false. Visually inspected all 15 five-bound, three-view contact sheets.
Epona separate anatomical surface is visible; many other actors' lower
anatomy bounds consist only of small eye/face parts or are empty, not
adequate full anatomy observations. Hatssut, Link, Valkyra, Hawley,
Hitsugaya and Inosuke mixed primitive membership remains largely
unresolved. Pumpkin Knight scene ground still in full-source extent;
scope HOLD remains. Do not turn the lower bound into a peeled teacher
when the upper bound differs, nor infer missing concealed anatomy.

Actual mixed-primitive refinement in two restored raw source archives:
rehashed full F00 and selected binder arrays and immutable glTF/texture
dependencies. Selected original faces only when all three vertices have
positive support exclusively in the named authored action subtree
(no near-weight cutoff); reviewed three textured isolation views per
group at selected reference. Hitsugaya node 46 exactly 106 sword
faces -> [0,0], node 22 exactly 66 scabbard faces -> [0,1], dressed
inclusion still unknown. Inosuke nodes 34/35 exactly 1162 and 50/51
1182 sword faces -> [0,0]. Visual isolation shows weapon surfaces
without obvious body contamination. Not source skin proxy alone.
2450 fewer unresolved dressed faces, 2516 fewer unresolved anatomy
faces. Cohort unknown counts now 123895 and 224224, respectively.
All source face rows preserved; full-level candidate 306606 unchanged.
Refined bounds compiled/replayed in isolated existing F04 bodies,
original candidate IDs retained as parents, no level authority minted.
COHORT_F04_REFINED.json SHA b952f198481f21a94fe68ea9896be27841fe02f7aada5a789458953a583c7746;
full evidence ZIP BUSTED_V655_COHORT_F04_REFINED_EVIDENCE.zip SHA
5b857220ebe1716097244e8575dc025935ca51d75979d28bf7f58d1e3dda1a2b.
No automatic carrier role assignment, no reparenting, no grip proof.

Prepared BUSTED_V655_COHORT_OBSERVATION_CPU.ipynb at 6d11bc6 SHA
5d666570ea5f85eb27afc40b4b91e769d2916e2d228abcb5412aed12cb004d8b.
All 15 exact source/binder/F04 parents, embedded reviewed refined F04
ranges. Independent exact selected world/XYZ reevaluation (selected
authored IDs for V2), anatomical-space cameras transported by existing
F05 bridge, actual existing Blender 4.5.17 RGB/geometric-normal
renderer and F06 ray owner at 512px six views. Knight prior render/ray
receipts and 12 PNGs pinned and retained, no rerender. Eleven remaining
material/scope-capable actors attempted; two spec-gloss material HOLDs
and one scene-scope HOLD explicitly retained. Per actor independent
render/ray failures and output logs. Full source level visual candidate
pin only, peeled levels withheld. Syntax, child worker and notebook
format checked; camera frustum and proper basis tested on five actual
locally available new reference charts, all inside. Full Colab run
not yet performed. Output MyDrive/BUSTED_V655_COHORT_OBSERVATION_COURT.
Actual F12 witness binding remains blocked by unqualified carrier
namespace: native witness requires reviewed per-face material/part
mapping and component consistency; do not substitute raw primitive IDs
or SLR interval classes as semantic labels. 13 independent point
measurement passes retained. Continue cohort-wide carrier refinement
and typed spec-gloss appearance decision, AXIS/attachment and production
binding; no model or optimizer.


## Actual cohort Observation Court — 2026-12-11

Run https://drive.google.com/drive/folders/16gAGWlxeKAV_Or0jefmPImU1zL9XxlF7
at 6d11bc6. 15/15 exact source join and refined F04; all 14 attempted
selected-state reevaluations pass, Knight retained prior evidence.
11 new actual F05/Blender/F06 passes, plus Knight retained: 12/15.
No unexpected execution failures. 66 new RGB and 66 new normal PNGs,
all alpha mismatch counts zero. 10,448,553 new geometric hits,
11,098,630 including Knight. 11 new renderer receipt digests verified
against F06 receipts. Max reported geometric/renderer-stack replay
2.18381e-13 (Hawley), camera projection error 4.35671e-7 (Inosuke).
Downloaded and independently verified SHA256 for 44 actual front/right
RGB-normal PNGs (four per new actor); all 11 visually inspected, visible
actors, weapons, wing and other appendage surfaces, no empty scenes.
Other 88 new images not individually opened in this turn. No PBR or
normal map truth asserted; geometric oriented normals only. No pixel
footprint, transmittance or Stage B qualification. For the 11 new actors
2,823,025 foreground pixels, 102,255 without render centre hit,
640,602 without OPAQUE-only centre candidate. Hitsugaya both source
materials BLEND, all 255,659 foreground pixels without opaque centre
candidate; Hawley 185,906 of 200,549 likewise. Do not use these masks
as negative labels. Native ray addresses retained; transparency and
finite pixel footprint require independently measured evidence.
Remaining HOLDs: SK274/SK363 required specular-glossiness material
capability; SK290 explicit scene/actor scope review (two skinned ground
faces). All still retained in source/mechanics/F04.

Extended existing F05 source observation policy (8d4d247, 9c95d71,
bf01f18, 1257571, 81b21ca) with a distinct
GLTF_TYPED_DIFFUSE_OR_BASE_COLOR_LINEAR_RGBA_PARAMETER_V8. On typed
required material candidates, existing raw workflow validator is invoked
on immutable glTF and exact workflow SHA must match the F00 pin.
Source diffuse factor/texture is selected directly, not metallic
basecolor conversion. Old observation identity unchanged for the base
policy; no repinning of successful renderer receipts, new renderer
code pin used for new jobs. Propagated policy through TRS F05 bridge,
Blender adapter and F06 measurement; added regression of explicit
diffuse-vs-basecolor, wrong workflow digest and nonmaterial required
extension rejection. Source authoring JSON for SK274/SK363 checked
against their exact F00 materials/textures/images; all equal, required
extension is SG only, five diffuse material entries use supported
repeat/linear sampler settings. Workflow pins respectively
42789a45e6e4d751f3dafb41aec69fac7274f1894cec7eb8ac99e407d8bbe040
and 29686b13fec33406ad6c903743d0aaf8151ff298c3c3a9c80db70bfa4ac0c665.
Actual new typed render and regression CI not yet run/verified.
F12 BASE_COLOR_RGBA teacher remains unchanged and SG HOLD remains;
no pretending diffuse is the same physical shader parameter.
Prior 1ec4326 CI all five workflows PASS. No new notebook this turn;
next consolidate remaining scope/material and carrier/attachment work
in a cohort-wide execution, without repeating 12 successful renders.
No optimizer, model fit or authority issued.
