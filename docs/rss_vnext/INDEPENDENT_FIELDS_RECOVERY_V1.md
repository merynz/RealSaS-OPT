# Independent field recovery V1 — review candidate

Base: PR #696 head b5cb7ef6029706048fb76e5a69369aa8bbe2931f.
This branch keeps independent conditional SDF/UDF on shared H, SLR,
native topology, existing TESSA/AXIS/MIRA and product contracts intact.
No global-UDF-only promotion; no destructive rollback, no source modification.

## Implemented candidate learning path
- SparseScopeFieldTeacherV1: normalized source query addresses, qualified
  geometric scope IDs, sparse query/scope pairs, exact UDF, masked SDF,
  separate domain labels (UNKNOWN=-1, CLOSED=0, OPEN=1), explicit inventory
  completeness and independent hash-bound authority. No 32/64 teacher cap.
- A geometric scope is not automatically a native indexed shell or an SLR
  class. Scope construction and sign certification are separate Factory work.
- Unknown kind does not erase distance supervision. Closed kind without
  signed samples does not invalidate UDF. A signed target requires admitted
  CLOSED kind and both signs. No unknown->OPEN conversion.
- Optional scoped objective in HybridFieldBootstrapTrainerV3 consumes the
  existing same-H sparse decoder. Existing recurrent proposal is reused
  context-only as an experimental source-independent producer. No duplicate
  SDF/UDF decoders, no new mechanical taxonomy. It is NOT the final inventory
  algorithm. Training unroll count is loss-side scheduling, not inference input.
- Matching uses qualified geometric scopes (not mandatory native shell
  bijection); sparse pairs and detached matching costs, not C*R*Q tensor.
  Each observed scope is matched to a separate context for this experiment.
  Complete qualified observed inventory alone teaches STOP. Partial inventory
  cannot teach absence. Unknown kind has no conditional kind target.
- Explicit configurable work budget: C*P; exhaustion is HOLD, never discard
  source surfaces. This is not a guarantee of arbitrary-size training.
- Existing global/scoped aggregate objectives remain available. The scoped
  bootstrap uses an equal-weight sum as a provisional test, not a calibrated
  production objective or curriculum.
- Old dense teacher ABI, product trainer and inference remain unchanged and
  fail closed. Hybrid candidate checkpoint layout changes; no old hybrid
  checkpoint resume is claimed. No new production default is activated.

## Qualification outstanding
1. Execute actual-network regression (66 observed geometric scopes, 67
   inventory addresses, unknown kinds, mixed sign evidence, complete STOP,
   independent receipt mismatch and work budget HOLD). No result claimed
   until executed. Synthetic test is not real corpus acceptance.
2. Build/admit canonical sparse scope teacher from existing source evidence;
   do not rerun or modify First97 native notebook solely for the slot cap.
   Old INDEXED_COMPONENT_CAPACITY_OVER_32_OR_UNMEASURED is a legacy ABI
   incompatibility, not intrinsic invalid native geometry. Do not strip
   old gates or grant F16 on the legacy path.
3. Prove real-source field fit and source-free context generation with no
   GT cardinality input; compare context proposals before choosing final
   inventory producer. Report support/missing/duplicate scopes and runtime.
4. Migrate TESSA extraction, association, AXIS/MIRA native and generated
   objectives, attachment and Compiler. Old mandatory native-slot binding
   is still active in legacy product trainer. It is not resolved by bootstrap.
5. Separately close signed-domain sampling/qualification, SLR unknown
   evidence, and M* dependency. Then derive final teacher ABI from all active
   losses and verify real end-to-end execution before production promotion.

No real data, private locator, receipt, source asset or admission is
published in this branch. No production PASS.

## Pre-mesh articulation / geometry coupling
Added in the same recovery branch, not a separate architecture:
- Reuse TESSA structural memory and existing mesh-optional AXIS control
  attention on fixed model-grid H. Existing body-role aligner and auxiliary
  semantic classifier supply predicted role/category tokens (no source
  mesh, source role labels or skeleton fed to geometry). Fixed anatomical
  role slots are not physical joint count or geometry component count.
- Spatial geometry queries and context proposal receive residual
  cross-attention to the same premesh articulation memory. The original
  independent signed and unsigned decoders remain the only scoped fields.
- Optional independently qualified PreMeshAxisTeacherV1 uses the existing
  AXIS causal rig/skin-program loss with pinned FSQ codec, native role
  authority and optional existing body alignment loss. Requires no M0/M*.
  ANCHOR events require later mesh-domain supervision; this route does not
  claim full attachment/control/part/pose qualification. Existing grammar
  keeps structural/constraint/absence qualification independent.
- Optional generated skeleton feedback uses the actual AXIS grammar rollout
  on predicted memory, then rescoring of its JOINT hidden states on the
  live memory. Discrete token generation is not differentiable. Failed
  rollout is explicit HOLD, never replaced by a teacher rig. Training and
  research source-free proposal use the same context and field-query path.
  This mode is opt-in because an untrained AXIS may not emit a valid program.
- Bootstrap can combine scoped field and premesh AXIS loss in one optimizer
  step; gradient ownership checks include premesh attention and AXIS.
  Regression added for actual tiny AXIS program and field loss without
  extracted mesh, plus independent receipt refusal. Not run in this session.

Remaining: real data/codec/role teacher binding, free-running rollout quality,
rig-conditioned extraction, final mesh-conditioned AXIS refinement, MIRA
native surface and generated skin on the same rig, posed consequences,
full joint trainer/Compiler parity. This removes the initial M* dependency
for the candidate AXIS program objective, not the complete M* correspondence
problem. No separate neural rig model and no new mechanical taxonomy.

## Native MIRA and source-free extraction candidate
- Native R3 skin/deformation objective now shares premesh AXIS memory and the
  same optimizer step as scoped field and rig program supervision. Reuses
  existing indexed/geodesic MIRA, native barycentric and pose receipts;
  no candidate vertex map required. Native query topology is still needed
  for geodesic evaluation. Causal teacher-forced joint sequence is still
  needed for the base native objective. Optional free-running rig uses
  existing joint matching (partial correspondence is explicitly reported).
  No new skin head, no source skeleton input to geometry, no claim that
  topology or joint correspondence is fully solved.
- Source-free inventory now separates existence from conditional domain
  certainty at inference too. An uncertain kind can retain a field context
  but extraction returns HOLD; absence is not inferred from unknown kind.
- New scoped_hybrid_puppet_candidate_v1 connects predicted context fields
  to the existing FlexiCubes and directional open UDF backends, TESSA seeded
  refinement, final mesh-aware AXIS generation and emitted-code MIRA. No
  mandatory one-shell-per-field rule. Independent indexed component IDs
  and component-to-field lineage preserved, no XYZ weld. No source count
  or component IDs in this route. This is explicitly a separate unqualified
  candidate entrypoint, not replacement for the legacy product inference
  or Compiler ABI. Existing open extraction limitations and dense FC grid
  costs remain. Unknown kind, duplicate probes and resource failures HOLD.
- Added regressions for native MIRA optimizer, ambiguous domain at inference,
  and multi-shell field assembly. None establishes actual learned geometry
  quality or a complete final joint trainer.
- Next blockers: independently qualified real scopes and native teacher
  batches; source-free proposal coverage and learned extraction on real
  First97; SLR/render objectives in the same production training path;
  generated mesh/rig/skin behavior losses, attachment and Compiler parity.
  Signed teacher construction and SLR unknown labels remain separate work.


## Coordinate vocabulary and native bind/pose review
- Keep IRIS canonical geometry and camera coordinates unchanged. Explicit
  hybrid-only EXTENDED_5_4_320_CANDIDATE_V1 widens the AXIS coordinate
  vocabulary to [-1.25,1.25], 320 bins (step <= old 2/255). This is an
  experimental profile, not a corpus-wide selected default. No clipping,
  no per-actor coordinate ABI, no old weight-shape migration. Legacy
  UNIT_256_V1 remains default, with old architecture digest and inference
  config migration. Model-side socket/hem heads use the same AXIS range.
  Legacy Compiler attachment readouts/native attachment courts are not
  admitted for the extended profile; scoped candidate evidence export
  explicitly refuses production packaging. Need full corpus census and
  production ABI migration before enabling it there.
- Nonuniform world bind matrices do not establish nonrigid relative motion.
  Native rigid bind review compares actual source affine replay, per-influence
  rigid replay, common-rest affine and common-rest rigid LBS independently.
  Inverse-bind point disagreement and relative affine motion are different
  mechanisms. Preserve original matrices and posed targets; never silently
  project a real source pose into an SE(3) teacher. Supports skinned,
  non-morph source primitives only; other cases HOLD. No arbitrary quality
  threshold or additional neural affine head was selected.
- Regressions use synthetic address, affine and inverse-bind cases. Real
  corpus numeric diagnostics remain private; full pose and source
  qualification, FSQ training, generated-view conditioning, and product
  joint trainer are not claimed here.


## Native prefix -> stationary codec -> full program
- A separately qualified joint/frame-only scaffold is now trainable using
  the existing causal AXIS grammar loss. No skin-code, unobserved controls,
  chain absence or EOS label is taken from the placeholder suffix. This
  removes the bootstrap circular dependency between learned AXIS features
  and trained FSQ labels. The codec is not optimized in this prefix phase.
  Free-running full-program feedback and native skin objectives still
  require the full frozen-FSQ program receipt.
- The native codec materialized binder reads the exact surface and rig
  archives under an independent review that binds source identity, frame,
  namespace, joint roles, native skin coverage and architecture. Replays
  face addresses, checks palette permutation, and returns the existing
  NativeFaceLayerSamplesV1 / AXISSequenceV6 / D batch ABI. Numeric producer
  reports never create review or D/E admissions. Pose parity remains a
  separate qualification; native observed posed targets are not silently
  replaced by an approximate common-rest LBS target.
- Training, inference receipt, model config sidecar and embedded MIRA
  config identity now share canonical architecture payload. The exact
  default UNIT_256_V1 field may be omitted to preserve old digests, but the
  extended profile may never be erased. Decode verifies the original raw
  config digest and exact key migration.
- Phase order: source/canonical and generated scene qualification; joint
  geometry + skeleton-prefix fit; freeze the stationary feature producer;
  native D codec training and verified hard-FSQ export; rebind the full
  program and native R3 objectives; generated product consequences and
  Compiler qualification. No corpus training or source admission claimed.
  Need actual pinned generator outputs and compatible checkpoint, full
  corpus review and runtime tests before starting real training.
