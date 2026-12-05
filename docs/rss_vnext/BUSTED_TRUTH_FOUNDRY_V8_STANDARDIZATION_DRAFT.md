# V8 Factory standardization review (R18a)

**Draft only; not a new active authority or Factory freeze.** The existing master contains historical two-source/M* requirements. This review is the proposed replacement scope for F00–F16, pending final producer/consumer and actual actor closure. The current source authority and trainer admission gates remain unchanged.

Pinned model head: `73f13220dd77f3959b52905d90cb2b2f5f06d3c7`.

## Fundamental layers

1. Immutable native source: original bytes, raw indexed surface/corner identity, exact scene and joint palette, full weights, source appearance and authored actions. Source truth is never derived from model outputs.
2. Reproducible derived teacher: anatomical frame/reference replay, native record addressing, typed AXIS event encoding, paired original/reference render, six-view RGB/normal bank, independently reviewed semantic/instance/control labels and masks. Derive under an explicit policy; never conflate raw indices with physical incidence.
3. On-demand evidence: field queries, full ray stacks, removal renders, regional interventions, contact/pin/solver proofs. Produce only for an active qualified consumer. Do not store dense fields per raw component as a general intake requirement.
4. Checkpoint-dependent evidence: actual proposal, frozen native codec and FSQ targets, flow state, observation and edit receipts. Produced after corresponding model execution and independently admitted; never source truth.

## F00–F16 migration matrix

| Stage | Decision | Lifecycle | Source/derived payload |
|---|---|---|---|
| F00 | RETAIN | SOURCE | Source bytes, license/NoAI review, external dependencies SHA, actor/family/split |
| F01 | EXTEND | SOURCE | Native scene graph, exact local/global TRS, node and palette order, inverse bind; independently measured A19 landmarks/edge masks, anatomical frame |
| F02 | EXTEND | SOURCE | vertices [V,3], oriented faces [F,3], corner IDs [F,3], UV/material/corner attributes, raw component IDs [F], face+bary samples [M]/[M,3], sample mask [M]; optional independently qualified incidence representatives [V] |
| F03 | REDEFINE | ON_DEMAND | Native triangle query XYZ [Q,3], UDF + valid [Q], normals + valid; conditional independently signed closed-shell SDF; optional [C,Q] component UDF teacher only for explicit legacy research objective |
| F04 | REPLACE | SOURCE_AND_DERIVED | NativeMaterialSLRTargetsV1 role_ids [F], instance_ids [F], reviewed_pairs [P,2]; -1 unknown. anatomy, garment, equipment, hair_fur; optional independently reviewed removal instance |
| F05 | REPLACE | DERIVED | SingleReferenceSourceBatchV1 source_rgba/target_canonical_rgba [1,4,H,W], source_valid/target_valid [1,1,H,W]; NativeStageBBatchV1 canonical_front_rgb, canonical_rgb, six rgb/normal_encoded_rgb, alpha, valid, target_cameras; exact pose/camera/keep-set provenance |
| F06 | RETAIN_CONDITIONAL | ON_DEMAND | Same camera/pose native depth, alpha, normal, face+bary, complete ray offsets/hits, transmittance and pixel masks |
| F07 | EXTEND | DERIVED | Reviewed body role IDs and masks, A19 calibration landmarks, 11 BODY chain taxonomy, variable actual chains; canonical reference matrices and independent source-evaluated reference vertices |
| F08 | EXTEND | SOURCE_AND_DERIVED | Exact parent forest and source AXIS event stream with neutral FSQ slots, frames, qualified DOF/absence, 11 AUX taxonomy incl WING, native joint categories/masks and semantic vertex labels/masks |
| F09 | RETAIN | SOURCE | Exact native_skin [V,J], palette/order hashes, inverse bind; derived maximal unbranched chains, chain sums and part influence; no truncation |
| F10 | EXTEND | SOURCE_AND_DERIVED | Authored source matrices [1,P,J,4,4], posed vertices [1,P,V,3], vertex_mask [1,P,V]; original-image observation matrices [J,4,4], posed_xyz [V,3], vertex_mask [V], joint_rotation_mask [J], root_translation_mask [J]; independently measured role/AUX intervention poses and masks |
| F11 | REPLACE | DERIVED | Native record cell/count/raw-to-flat and inverse, oriented face addresses, record/owner offsets, joint event order; NativeCanonicalRecordGeometryV1 and NativeCanonicalAXISPayloadV1 with adapter/control_xyz/anchor_local/constraint_parameters |
| F12 | EXTEND | SOURCE_AND_DERIVED | NativeMaterialAppearanceV1 face_ids [N], barycentric [N,3], rgba [N,4], mass [N], source_appearance_sha256; corner UV and source texture/material provenance |
| F13 | EXTEND | SOURCE_AND_DERIVED | NativeControlRelationTargetsV1 bind_xyz, reference_rotation, known; native joint-local DOF/constraints/host-local anchors; directed socket face_targets [A,2], known [A,2] |
| F14 | EXTEND | DERIVED | Independent mechanical PART membership, source category/role masks, component x part surface measure and optional region boxes for Gamma |
| F15 | RETAIN_CONDITIONAL | ON_DEMAND | Qualified physical incidence/hem, pin_targets [A,V], known [A,V], native pin witness SHA and heldout host-only intervention SHA; clearance/contact/physics evidence on request |
| F16 | REDEFINE | QUALIFICATION | Per-channel receipt status, coverage and stage prerequisites, manifest/bytes/source lineage, independent registry, model/checkpoint-derived receipt pins, real model preflight and held-out test |

## F03 and F11

The existing component UDF contract (SourceNativeComponentUDFFitV1) has C <= 64 and default weight zero, with independently qualified complete inventory. Keep this opt-in consumer available, but do not assume its component limit describes native actor capacity. Native V8 record reconstruction consumes native indexed triangles, not a bank of per-component distance volumes. Global/point geometry queries and signed shell proofs remain available where explicitly needed; no arbitrary truncation of component inventories or fabricated sign.

F11 replaces source-to-generated transfer in the V8 proposal, not the archived historical APIs. Native record raw-to-flat is a permutation of the same actor, not M*. Source faces/barycentric remain durable native material addresses. A free-generated actor receives its own persistent material domain; pose/edit losses compare independent surface measures. No source weights transferred.

## Objective readiness

The machine-readable draft covers every current NativeMaterialWeightsV1 field: the two legacy edge/face weights are explicitly outside V8 record losses. Conditional objectives remain conditional, not automatic negatives. The coverage reporter is a conservative planning inventory based on caller-reported statuses; it cannot qualify receipts or prove sufficient masks, gradient, model output, capacity or stage transitions. Required channels in profiles are engineering planning minima, not the exact trainer admission predicate. A/B, native, stationary, flow, observation and edit profile mappings need real producer and consumer qualification. Runtime graphics/motion/proof and IRIS active training closure must be included before freeze.

Next: inspect existing F00-F16 corpus packages and materializers, derive per-actor channel gaps for Pieta/Knight/Lizard, implement exact producer/binder rather than duplicating source authority. No bulk conversion or training.
