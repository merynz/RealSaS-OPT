# RSS.vNext — multi-component source/teacher/inference ABI (2026-11-22)

Status: engineering implementation, CPU regression candidate. No native
328-asset training, real unseen ProductProof, CUDA profiler, or GPU claim.

## One-H / one-M* decision

The student receives two original RGBA observations and only its pinned
generated conditioning. All signed geometry comes from one shared IRIS SDF;
all predicted OPEN fields are queried from the same IRIS H(x) at exchangeable
predicted component slots. One indexed TESSA M0/M* contains all proposed
surfaces. No XYZ-nearest global welding is permitted.

semantic_role_id is a four-way appearance role, not a component, layer,
mechanical PART, source instance, host, or drawable. Multiple OPEN layers
may share outer_covering. Native component and source layer IDs must never
become student neural slot IDs. Component IDs are internal to the current
M*; persistent editor identity is a separate future acceptance.

## Source teacher package — mandatory for multi-OPEN D→E

1. SourceNativeComponentUDFFitV1: complete independently source-qualified
   component UDF inventory, per-component OPEN/CLOSED kind, query XYZ/masks,
   and new optional source_component_native_ids [C] mapping a UDF row to
   its independently verified native triangle-connected component. For
   multi-OPEN training this optional field becomes REQUIRED. Trusted registry
   receipt must bind its SHA-256.
2. SeededTESSASourceTeacherV1: source-indexed vertices/faces, actual
   source_component_ids [M] and source_layer_ids [M], normals, masks, exact
   NativeFaceLayerSamplesV1 face+barycentric replay and
   NativeLayerOpenBoundaryV1 ALL source open edges. Source proofs use
   NATIVE layer namespace, not a predicted slot namespace.
3. RSSvNextStructuralTrainingBatch:
   - flexicubes_layers: one qualified CLOSED group and N independently
     qualified OPEN layers (N >= 2);
   - flexicubes_signed_layer_admission_keys: exactly one key;
   - product_hybrid_open_source_admission_keys: one trusted source OPEN
     receipt per native layer;
   - component_udf_source_teacher, admitted registry and positive loss;
   - source hem, topology, face, normalization and view receipts;
   - AXIS/MIRA/pose/graphics teachers only when independently available.
4. Matching is loss-only. The UDF teacher row maps via native component ID
   to native face source component. Per-step Hungarian UDF matching maps the
   source OPEN component to a model slot and then to a student OPEN layer.
   The inverse mapping is bijective within the current v1 court. TESSA
   separately verifies the native face+barycentric replay and source
   namespace/OPEN boundary inventory.
5. Missing OPEN slots, multiple qualified native components for a single
   source OPEN layer, incomplete source inventory, mismatched name/digest,
   or unqualified physical ownership cause ABSTAIN, never fabricated teacher.

## Native incidence / Factory replacement (2026-12-03; PR #756 source cd641800)

The existing native witness now separates physical topology incidence from
raw source render indices. This replaces raw-index-only connectivity in the
existing open-boundary, component source, Foundry field, pose transport and
dynamic TESSA consumers. It does not create another Factory or model.

Factory must preserve the raw source vertex/triangle/corner, UV, material,
normal, skin, morph and pose addresses. When source evidence independently
justifies seam equivalence, record an optional int64[N] idempotent map to
original vertex representatives, exact coordinate equality and a reviewed
evidence hash. The map may not collapse a face or merge independently
identified components. Bind the map digest, independent approval and evidence
digest in the trusted receipts. Use the mapped graph for connectivity, winding,
boundary and component topology only; do not interpolate skin, pose, material
or barycentric samples using representative IDs. Independently qualify sign,
self-intersection, real boundary, material ownership and deformation continuity.
Unknown physical incidence holds the affected new supervision; no automatic
XYZ weld. Historic no-map receipts retain byte identity, not fresh proof.
The actual Factory producer, archive/materialization replay and heterogeneous
actor qualification remain open; no First97 admission is granted by this change.

The machine-readable contract is the existing
`models/rss_vnext/training_supervision_inventory_v1.json`,
`seeded_tessa_config.layered_source_supervision_contract.native_incidence_contract`.
The existing native witness remains the single owner.

## Inference and Compiler

ProductHybridOpenM0PolicyV1.max_open_components defaults to 1 for backwards
compatibility. Enable >=2 only for a calibrated checkpoint trained with
independently qualified component truth. Each selected slot passes its
own OPEN-kind confidence test. Exceeding the capacity cap ABSTAINS.
Indistinguishable sampled UDF fields ABSTAIN rather than double the mesh.

OPEN surfaces are extracted separately from one H(x), then appended with
disjoint global face and vertex IDs. Original component IDs, layer IDs and
slot correspondence are recorded. The Compiler independently validates
each original pre-refinement OPEN component boundary loop, CLOSED closure,
per-slot component count, and layer namespace. No post-hoc closest weld.
The proposal stays MODEL-ONLY / UNQUALIFIED, not source attachment truth.

## Retained scope limits

- Multiple disconnected CLOSED shells inside the shared signed extraction
  retain separate connected component IDs. This does NOT yet provide
  separately conditioned overlapping CLOSED instances. Repeated signed
  semantic-role extraction remains rejected to prevent duplicate shells.
- This native multi-OPEN source court currently requires one independently
  audited OPEN source component per source OPEN layer. Many-to-many
  ownership, joined panels, and multi-host cloth need later proof.
- A geometry component is not automatically an AXIS mechanical PART,
  MIRA skin owner, anchored attachment, XPBD material or 2D drawable.
- Persistent instance identity across arbitrary artist edits and revision
  graph is not yet admitted; model slot IDs are ephemeral.
- The untrained neural component predictor may ABSTAIN; synthetic CPU tests
  are not calibrated real-character confidence.

## Acceptance checklist

- [x] Bounded source-free multi-OPEN inference.
- [x] N OPEN geometries joined into one indexed TESSA M*.
- [x] Complete source-native UDF inventory and native component row IDs.
- [x] Permutation-matched native layered TESSA geometry/hem loss.
- [x] Source-only Compiler shape and mesh topology courts.
- [ ] Green final-head CPU regression workflow.
- [ ] Real licensed multi-OPEN D→E optimizer step plus checkpoint replay.
- [ ] CUDA/VRAM/high-res cost, unseen moving render, attachment/skin
      behavior and independent ProductProof.
