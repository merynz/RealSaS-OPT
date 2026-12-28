# MARS source-core integration (2026-12-27)

## Scope and ownership

**Material-Addressed Rig Space (MARS)** introduces an explicit source representation in the existing RSS.vNext implementation line. This first source-only integration is a versioned readback contract, not a trained image-conditioned producer or a product dispatch cutover. V181 remains the frozen native reference and its trained expert inputs, checkpoint pins and default paths remain unchanged.

A source representation can carry valid puppet mechanics without establishing that its distribution is learnable from a single image. These are separate gates. The source readout enters the existing Factory source-use owner via an explicitly requested source replay. It does not grant teacher admission, change an actor's split, authorize optimization, or create a ProductRevision. No second active Compiler runtime is introduced.

## Representation

Let $H_{\mathrm{MARS}}=(G,M,A,R;\Sigma)$.

- $G$: a native sparse shape latent, retaining its own lattice and feature orientation. A G cell does not identify a material occurrence; absent support is a mask, not a fabricated nearest cell. Source-only exact address repairs are separately recorded, not available to a generated actor.
- $M$: the indexed material surface. Vertex rows are actor-local material occurrences, including coincident coordinates with different rows. Ordered triangle-corner addresses define its barycentric domain. Coordinate compression must preserve row incidence, signed frame and declared precision escapes.
- $A$: the actor-local articulation graph, raw parent pointers, source node correspondence and reference pivots. Do not assume a fixed humanoid joint count or collapse auxiliary/helper nodes.
- $R$: material-to-joint influence and observed affine-motion replay. The exact sparse normalized source W32 authority is separate from a compact learned or fitted continuous chart. Do not require K=4, truncate dense support, or claim that every arbitrary dense simplex distribution can be recovered from a compact chart.
- $\Sigma$: typed semantic evidence. Anatomical anchor, morphology, physical surface role, editable instance or attachment/control information have distinct domains; derived aggregate quantities are not additional independent source labels.

For a source-normalized weight row $W(m,j) \geq 0, \sum_j W(m,j)=1$, the material surface point at face $f$, barycentric coordinates $\lambda$, and source pose $t$ is

$$
P_t(f,\lambda)=\sum_{k=1}^{3}\lambda_k\left[\sum_j W(f_k,j)T_j(t)\bar{x}_{f_k}\right].
$$

This is corner-first skinning. Interpolating the geometry and weight vector independently, then multiplying them, is not generally equivalent. A local replay reference $H_j=[I,p_j]$ is not a claim about authored joint frame, allowable motion, physics or legal DOF. Full observed affine deltas retain scale and shear.

## Source readback and public boundary

The public repository contains only the implementation, schema and synthetic tests. A caller supplies source artifacts and externally verified manifest SHA-256 pins; actor assets, fitted chart parameters, source packets, private checkpoints and source motion/camera observations are not bundled with this code. Byte equality authenticates the caller's pinned artifact, not dataset rights, scientific quality or legal product readiness.

An explicit caller can use the existing source-use module:

```python
from models.rss_vnext.native_factory_source_use_v8 import read_mars_factory_source_v1

source = read_mars_factory_source_v1(
    core_root, weight_root, actor,
    source_manifest_sha256=verified_core_manifest_sha256,
    weight_manifest_sha256=verified_weight_manifest_sha256,
    source_purpose="SOURCE_REPLAY_ONLY",
)
vertices = source.posed_vertices(pose_index)
points = source.surface_points(face_rows, barycentric, pose_index=pose_index)
```

The two manifest digests are trust roots supplied by the caller, not generated from unverified bytes during loading. The legacy compact R chart and its fitted parameters are not loaded. The W32 authority is independently bound to the exact stored M/A packets. Stored M cells are authoritative addresses even if an offset rounds onto an adjacent boundary. G features remain in their native orientation and the explicit source link mask distinguishes missing support. M vertex/face rows are actor-local ordered addresses, not invented global IDs; the raw source vertex inventory is bound by its digest. Historical graph role candidates and optional reviewed surface-role candidates are not verified complete semantic labels.

### Additive immutable source-address readback (PR-A)

The verified loader retains the original packet arrays in addition to the
historical decoded arrays. The stored material and graph cells are not
reconstructed by flooring decoded positions. All loaded source address
arrays and weights use immutable byte backing; a caller cannot re-enable
NumPy write access to the source arrays. Existing decoded values, row order,
and replay functions retain their semantics.

- `source.M_packet.coordinates` and `source.A_packet.coordinates` preserve
  original `cell`, `offset`, `bits`, `escape_row`, and `escape_xyz`. M keeps
  the ordered raw face corner pointers; A keeps the original parent pointers,
  source node IDs, and historical role candidates. Signed exterior graph
  pivots are preserved independently of G.
- `source.G_address.original_link` is the exact lookup of the stored material
  cell, `effective_link` is the existing G link after an explicit pinned
  patch. `exact_mask`, `patch_mask`, and `missing_mask` partition material
  occurrences. The packet may explicitly override a material cell which
  already has exact G support; preserve both links. Missing support does not
  acquire a nearest cell, and G is not the material address.
- `source.local_motion_packet` preserves the raw local affine deltas,
  reference and source pose rows, and the sampled FIT/held arrays. A finite
  singular parent affine can make different local deltas produce the same
  global skin matrices; global transforms cannot serve as a substitute for
  the original deltas. The replay reference remains distinct from an
  authored joint frame or legal control.
- `source.source_binding` exposes the verified source vertex-pack digest,
  exact M/A/G/patch/motion/W32 packet hashes, and versioned source, face/corner,
  and pose scope digests. Scope digests bind the actor and externally pinned
  manifest; face order and pose IDs cannot be silently reused after a source
  packet changes. No unavailable raw vertex or face IDs are invented.

For an address-bearing external source observation, an independent caller
must record the verified source scope when constructing the observation.
Requiring that scope during readout guards against mixing actor-local
face/corner or pose rows from different packets:

```python
# The expected digests were captured when the external source observation
# was constructed, not derived from a potentially mismatched new source.
source.require_source_scope(expected_source_scope_sha256)
points = source.surface_points(
    face_rows, barycentric, pose_index=pose_index,
    face_corner_scope_sha256=expected_face_corner_scope_sha256,
    pose_scope_sha256=expected_pose_scope_sha256,
)
```

Historical unbound queries remain available for backward compatibility.
This is an additive source reader, not source encoding, semantic inference,
attachment policy, generated G or V181 adaptation. No packet revision or
private source object is introduced into the public repository.

The existing source-use gate remains authoritative for training/evaluation purposes. Source replay opt-in does not grant Factory actor use. Existing native release and decoder gates are unchanged.

The PR-A readback implementation reads G/M/A/W32, sampled affine replay and optional physical-role candidates. It does not implement all typed $\Sigma$ tasks or an attachment policy. Physical layer labels are optional reviewed source evidence. Unavailable source labels are masked rather than encoded as a negative or an `unknown` positive class. Derived chain mass, conditional joint mass, graph paths and category aggregate mass can be computed from their defined inputs rather than duplicated as independent dense supervision. A physical surface role is not a legal removal instruction, and a material/graph label does not establish a directed attachment.

### Additive source encoder and bundle materializer (PR-B)

The source-side writer is an opt-in companion to the same source-use owner.
It does not change the existing reader, V181, Factory admission or default
Compiler dispatch. The currently supported bundle is a **reviewed, entirely
skinned V1 source scope**, not a general mixed rigid/skinned scene importer.

* `encode_material_occurrences_v1` encodes ordered material rows and face
  corners, with a bounded Q8/Q10 chart and exact precision escapes for entire
  coordinate equivalence classes where collision or triangle distortion
  threatens the source geometry. Coincident occurrences are never welded.
* `encode_source_articulation_v1` preserves signed exterior pivots, raw
  parent rows, node IDs and historical role candidates. An optional Q8/Q10 selection helper requires an independent
  source-mechanics court; the bundle writer takes explicitly pinned precision
  choices rather than applying an actor-specific policy. Duplicate pivot classes retain separate row addresses.
* `encode_source_weights_w32_v1` binds the exact source sparse FP32
  influences to raw articulation node IDs and ordered material occurrences.
  There is no K4 cap, synthetic rigid row, silent truncation or normalization
  of grossly invalid rows.
* `encode_source_local_deltas_v1`,
  `encode_source_replay_local_affines_v1`, and
  `encode_source_skin_matrix_oracle_v1` distinguish authoritative replay
  deltas, replay-local absolute affines, and the inverse-derived sampled
  source oracle. Inverse reconstruction rejects a singular posed parent;
  direct local-delta input can retain finite singular affine states. A
  sampled affine replay does not establish authored legal DOF or control.
* `materialize_source_g_linkage_v1` authenticates an externally generated
  native G packet and receipt, preserving its sparse addresses and channels
  without re-encoding, rotation or nearest-cell filling. Original material
  cell addresses are used for exact lookup; any explicitly reviewed source
  repair is independently pinned and missing links remain masked.
* `write_source_replay_bundle_v1` validates independently supplied source,
  vertex, authored-frame/channel, G, and reviewed-link provenance; cross-
  checks occurrence and pose scope; writes a fresh minimal core + W32
  bundle; and invokes the existing Factory source reader and corner-first
  native and P1 sampled replay court before committing the output. The
  staging directory is discarded on failure, and an existing destination
  cannot be overwritten. The per-batch input, prepared bytes and actor
  budgets are bounded; this is not an all-corpus in-memory writer.

```python
from models.rss_vnext.mars_source_bundle_writer_v1 import (
    SourceActorBundleInput,
    SourceActorBundlePins,
    write_source_replay_bundle_v1,
)

# Construct each SourceActorBundleInput from independently checked source
# artifact bytes and corresponding SourceActorBundlePins. Do not calculate
# the trust pins from unverified bytes to make validation pass.
receipt = write_source_replay_bundle_v1(
    verified_inputs, new_private_destination,
    source_purpose="SOURCE_REPLAY_ONLY",
)
source = read_mars_factory_source_v1(
    receipt.source_root, receipt.weight_root, actor,
    source_manifest_sha256=receipt.source_manifest_sha256,
    weight_manifest_sha256=receipt.weight_manifest_sha256,
    source_purpose="SOURCE_REPLAY_ONLY",
)
```

The resulting bundle intentionally excludes the historical compact R chart,
fitted private parameters, and raw full-asset or sampled global-pose truth
files. A new minimal manifest establishes a new source binding even when
individual wire packets are byte-identical to historical files. External
face/corner, pose and source evidence must be independently rebound to the
new manifest; old scope tokens are **not** automatically migrated or accepted.
No training, teacher, production, visual or legal-control admission is
granted by the generated verification receipt.

Synthetic public tests exercise packet round trips, coincident occurrences,
signed exterior pivots, source ID permutations, arbitrary positive sparse
support, affine scale/shear, singular motion handling, exact G linkage,
malformed source provenance, storage bounds, no-overwrite and staging
rollback. The independent private source court remains external; no actor
bytes, private source pins, motion observations or fitted parameters are
published.

## Additive typed source, compact R and semantic readbacks (PR-C/D/E)

Three separately qualified source-only components share the existing source
contract without activating a second compiler runtime. They do not turn
passing source replay into learned, Factory, legal-control or product admission.

- [Typed source operator V1](../MARS_TYPED_SOURCE_OPERATOR_V1.md): an explicit
  Factory source-use entry for retained legacy typed skin, rigid native,
  skin-host, graph-host and morph-before-operator source packets. Exact raw
  address scopes and independent coordinate-frame scopes prevent silent
  rebindings. A validated historical replay is not a canonical MARS frame;
  missing frame authority remains held, and static host replay is not an
  authored attachment policy. General mixed-scene compressed M/G encoding
  and source materialization remain open.
- [Optional compact relation chart V1](../MARS_RELATION_CHART_V1.md): a
  graph-conditioned 63+1 continuous amplitude chart, historical precision
  packet reader and explicit same-graph transport. Fitted chart parameters
  are caller-pinned private data. The readout is approximate; even a passed
  finite sampled motion court does not establish globally injective W
  recovery or arbitrary-motion equivalence. Exact W32 remains independent and
  immutable. No automatic precision-escape or adaptive dense fallback writer
  is included.
- [Sparse typed semantic source readback V1](../mars_semantic_source_v1.md):
  independently pinned anatomical role pointers, joint morphology, physical
  SLR face roles, optional PART and function evidence. Candidate and verified
  masks remain distinct; an absent source label is not a negative category.
  Surface appearance, editable instances/removal, attachment and legal
  controls are not inferred from a categorical label or skin W. Derived mass
  is not duplicated as a source teacher.

These are explicit opt-in readbacks and source codec operations. No code
is wired into active IRIS, product dispatch, V181 expert weights or default
training. Scientific verification artifacts and caller-owned review
provenance stay outside the public repository. Each new source coordinate,
face, graph or manifest scope requires its own compatible pinned evidence.

## Coordinate-only source view and camera primitive (PR-C2a)

[Source frame V1](../MARS_SOURCE_FRAME_V1.md) is an explicit positive proper
similarity view of an already validated source owner. It binds the raw
material/graph/pose scope and its exact base coordinate frame to an independent
witness and a fresh coordinate-query token. The native source remains immutable.
Point/vector/normal and affine transport, orthographic camera basis/extent,
metric depth, and explicit camera correspondences are tested independently.
The source local replay chart uses linear-only affine conjugation; raw
historical authored TRS and inverse-bind data are not rewritten. A coordinate
view neither re-floors stored material addresses nor rotates native sparse G
feature channels, and it cannot materialize a new canonical source packet.
A later Factory source rebind must independently validate source camera,
owner/depth/ray scope, native G encoding/linkage and applicable field evidence.
A mathematically valid proper rotation does not determine the semantically
correct front or grant training, visual, canonical or product admission.

## Optional full-amplitude row readout

[Full-amplitude row carrier V1](../MARS_AMPLITUDE_ROWS_V1.md) accepts only
explicit caller-supplied nonnegative graph-local amplitudes on declared
material occurrence rows. It checks the ordered material/graph scope and
compact base numerical digest, then square-normalizes only the listed
rows. It never selects escape rows, accesses W32, or establishes source
truth for predicted rows. The clean continuous R64 teacher can be built from
verified W32 and qualified A separately; historical storage quantization is
not a teacher for learned escapes. The optional dense carrier addresses the
known possibility of dense chart collisions, not a default parallel output.
Its use by a future producer requires its own qualified evidence.

## Next integration gates

1. Source readback and additive source encoder/materializer (PR-A/PR-B), plus
   typed source, compact R and semantic readbacks (PR-C/D/E). The minimal
   source writer is still the reviewed all-skinned V1 scope. Mixed-scene
   materialization, source-frame/camera view (PR-C2a), coordinate requalification and canonical materialization,
   compact-R new precision packet writing where independently qualified,
   and remaining typed semantic/attachment/control fields are separate open gates.
2. Factory consumer migration: versioned coordinate and camera convention,
   four cardinal source cameras with up to six valid depth-hit layers as the
   current candidate, sparse masks/ambiguity, source-indexed rendering and
   actual supervision/rights/split gates. Depth peeling is geometric per-ray
   rank, not semantic layers or observations of hidden surfaces from input.
3. Native vs generated geometry/material-address transport and image-conditioned
   learning. Compare source-only controls separately from generated candidates,
   source-free inference, and held-actor mechanics. Choose producer family by
   measured learning and noise tolerance, not by reference architecture alone.
4. V181 consumer adaptation and actual editable puppet/retarget quality; only
   then switch the existing owner and retire superseded paths. Do not promote
   source implementation or passing source CI as a trained model.

The implementation remains source-only and opt-in. Nothing here establishes
an image-conditioned MARS producer, a general mixed-scene materializer, full
editable/attachment/control authority or production handoff.

### Derived structural graph partition view

An optional deterministic view groups each raw joint by its nearest verified A19 ancestor, otherwise its own raw-root component. This preserves every raw occurrence, native ID, parent edge, and coordinate authority; offsets and group order are derived only. No independent group supervision, inferred semantic role, physical PART, attachment or graph production authority is introduced. See [graph partition](../mars_graph_partition_v1.md).
