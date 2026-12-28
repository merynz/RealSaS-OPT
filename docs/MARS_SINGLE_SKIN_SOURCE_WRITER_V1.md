# Typed source writers (opt-in)

`models.rss_vnext.mars_single_skin_source_writer_v1.build_source_only_writer_v1` is a source-only helper. It orchestrates existing pinned native glTF input, checked source accessors, strict native TRS animation sampling and the existing typed source v3 loader. It returns packet/manifest/auxiliary candidate bytes and a replay receipt; it never writes a teacher registry, modifies source assets, clears license rights, selects canonical observation pose, or changes the V181 path.

The external caller authenticates exact request bytes, source byte/dependency SHA pins, and a separate source-origin record. Source-origin pins bind bytes, not the truth of a new arbitrary assertion: independent origin/rights/scope/observer review remains external. The request is explicit source-only, original authored default state, selected scene, all actual clip addresses and legal source times. Rights status must be HOLD; teacher/training/production/legal-control flags all false.

Supported profile: exactly one standard skin, all active mesh nodes skinned on that palette, original indexed triangle occurrences, all stored rows used by faces, positive unique per-row source palette slots, no morph or required extensions. Unsupported rigid, multi-skin, morph, unused source occurrence, malformed attributes/graph/binary scope, or resource overrun is HOLD; no semantic fallback, silent drop, coordinate weld, invented weights, pose repair or relabeling. Explicit inactive unrelated mesh nodes are recorded, not silently admitted. Raw source active scene root must be a true graph root; every active node's ancestor closure must remain in the declared scene. Full source graph remains retained.

Before existing binary parser/importer, exact raw JSON bytes are duplicate-key and finite-number checked; GLB JSON chunk framing is verified. Every bufferView must lie within its declared buffer byteLength; physical padding never authorizes out-of-declared reads. Accessor and sparse extents/strides are checked on declared views before decode; checked accessor remains authoritative for actual physical and sparse bounds. Optional standard NORMAL/TANGENT/UV/color lanes are width/type/normalization checked (unsupported profiles HOLD), exact present values preserved in a separately pinned source auxiliary sidecar, missing fields explicitly absent. No generated appearance supervision.

Hard source/scene/accessor/replay limits and conservative integer-only packet/aux/combined/work byte budgets are preflighted before binary decoding and large downstream allocations, including reader's shared MAX_SCOPES and MAX_PACKET_BYTES. Source count graph depth, primitive/member budgets and input byte bounds are explicit. Combined source+payload reserve and work-byte estimates account for source copies, dense scope membership, raw slot/array payloads, local-state matrices, auxiliary arrays and bounded direct replay scratch; estimates are conservative downstream accounting, not an absolute interpreter peak RSS guarantee. Actual NPY array byte estimates and serialized outputs are checked again before typed readback. Existing raw parser still independently authenticates source snapshot. No resource limits are silently relaxed.

The writer retains original occurrence order, exact source raw positive-slot order and raw source coefficients (decode normalized integer accessor semantics as applicable), supplied source palette IBM, source bind coordinate rows and authored default FK. Direct replay uses explicit Float64 normalized positive row semantics, not implicit raw coefficient mutation. Strict existing clip-time hull is unchanged; outside-hull endpoint-clamped diagnostic state is not an eligible authored sample. Original source-local matrices are obtained using existing sampling primitives and checked against existing evaluator world transforms. Existing typed reader must replay every declared sampled state native and corner-first P1 before output. This does not independently qualify a source teacher or prove legal controls.

Source RGB, separate reference selection, canonical frame, retargeting, semantic role/SLR/attachment labels, V181/F16 correspondence, generated input, and training/product admission remain external contracts. Do not use source-only candidate receipts as image supervision.

This narrow pure-core profile requires each external buffer's authenticated physical length (including verified snapshot readback) and strict inline Base64 decoded length to match its declared logical length exactly. A normalized external buffer path may not be referenced by multiple buffer records; this avoids repeated physical read amplification beyond the declared resource plan. A GLB may have one BIN chunk only; a URI-less buffer is allowed only at index zero and must have that BIN, with no more than three zero alignment padding bytes beyond its declared logical length. An all-URI GLB with no BIN is supported. Unclaimed or ambiguous BIN scope, repeated normalized buffer paths, unsupported URI variants, nonstandard inline encoding, or out-of-scope physical extents HOLD. These restrictions apply only to this opt-in helper; the existing importer is not widened or changed.

## Invocation

Call `build_source_only_writer_v1(source, request_bytes=..., request_sha256=..., source_origin_bytes=...)` with the authenticated source path and explicit pinned byte request. Optional caller limits are bounded by fixed hard caps and cannot widen this supported source profile. It returns a mapping of artifact names to bytes for caller-controlled private storage. The current typed source owner must independently verify the exported manifest hash before readback. A successful return certifies this bounded source replay only; never infer source rights or a training admission from it.

## Opt-in full typed scene source replay

The separate `build_typed_scene_source_writer_v1` entry accepts an explicit
`MARS_TYPED_SCENE_SOURCE_WRITE_REQUEST_V1` schema with the same source-only
request fields. It includes every original indexed triangle occurrence in the
explicitly selected active scene, with zero or one standard skin. It does not
accept an arbitrary subset, multiple skins, morph targets/weight animations,
unrecognized vertex attribute lanes, or rigid occurrences with skin attribute
lanes. The original pure entry and request schema retain their prior limits
and semantics.

Mixed scenes preserve independent row addresses `(raw node, primitive,
source vertex index)` even when two mesh occurrences use the same POSITION
accessor. Skinned rows use the supplied raw positive-slot coefficients and
the one explicit source palette/IBM. Rigid rows use native operator tag 2
and the exact raw mesh-node transform; they have empty skin CSR intervals,
skin ID -1, and no inferred host. A rigid-only scene can have an empty skin
palette. The full raw graph and inactive mesh inventory are retained, not
reinterpreted as active scene geometry.

The mixed entry uses existing checked glTF accessors and shared strict
TRS track validation. The existing pure evaluator continues to enforce its
prior non-singular affine requirement. The opt-in direct typed path may retain
finite singular source transforms without inversion or repair; this is exact
source-position replay, not evidence of valid normal transformation,
retargeting, canonical frame, legal DOF, or image supervision. Full graph
extensions and out-of-scope track/attribute profiles HOLD. Every mixed clip
must be explicitly requested with legal source times, strictly within the
existing source key-time hull; mixed profile supports at most 128 clips,
8 times per clip, and 257 total states including the authored default.
Metadata, animation-key/work, source geometry and packet bounds are checked
before decode and allocation, including the existing shared hard caps.

The emitted packet is read back by the unchanged typed source v3 operator.
Every declared sampled state must match direct raw FK and source weight
evaluation at native vertices and corner-first material points. The receipt
identifies the original complete active-scene occurrence catalog, raw skin
and rigid counts, and explicitly leaves independent evaluator review
required. No RGB render, selected-view authorization, source-origin truth,
rights, F16, semantic, image-teacher or production authority is granted.

All palette joints in the opt-in mixed profile must have a common raw
ancestor-or-self inside the active selected scene. If the original skin
declares a `skeleton` node, it must be an exact integer active node and a
common ancestor-or-self of every palette joint. The raw explicit value or
its absence is pinned in the auxiliary metadata, not inferred into a
semantic anchor, host relation, or legal control. Unrelated rigid scene
roots may still be present; unrelated or disconnected palette roots HOLD.

## Opt-in full valid native morph scene replay

The separate `build_typed_morph_source_writer_v1` entry requires the explicit
`MARS_TYPED_MORPH_SOURCE_WRITE_REQUEST_V1` request schema, retaining the same
authenticated source/scene/origin/rights-HOLD fields. Its scope is the entire
valid selected active scene (zero or one standard skin) under the existing
mixed writer restrictions. It is not a face-selection, quarantine, repair or
arbitrary scope-authoring interface. Every raw skin material row must have
valid positive source support. Invalid weights, unused source rows, unknown
required extensions and unsupported source features HOLD the whole request.

The indexed material domain stores a morph control address
`(raw node, target index)` once per mesh instance, shared by all primitives of
the node. Actual morph target basis addresses are
`(raw node, primitive, target index)`; each target uses the exact ordered
primitive-local source vertex rows. For a source-local vertex occurrence
\(x_i\), before the selected material operator acts,
\[
  x_i(q) = x_i + \sum_k c_{n,k}(q)\, \Delta x_{n,p,k,i}.
\]
The exact source skin action applies its normalized raw positive weights to
that pre-operator position, or the native rigid action directly transforms
it. Material points are evaluated corner-first from the resulting posed
vertices. No source bind or frame normalization is introduced. This preserves
nonzero authored default morphs and source motion without inferring physical
controls or semantics.

The supported morph attributes are original POSITION and NORMAL displacements
with matching base primitive attributes. The basis retains exact source
accessor identifiers, including a real present all-zero basis; an absent
attribute is represented by an explicit absent accessor identifier and
arithmetic zero displacement. Tangent and additional morph attributes are
outside this profile and HOLD, even if original base tangent, UV or color
attributes are otherwise retained in auxiliary data. NORMAL deltas are source
data only: this does not qualify any posed-normal direction evaluator.
Primitive morph target counts must agree for a mesh instance.

The source control default is the node's own weights when supplied, otherwise
the mesh's supplied weights, otherwise the glTF implicit zero default. Both
supplied default arrays must have the exact control count and finite numeric
values. An active node with weights but no mesh, or an animation targeting a
matrix-authored node, is rejected. No default or animation coefficient is
arbitrarily clamped to a presumed physical range.

All original TRS and scalar weight channels in each requested clip are
validated before material replay. For scalar weight channels, glTF LINEAR and
STEP values are key-major then target; CUBICSPLINE is key-major, in/value/out,
then target. Cubic tracks must have at least two keyframes. The exact stored
scalar keys/values are sampled with existing native interpolation. Poses
include the original authored default followed by the caller's explicit
source clip and time addresses. The source time hull is computed from both
TRS and morph channels; an otherwise empty TRS set is permitted only for a
valid morph-only clip. All existing request limits (128 clips, 8 times per
clip, 257 total states including default), graph, occurrence, source and
packet resource bounds remain. Additional morph basis/control/curve counts,
cumulative serialized bytes, and per-state basis/control replay query budgets
are preflighted; both actual array and serialized byte checks remain active.

The existing source operator reads the unchanged typed packet schema, checks
the retained controls/curves, and must replay native and corner-first material
responses for the requested states. The selected scene source writer and pure
single-skin writer still reject morph input and retain their existing default
paths. This new opt-in path is bounded authored material replay, not a
complete glTF validation engine, image encoder, animation synthesis, generic
selected-view importer, contact solver, source-rights review or V181 bridge.
No source bytes, authority masks or existing default production worker are
modified.
