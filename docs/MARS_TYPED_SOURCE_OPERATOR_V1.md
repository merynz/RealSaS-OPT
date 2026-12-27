# MARS typed source operator replay v1 (C1)

This is an explicit, versioned **source-only** extension. It is not an image
producer, teacher, V181 decoder, legal-motion solver, or replacement for the
current all-skin SourceCoreV1. Existing A/B source bundles are unchanged.
C1 supports verified historical typed source packets in their own source
coordinates, with an optional independent source-to-MARS frame witness.
C2 must separately qualify compressed M, G and cross-gauge materialization
before claiming packed mixed source assets.

## Public access
read_mars_typed_factory_source_v1(root, actor, source_manifest_sha256=...,
source_purpose="SOURCE_REPLAY_ONLY"), or load_mars_typed_source_v1 in the
new module. An externally verified SHA256 of MANIFEST.json is mandatory;
file path, byte count, SHA256 and raw source lineage are checked before decoding.
Manifest schema MARS_TYPED_SOURCE_OPERATOR_V1 has source_only:true,
teacher_admission:false, training_admission:false, production_admission:false,
legal_control_claim:false, and entries indexed by actor. Entry keys: version
(exact legacy 1, 2 or 3), source_sha256, sha256, bytes, file. A v1 packet
requires legacy_single_skin_audit:true from an independently reviewed, pinned
source record; only that case migrates an implicit single-skin slot namespace
and empty morph block. Packet schema is exact, not permissive unknown fields.
Legacy raw field schema corresponds to qualified R47 (v1), R48 (v2), R51/R53
(v3) source packets. C1 does not infer an unknown asset's operator tags.

The result retains immutable original occurrence addresses, faces, graph,
scope, local affine states, raw skin values, morph curves and basis via source.
source_binding carries packet/manifest/source and domain-separated face-corner
and pose-scope hashes. Original face and vertex occurrence order is preserved
even if XYZ coincides. Face/vertex addresses include raw node and primitive
IDs; no nearest geometry join. Legacy SLR candidates are not converted to a
different semantic schema or admitted source supervision.

## Four operators
At each stored source state, evaluate full raw local-affine FK W. First
evaluate morph x_v = bind_v + sum(alpha_b delta_bv). Then:
- 0 SKIN: exact positive native CSR, normalized in FP64, weighted
  W_node @ inverse_bind @ [x_v,1]. Raw weights retained. Slot identity is
  (skin, local slot, raw graph node), no duplicate support.
- 1 RIGID_SKIN_HOST: actual mesh node and verified constant path to actual
  skin-ancestor host.
- 2 RIGID_NATIVE: actual mesh-node world affine.
- 3 RIGID_GRAPH_HOST: actual mesh-node constant path to nearest source
  animated ancestor or static root; not restricted to the skin palette.
  Full raw graph and ordered raw path remain in the packet.

Host modes replay W_host @ C_path @ [x_v,1] with C derived from the exact
validated constant local path. Every path node must be constant over all
retained states; in v3 an identified animated path node invalidates the
quotient. The old v1/v2 packets do not carry a complete channel inventory,
so their quotient authority is only sampled source states. Finite singular
source states are valid for direct replay (no reference blend/host inverse,
pseudo-inverse or scale clamp). Inverse-bind slot matrices, by contrast, must
be finite invertible affine maps. Rigid rows have zero skin entries; no
fabricated bone/root or unit skin weight. Zero-skin actors are supported.
Multi-skin is explicitly held as unsupported C1 empirically; slot namespace
remains distinct. Source reference is verified by direct operator replay in
native-relative and historic chart units, not as canonical frame proof.

Morph target and control channels are separately indexed and exact source
primitive occurrence support validated. Coefficient tables are checked
against source STEP, LINEAR and CUBICSPLINE knots at each retained state.
POSITION and NORMAL delta bases are preserved separately, including dormant
bases. This is pre-operator morph, not an output-space residual; multiple
controls cannot be replaced by a single alpha. Raw local base normals are
absent from the qualified legacy packet ABI: local normal-angle claims,
shading and arbitrary world-normal deformation are not supported in C1.
Physical attachment/contact, SLR-removal, legal control and source animation
extrapolation are not supported. No-admission flags prevent inferred labels.

## Queries and frame
posed_vertices(i, frame="source") computes only one state, with bounded
row and weight gathering. iter_poses() streams without allocating S×N×3.
surface_points(face_ids, barycentric, pose_index=...) always deforms each
indexed corner first. Optional expected pose/face scope pins ensure no wrong
address projection. Frame "historical" applies the exact recorded historic
transform once; this is not a MARS cube and can preserve large alternate
scopes and remote geometry. Frame "mars" is HOLD unless a separate externally
pinned proper-similarity witness is supplied.

An explicitly qualified MARS transform requires mars_frame in actor manifest:
state:"VERIFIED_SOURCE_TO_MARS", source_scope_sha256 from no-frame load, the
numeric 4×4 matrix, evidence_file relative path, evidence_bytes and
evidence_sha256. Pinned witness JSON must be schema
MARS_TYPED_SOURCE_FRAME_WITNESS_V1, same source_scope/state/matrix,
source_only:true, training and production admission false. Matrix must be
proper similarity; source reference rows must fit the declared MARS domain.
No implicit normalization/clipping. Caller must independently review the
manifest and frame evidence; code validates binding/math, not subjective
camera/pose truth.

## Validation boundary
Synthetic tests: all four tags, mixed ordered corners, singular reference,
explicit hash/shape/index/graph/host/curve/frame denial, independent morph
controls, no-skin, dormant normal basis, legacy single-skin opt-in, no
teacher/admission. Re-run A/B reader and writer regression. Private source
fixtures remain private. Source replay validation and full source/frame/
semantic admission are separate gates. No standing Factory training registry
or compiler invokes this entry point by default. C2 must share A/B occurrence
validation, qualify exact source-to-MARS transform and reference/bind operator
precision (especially R41 near-singular amplified errors), and never leak
legacy source packets into an image-conditioned producer.

Raw source/face/pose address scope tokens intentionally remain stable across an
authorized coordinate-frame rebind for the same exact packet. They are **not**
coordinate-observation tokens. For coordinate-bearing consumers,
frame_scope_sha256(frame) supplies an independent frame token, bound to the
authenticated manifest, exact affine matrix, raw packet and, for MARS, its
verified witness bytes. posed_vertices and surface_points accept an optional
frame_scope_sha256; mismatched tokens (including the same raw packet under a
different frame witness) fail closed. Callers carrying external coordinate
observations must supply this token as well as the applicable raw address scope.
