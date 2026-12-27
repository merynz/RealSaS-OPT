# MARS source coordinate view V1 (C2a)

This opt-in source-only primitive is **not a canonical source writer**.
It leaves the existing A/B and C1 source owners and default dispatch
unchanged. A proper coordinate transformation may be applied to decoded
source points without changing material, face, graph, weight or pose
addresses. It does not right any particular actor's canonical frame,
qualify a camera observation, or produce image-conditioned information.
No Factory, teacher, training, visual or product admission is granted.

## Proper similarity

With a homogeneous column-vector convention, let

`H = [sQ,t; 0,1]`, with `s>0`, `Q^T Q=I`, `det(Q)=+1`.

The implementation checks finite homogeneous matrices, uniform positive
scale, proper rotation and bounded invertibility without projecting onto a
nearby rotation. Numeric preconditions are 1e-8 <= s <= 1e8 and finite
translation and inverse translation each bounded in absolute value by 1e8.
These are coordinate-view arithmetic guards, not limits on raw asset units
or a promise of high precision at the extreme range. No reflection,
projective map, shear, anisotropic scale, clipping or automatic front
selection is accepted.

Points transform by H; vectors such as velocity by sQ; unit normals by Q;
oriented differential area vectors by s²Q. A full finite sampled skin affine
changes by `T' = H T H^{-1}`, including a singular posed state. The
material skin simplex and material corner addresses do not change. In the
specific MARS source replay gauge `H_j=[I,p_j]`, with transformed pivots
`p'_j=H p_j`, local observed deltas transform instead by
`Delta' = L Delta L^{-1}` where `L=[sQ,0;0,1]`. Full H conjugation of
these local deltas is incorrect. FK in the transformed replay gauge must
match the conjugated sampled global skin affines.

The replay gauge is not an authored joint local frame, independent legal
motion or an IK control variable. Do not apply this delta conversion to
raw glTF authored local TRS, inverse bind matrices or C1 typed operators.
For a C1 raw operator, transform final posed points after its native
operator/morph/host-path replay; the raw operator contract is untouched.

## Orthographic camera13

The archived camera13 convention consists of one position (3), unit
right/up/view direction rows (9), and one positive orthographic
half-extent (1), in the already declared input coordinate frame.
For a proper similarity, camera position transforms by H, all three axis
rows by Q, and half-extent by s. For point x, subtract the camera position,
project onto the three rows, and divide the first two components by the
half-extent. Simultaneous transformation preserves normalized UV; the
third, signed metric depth scales by s. This is not an alpha/ray raster
validation. A camera reorder requires an explicitly supplied complete
new-to-old permutation; the code does not infer front from the source mesh,
anatomical role labels, apparent symmetry or support counts.

## Separate coordinate-view scope

The existing raw source, face/corner and pose address bindings are retained.
Core V1 has its already stored native source/MARS chart coordinate frame;
C1 has separate source, historical and (only when independently witnessed)
MARS frame tokens. This primitive supplies an additional **coordinate-only**
scope. An externally verified witness JSON (strict fixed schema
MARS_SOURCE_COORDINATE_VIEW_WITNESS_V1, SHA256 and exact byte content) records
source scope, base coordinate frame and its token, frame name, proper
similarity matrix, source-only purpose and false admission fields. It
defines the transformation, not a reviewer approval. A new frame witness
always makes a new view token. It does not create or migrate a material
or pose-address scope. A coordinate-bearing query must supply the matching
view frame token. The readout refuses a stale/fabricated token or a C1
MARS frame that has not already been independently qualified.

```python
from models.rss_vnext.mars_source_frame_v1 import SourceCoordinateViewV1

view = SourceCoordinateViewV1(
    verified_source,
    witness_bytes=verified_coordinate_view_bytes,
    witness_sha256=independently_checked_coordinate_view_sha256,
)
vertices = view.posed_vertices(
    pose_index, frame_scope_sha256=expected_view_scope,
    pose_scope_sha256=expected_raw_pose_scope,
)
points = view.surface_points(
    face_rows, barycentric, pose_index=pose_index,
    frame_scope_sha256=expected_view_scope,
    face_corner_scope_sha256=expected_raw_face_scope,
    pose_scope_sha256=expected_raw_pose_scope,
)
```

The witness is supplied from prior reviewed evidence; do not recompute its
trust pin or expected scope from an unverified source simply to pass the
check. View source references retain immutable raw M/A packets, original
parent/node/face order, original exact W authority and original G coordinates,
features and link masks. No native lattice cells are changed, no re-floor
of decoded material points is used, and no rotation/equivariance of
pretrained G channels is assumed. An inverse continuous point transform
may be used to query a verified original coordinate domain; it is not a
new G lookup or a substitute for stored discrete material links.

## Canonical materialization remains separate

To move from a coordinate-view candidate to a new canonical source bundle,
independently confirm actor front/axes, framing, scale, geometry and graph,
actual source pose covariance, camera order, exact per-pixel owner/depth/ray
bindings and any semantic/attachment evidence. A proper rotation with exact
projective covariance alone is insufficient. The new native G encoding
and its sparse links must be freshly qualified under the intended source
frame; a current pretrained G feature row cannot simply be rotated. New
M/A/G/W/motion packets and manifest need an independently rebound source and
observation scope, using the appropriate source-only writer (mixed source
materialization remains open). Preserve original raw source evidence and
do not automatically promote the candidate, modify Factory rights/splits,
or change the default image/Compiler path.
