# Opt-in corrected-source coordinate and directed-response readback

This extension composes the already authenticated `SourceBindMomentV1` with
the existing coordinate and directed response consumers. It does not select
an operator automatically. Existing uncorrected `MarsSourceCoreV1` and
`MarsTypedSourceOperatorV1` call sites retain their behavior.

A corrected owner has identical original source, face/corner and pose address
scopes but a distinct moment scope (including representation encoding, sidecar,
qualification and authored frame evidence). Its coordinate view uses the
new domain-separated base frame scope
`MARS_SOURCE_BIND_MOMENT_NATIVE_FRAME_SCOPE_V1` binding source + moment.
Only `base_frame="source"` is supported for that owner. Here "source" means
the authenticated retained MARS reference-relative replay chart, NOT a
verified raw authoring or inferred canonical observation frame.
The independent existing coordinate witness schema and purpose remain
unchanged; its base frame token must now refer to the corrected owner. A
legacy core witness, or witness for a different moment encoding, cannot be
reused. No frame is automatically inferred.

A caller first loads the exact source core, authored frame evidence, and
separately pinned moment packet through their existing loaders. The caller
obtains the base scope with `source_base_frame_scope_sha256_v1(moment)`,
and provides a separately trusted coordinate witness and hash for that
owner, then constructs `SourceCoordinateViewV1(moment, ...)`.
Pose calls require explicit pose index, view frame token, original pose
scope and exact moment scope. Surface calls also require the original
face/corner scope. A missing pose index does not select a reference pose
for the corrected operator. Supplying a moment token to an old operator is
rejected rather than ignored.

The order of operations is:

1. Source moment owner evaluates the already weighted sparse bind corrections
   once in the retained reference-relative chart.
2. For a material query, barycentric interpolation happens over the
   corrected posed corners in original indexed face order.
3. Apply the proper similarity to the final continuous point/points.
   Neither material address nor G address/feature is refloored, transformed
   or rewritten. The inverse coordinate view recovers only coordinates.

The old core replay affine/pivot helpers on a corrected view remain
explicitly unavailable; an affine-only readback does not represent the
per-carrier moment correction. The bare moment dispatcher still refuses any
frame override. Authored-bind direct uses its own existing source,
historical or independently verified MARS frame rules, never moment
correction on top.

The existing historical directed material-response loader still verifies
source core occurrence, graph and pose provenance. Its witness can then
evaluate the corrected owner only when its exact original source,
face/corner and pose scopes match and the supplied moment scope is exact.
If a coordinate view is supplied, it must be bound to that very owner and
carry its frame scope. These checks apply even for a witness with no
reviewed pairs. This produces ordered endpoint responses, not inferred
attachments/contact constraints, authority to actuate, legal controls, or
SLR/removal labels.

No V181 bridge, default path change, training, teacher, production, or image
inference admission is introduced. Raw assets, private source evidence,
learned models and Factory metadata are not included in public tests.
