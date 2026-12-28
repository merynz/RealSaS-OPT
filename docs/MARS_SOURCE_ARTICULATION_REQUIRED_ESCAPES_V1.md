# Optional exact source articulation escapes

The existing source-only A chart stores signed 64-unit grid cells,
Q8 or Q10 local offsets and exact FP32 escape rows. These are ordered raw
graph occurrences, not inferred controls or semantic labels. The material
domain and the articulation domain are unchanged, including signed exterior
coordinates and the exact +0.5 articulation boundary.

The existing A encoder now accepts the optional keyword-only
`required_escape_rows`, a 1D unique integer NumPy array of valid source
occurrence row addresses. The existing default coincidence closure is
computed first. With nonempty explicit rows, include their **entire exact
numerical source coordinate classes**, then repeat false-coincidence closure
until the source coincidence partition and zero-length source edges are
preserved. The closure only adds whole classes. It cannot remove default
escapes, change cell or local-offset addresses, merge graph occurrences,
change parent/role/ID rows or alter the reference coordinate frame.

None and empty integer arrays preserve the previous default arrays and
diagnostics. The request order is immaterial; invalid type/dtype, rank,
duplicate or out-of-range row addresses are rejected. Stored escape rows
remain the existing sorted uint16 addresses and exact FP32 values from the
raw caller array (including each escaped coordinate's original signed zero).
No new packet ABI or extra native field is introduced.

The existing source articulation precision selector can forward the same
explicit optional request to Q8 and Q10. Every selected precision/escape
configuration still requires its external independent mechanical court.
There is no automatic motion-based escape selection, no default policy
change, and no claim that the chosen escapes are sufficient.

## Motion writer scope

The existing raw source pivot binding accepts the exact default chart by its
unchanged comparison. For a nondefault A packet, the source motion writer
requires canonical sorted escape rows and their exact raw FP32 bytes,
re-encodes the supplied raw graph with those explicit row addresses, and
requires all four authoritative coordinate arrays (cell, offset, escape row,
escape xyz) to exactly match the requested canonical closure, including
dtype, shape and bytes. A missing member of an exact source coordinate
class, a missing mandatory default escape, altered cell/offset or forged
escape value is not accepted. Parent and source-node occurrence binding
remain required by both existing raw-gauge motion writing entry points.

The direct local-delta entry point already receives caller-verified
replay-gauge local deltas; it does not infer raw source pivots, and this
change does not grant it raw source authority. The opt-in source binding
validates the raw FP32 escape values; quantized unescaped rows do not
uniquely identify the caller's original raw FP32 source pivots (or a
higher precision source). Nonescaped quantized chart agreement does not
authenticate exact raw FP32 coordinates; these must be independently
pinned/verified by the caller. Independent source scope hashes and
source-truth evidence remain caller requirements. The
default bundle writer and existing source-only/no-admission behavior are
unchanged. No V181/default worker changes.

## Precision and mechanics are separate

For source reference pivots r and decoded pivots q, let delta_j = q_j-r_j.
Holding raw-gauge sampled local affine deltas fixed, write A_j for the
decoded reference-relative linear part of joint j. The chart contribution
to its raw source point's action error is

```
e_root = (I - A_root) delta_root
e_child = e_parent + (A_parent - A_child) delta_child
```

The action evaluated at the actual decoded pivot additionally contains
A_j delta_j. Both must be evaluated against the appropriate separately
verified source query; they are not interchangeable error measures.
A caller may select exact escape rows based on a source-only motion court
but should retain the evaluated states, split, frame, full typed graph
scope and source pins separately. FP32 raw pivots and stored FP32 local
deltas still have finite precision: even fully escaped FP32 pivot arrays
are not exact FP64 source geometry. Large affine gains can expose that
residual floor. A global absolute error threshold also does not certify
local relative geometry fidelity for tiny auxiliary surface elements: the
separately represented material coordinates may retain finite precision
errors, amplified by motion into relative face-area or edge-length errors.
This A escape option does not change M precision or the exact typed source
operator. Use independent local relative geometry and source motion courts
where required. A passing sampled court does not prove a universal motion
bound, source control authority, inference, training, or product admission.

Synthetic regression covers high-gain raw-point and decoded-pivot queries,
both raw-gauge local affine writer paths, default/empty exact parity,
signed and exterior coordinates, coincidence closure/zero-length edges,
request ordering and scope, malformed and noncanonical escape packets,
and an unchanged external precision court. No private assets or source
actor IDs are included in the fixtures.
