# Optional strict exact-atom collision guard for relation-chart transport

The existing optional MARS relation chart has code
`z = (u.T @ B - center, (sum(u) - h_mean) / h_scale)`,
where `u_j = sqrt(w_j)`.
If two ordered graph occurrences have numerically identical atom rows
(B_i=B_j), swapping their amplitudes preserves both terms exactly in
the mathematical chart. This is not permission to merge the occurrences.
Their actual joint motions and source weights may differ, even if their
role-free geometric descriptors coincide. In particular, transporting an
approximate readout from an equal-atom graph to one in which the rows
become distinct can silently transport the wrong carrier.

This addition preserves the existing default approximate codec and
transport, V181, source graph occurrence order, and external exact W32
authority. It provides two opt-in interfaces:

- `relation_atom_collision_diagnostics_v1(B,W)`: exact numerical atom
  equality classes, active classes/weight-row counts, per-class and overall
  summed collision mass and maximum per-row collision mass. The supplied W
  may be source-authoritative or approximate, but the diagnostic itself
  grants no authority. Class indices are local row addresses; no actor
  IDs or private parameters exist in this API.
- `transport_relation_chart_v1(...,strict_ambiguity=True)`: fail with
  `RelationTransportAmbiguityHold` (a ValueError) if an exact duplicate
  class has positive assigned mass in the decoded source W, in the
  reindexed destination W before encoding, or in the destination decode
  after optional FP16 quantization. The exception carries `stage` and
  `diagnostics`. It makes no repaired output. A passing strict invocation
  adds the three checked diagnostics to the ordinary result and continues
  to label it approximate/non-authoritative. Omitting the switch leaves
  the old approximate return keys and numerical behavior unchanged.

## Precision and scope

Equality is exact componentwise numerical equality after the existing
finite float64 atom conversion; signed zero equals zero, but a different
representable component is not equal. No epsilon, approximate clustering,
or nearest-neighbor ties are introduced. Active means any strictly
positive W component within a class. Even if NNLS roundoff creates tiny
positive leakage, the strict mode holds instead of selecting an arbitrary
detection tolerance. Thus a class inactive in actual authored source W can
trigger HOLD after approximate readout. This conservative audit is not a
new default source admission gate. The current approximate decoded W is not the source
authority: zero mass in it does not certify inactivity in a true unknown
preimage. This guard is intentionally narrower than an injectivity proof.
Near collisions and general nullspaces, including unrestricted J>64,
remain outside its guarantee. It never makes an exact-weight authority
claim. Callers requiring authored motion must retain or use the separate
exact source W32 scope; missing source identity is a HOLD, not a guessed
carrier.

Synthetic tests demonstrate coincident sibling atoms with equal chart
codes under a support swap, different prescribed motion, source splitting,
destination collapse, exact-zero vs positive-subnormal handling,
simulated destination leakage independent of NNLS platform, and unchanged
nondiagnostic behavior/permutation. No private source asset, fitted
parameter or actor ID is used in the tests.
