# Optional strict exact-descriptor/atom collision guard for relation-chart transport

The existing optional MARS relation chart has code
z = (u.T @ B - center, (sum(u) - h_mean) / h_scale), where u_j = sqrt(w_j).
If two ordered graph occurrences have numerically identical atom rows,
swapping their amplitudes preserves both terms exactly in the mathematical
chart. Exactly equal effective descriptors (the finite role-free graph
features after the pinned fit standardization and clipping, *before* any
RFF or projection matrix arithmetic) likewise define identical mathematical
atoms. However vectorized BLAS/RFF/projection kernels can round identical
descriptor rows to different representable floating-point atom values.
Exact descriptor equality is therefore checked independently of projected
atom equality. Distinct raw graph descriptor rows may become exactly equal
after clipping; this is an exact collision of the effective function, not
a distance tolerance. Distinct projected atom rows whose effective
descriptors are also distinct are not merged, even one ULP apart.

Equal descriptors or projected atoms do not authorize merging occurrences.
Actual joint motions and source weights may differ. Transporting an
approximate readout from such a graph into one where those rows become
distinct can silently transport the wrong carrier.

This guard preserves the existing default approximate codec and transport,
its projected atom bytes, V181, source graph occurrence order, and external
exact W32 authority. It provides two opt-in interfaces:

- relation_atom_collision_diagnostics_v1(B,W): unchanged B-only exact
  numerical projected atom equality classes and active class/weight-row
  counts, per-class and overall collision mass. It cannot detect exact
  preprojection descriptor equality when final rounded atom rows differ.
  Supplied W and local graph row addresses grant no source authority.
- transport_relation_chart_v1(...,strict_ambiguity=True): refuse active
  classes in decoded source W, destination reindexed W before encoding, or
  destination readout after optional FP16. The class is the conservative
  transitive union of exact effective descriptor equality and exact
  projected atom equality. RelationTransportAmbiguityHold (ValueError)
  carries stage and diagnostics, including exact_effective_descriptor_groups
  and exact_projected_atom_groups within each merged collision class.
  It makes no repaired output and does not rewrite descriptor/atom/chart
  values. Passing invocation adds ambiguity_diagnostics with the three
  checked stages and remains approximate/non-authoritative. Omitting the
  switch leaves old approximate return keys and numerical behavior unchanged.

## Scope and precision
Equality is exact componentwise numerical equality, signed zero equal to
zero; no epsilon, proximity clustering, or nearest-neighbor ties.
The raw graph descriptor E is the existing representation;
the effective descriptor is D=clip((E-edge_mean)/edge_std,-6,6). Exact
D equality is checked before any matrix projection and does not depend on
whether vectorized projection rounds the same row identically.
This is not a complete graph automorphism test, universal mathematical
injectivity proof or near-collision clamp. Transitive union is conservative:
the recorded groups distinguish which exact equality justified merging a
diagnostic class, not a claim every final finite projected atom is identical.

Active means any strictly positive W component within a class, including
positive subnormal leakage from approximate NNLS. A class inactive in
actual authored W can trigger HOLD, and zero decoded mass doesn't certify
true class inactivity. No default source admission change. Near collisions
and general nullspaces (including unrestricted J>64) remain outside the
guarantee. Missing exact source identity is HOLD, not a guessed carrier.

Synthetic tests demonstrate exact same-descriptor sibling support swaps
with an exact shared mathematical atom, different prescribed motion,
source splitting, destination collapse, deliberate one-ULP final projection
row differences at each strict guard stage, clipped exact descriptor
aliasing, distinct-descriptor exact projected atom collisions, transitive
class union, and no tolerance-driven merge of distinct one-ULP atom rows.
Exact-zero versus positive-subnormal leakage tested independently of platform
NNLS, plus nonmutating atom bytes, unchanged default behavior and permutation.
No private source data or fitted parameters are included.
