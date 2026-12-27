# MARS optional full-amplitude relation row carrier V1

## Scope and rationale

This is an optional numerical readout for explicitly supplied nonnegative
amplitudes in a current graph-occurrence domain. It complements, but does
not replace, the graph-conditioned 64-channel relation chart. It has no
source-weight loader, source supervision, source-derived row selection,
learned escape classifier, graph matching, legal control claim, or
training/production admission. It is not installed into the default
source readout or a V181 interface.

The independent W32 source authority is an offline source/evaluator
contract. It cannot be an inference fallback. The full-amplitude row
carrier can instead contain explicitly supplied amplitudes from a future
qualified producer, in that producer's current M/A occurrence domains.

The clean continuous teacher construction already exists:
use the verified source graph to build atoms and call
`encode_relation_chart_v1(W, B, fit)` on exact, separately acquired
source supervision. No second teacher-construction API is needed. A separate
source-only continuous round-trip certificate can distinguish chart capacity
from historical storage precision. Historical compact storage error tails
are not by themselves valid learned escape labels. Consequently this
optional format is not a recommendation to train an escape head without
independent qualified target evidence.

For unrestricted dense distributions with graph size exceeding the
linear chart rank, distinct amplitudes can have the same R64 code.
Historical mathematical witnesses demonstrated such collisions. A
rank-aware pseudoinverse/nullspace residual extension was less efficient
and less numerically stable in FP16 than the explicit positive amplitude
fallback. Thus the optional distinct carrier is warranted as an escape
format if future verified source corpora or producers actually require
it; it must not become a mandatory parallel model output.

## Numerical semantics

For a caller-supplied row vector $a(m)\in \mathbb R_{\ge0}^{J}$ with at
least one strictly positive value, the readout is

$$
w_j(m)=\frac{a_j(m)^2}{\sum_k a_k(m)^2}.
$$

The implementation first divides by the largest magnitude in each row,
then squares and normalizes in float64. Arbitrary positive scaling of a
row therefore does not change its distribution. Every output row is
finite and nonnegative, with unit sum to numerical precision. Negative,
all-zero, nonfinite or malformed amplitude rows are rejected. Full graph
column occurrences are retained; there is no top-k or nearest-joint
restriction. A finite-precision amplitude representation is not exact
W32 authority.

## Explicit replacement and binding

- `FullAmplitudeRowsV1` declares material and graph domain SHA256 scopes,
  expected compact-weight value digest, material/joint extents, a sorted
  unique list of material occurrence row indices, and an amplitude
  matrix with rows corresponding to that list and columns corresponding
  to the current graph occurrence order.
- The caller must independently verify the material and graph domain
  scopes (e.g. pinned source packet hashes in an offline source test, or
  verified produced occurrence packet scopes in a future producer).
  This pure readout checks equality; it does not verify what a scope
  means, invent a scope, retrieve a file, or trust an unverified source.
- `compact_weight_digest_v1` binds numerical compact weights in canonical
  little-endian float64 with exact shape and version prefix. It is not a
  raw archive-byte checksum. Authenticate external packets separately.
- `replace_compact_rows_v1` requires matching material/graph scope,
  matching compact matrix shape and exact numeric digest, then replaces
  only the declared rows. Remaining compact values are unchanged.
  The entire compact matrix must be a valid finite simplex before
  replacement, and invalid/missing escapes fail closed.
- An explicitly empty carrier is a no-op that returns immutable output.
  There is no automatic selection of rows from WTV, reconstruction
  residual, confidence, support, or source truth.
- Do not apply an old packet to reordered materials or graphs. Any
  deliberate reordering/edit requires an explicitly verified new scope,
  appropriately reordered rows/columns, and new compact-value digest.

A re-encode residual or good finite source-motion replay cannot generally
detect a dense latent collision at inference. If the carrier choice or
values lack evidence, the system must not manufacture source authority.

## Qualification

The public test suite uses only synthetic arrays and covers stable
normalization, explicit row replacement, empty carrier, numerical content
binding, immutable output, graph/material scope and extent mismatch,
duplicate/unsorted/out-of-range row indices, negative/all-zero/NaN/Inf
amplitude, malformed dtype/shape and invalid compact base.

A separate private replay reproduces the historical source-only
amplitude substitution and historical synthetic dense collision witness
readouts. The test harness may use exact source supervision for diagnostic
selection and evaluation; the numerical replacement module cannot.
These source-oracle tests are not learned mask selection or inference
validation. No private source data, fit coefficients, names or source IDs
are included in the public implementation/tests.

Private verification includes exact-address source replay, explicit
substitution parity, preserved untouched rows, independent stress responses,
and synthetic dense collision witnesses. Aggregate results and actor-specific
source material stay in separately verified private evidence. These are tests
of numeric readout and source-only evidence, not proof of an inferred escape
mask or general-purpose joint authority.
