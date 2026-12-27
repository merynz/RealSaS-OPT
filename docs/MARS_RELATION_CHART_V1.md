# MARS optional compact relation chart (source-only, V1)

## Boundary

The exact source weight authority remains `MarsSourceCoreV1.W`, read
from the independently pinned W32 sidecar. This optional chart is a
separate, opt-in source diagnostic and future learnable relation domain.
It is neither an exact source-weight substitute nor a V181 adapter,
Factory admission mechanism, image producer, authored graph authority or
legal animation-control parameterization. No fitted coefficients,
actor-specific packet, source ID, material row ID, weights, or sample motion
are bundled with the implementation. All source payloads and trust roots
are supplied privately by the caller.

This is a readout and continuous latent encode/transport implementation,
not an automatic precision-escape writer. The qualified historical source
storage can be loaded and compared; source-only precision selection requires
an independent mechanical certificate, not a threshold guessed at inference.

## Mathematical domain

For an ordered source articulation forest with $J$ distinct joint
occurrences, $A=(p,\pi)$, the fixed role-free R177 feature mapping
$g_A(j)\in\mathbb R^{203}$ contains continuous pivot, parent pivot and
edge-length features, depth/degree and bounded chain-family context. The
historical direction and role feature positions remain zero, preserving
the fitted layout. Graph row ordinals do not provide semantic features.
Identical positions are not merged; root/parent topology is explicit.

The caller-pinned 240 RFF atoms and 63-dimensional projection define
$B_A\in\mathbb R^{J\times63}$. Let $w(m)\in\Delta^{J-1}$ be a
nonnegative simplex row for one material occurrence $m$. The encoded
chart is

$$
 u(m)=\sqrt{w(m)},\quad
 z_{1:63}(m)=u(m)B_A-\mu,\quad
 z_{64}(m)=(\|u(m)\|_1-\mu_h)/\sigma_h.
$$

All $J$ joint occurrences enter the encoder and decoder; no nearest
joint cap, top-four support assumption, or semantic collapse is imposed.
The readout reconstructs $h=\mathrm{clip}(\sigma_h z_{64}+\mu_h,1,\sqrt J)$.
With $c=100\max(1,\max_j\|B_A(j)\|_2)$, solve the pinned nonnegative
least squares

$$
 q^*=\arg\min_{q\ge0}
 \left\|B_A^\top q - (z_{1:63}+\mu)^\top/h\right\|^2+
 c^2(\mathbf1^\top q-1)^2.
$$

Then $u' = hq^*/(\mathbf1^\top q^*)$ and $w'_j=u_j'^2/\|u'\|_2^2$.
A numerical NNLS fallback must converge or fail closed. The L1 term
is soft; publish the post-L2 L1 error and clipping count, not an exact
L1 constraint claim. Each returned distribution is a finite simplex row.

For unrestricted dense distributions the representation cannot be
universally injective. When $J>64$, a nullspace of the augmented linear
atom matrix can contain distinct positive amplitudes with identical
latents after equal-norm normalization. Synthetic tests demonstrate this
constructively (e.g. $J=68$). Low physical error over a finite source-motion envelope
does not imply exact material-to-joint addressing or arbitrary-motion
equivalence. The appropriate authority for exact weights remains W32.
A future adaptive dense amplitude carrier may be separately justified;
it must not silently infer a missing source distribution from a compact
collision (R375–377 mathematical witnesses).

## Qualified stored format

The stored R316 component representation uses 64-value FP16 component
means, I8 per-occurrence residuals, FP32 channel scales, and explicit
sparse FP16 residual exceptions. Reconstruct in float64; apply element
exceptions; add component means; round once to FP16. R324 stores explicit
FP16 row-level precision escapes after independently measured source
motion/cut/near-pair violations. Apply the row escapes after initial
rounding. The precision file must reference the exact original base-byte
SHA256. It is not a source category or label. The ordered material
occurrences and raw graph are bound to the verified source manifest.
R365 uses the qualified source pivot precision. R378/R379 preserves ordered
material and face-corner addresses; do not regenerate source rows using
nearest positions or lattice flooring.

`load_source_relation_chart_v1(core_root, source)` is opt-in, accepts a
previously verified source-core object, checks the corresponding manifest,
M and A packet values, all R payload bytes, and the external fit payload
SHA. It only reads verified data, never packaged Python modules. It
returns an immutable code, atom matrix and approximate weights plus
diagnostics and content bindings; exact source W is untouched.

## Coordinate-dependent transport

For a verified unchanged graph topology (identical ordered occurrences
or explicit exact row permutation), the relation chart changes when
pivot coordinates change:

$$
 T_{A\to A'}(z)=E_{A'}(D_A(z)).
$$

The transport uses **current decoded W**, not true source W as a target.
If graph rows are permuted, apply the explicit destination-to-source
bijection to W and verify the parent forest transforms consistently.
Never infer a row mapping from XYZ. Added or removed joints require a
separate, explicitly qualified remapping contract. Reconstruct the atoms
in the destination chart. Quantization to FP16 is explicit to reproduce
R373; keep continuous feasible W across repeated edits when possible.
No physical rig pose legality, arbitrary deformation, or learned
transport robustness is claimed.

## Acceptance tests

- The public test suite uses purely synthetic fits/graphs/weights.
- Validate exact mathematical formula, graph permutation and coincident
  occurrences, signed exterior pivots, positive simplex, storage exception
  order, exact byte-pin binding, corrupt values/indices, and a constructive
  noninjective dense chart collision.
- Privately replay the historical R365/R378/R379 packet: p/parent graph
  and all stored FP16 code rows exact, historical atom dictionary and
  approximate W decoded bit-exact in the pinned numerical environment.
- Independently compare against pinned exact source CSR and full authored
  source-motion matrices, native occurrences and corner-first P1 surfaces,
  plus conflicting near-occurrence pair responses. Retain the exact W32
  readout as separate authority. These tests do not admit image generation.
- Reproduce no-target transport against decoded current W. The source
  motion envelope and mathematical synthetic collision witnesses are
  diagnostics; never use witnessed source truth to make inference choices.

### Private qualification aggregates (no source assets published)

15 independently pinned source actors, 205,561 material occurrences,
90,000 original P1 samples, 902 authored state records and 3,763 conflicting
near-material pairs. Exact code, graph feature/atom and approximate
historical W parity passed all rows. On the actual authored train/held
states: zero native/P1/near-pair errors greater than 2/1024 or .05.
Held maxima 0.001726594 native, 0.000832814 P1, 0.000293350 near-pair.

Despite this finite physical replay, maximum WTV between compact R64 and
raw source truth is **0.4016386**, with row-weighted mean 0.000840585.
Exact source W32 maximum WTV against the pinned original FP32 source
weights is only 2.34e-8. Compact WTV tail counts greater than 0.001, 0.01, 0.05 and 0.1 are respectively 43,744, 1,939, 228 and 86 of 205,561 rows. These are distinct evidence lines and must remain
distinct. Source weights and source authority file bytes remain unchanged.
The chart was visually compared at fixed gauge on all 15 actors, with zero measured P1 samples above the stated threshold. The actual fit/actor evidence and boards remain private. No training or production admission is granted.
