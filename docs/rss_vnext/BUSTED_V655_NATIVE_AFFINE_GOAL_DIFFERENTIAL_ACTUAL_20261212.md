# V65.5 — Baron sampled controls and native affine goal differential (2026-12-12)

Candidate only. Existing compiler mechanics_multigoal_solver_v1.py gains
native_affine_material_goal_jacobian_v1 in commit 8c991e8635e151f3a7365316c25ad64f76fb9ade.
No replacement production solver, no existing rigid solver dispatch changed.
Analytic derivative for instantaneous parent-local rotation at supplied pose:
C = A_parent [u]_cross A_parent^-1. For each descendant influence,
d(w_j M_j x) = w_j C(M_j x - pivot); sum influences first, then barycentric.
For the carrier-local target, d(A_anchor g_target)=C A_anchor g_target
if anchor descends from the actuated action. Output origin cancels.
This is not the derivative of arbitrary finite exponential coordinates:
chain rule/relinearization still required before feeding existing optimizer.
No permissions derived from axis directions.

## Actual data
Baron exact binder f7fd3a9e8460488d5f3b5bb671c0625ffb8216a271aa7e39ef5222f88f7cc710,
control ae161cd88866ee618fd4cced4cebd54b239195852e57dfb001d36b088a8c1b4e,
attachment 25ec2300dcd7fe9c134ce66b150877b1d610dec04ce0a8e00c5e2ea0a81c9c92.
Verified all 21+5+6 array pins and matching lineage/state ids.
Drive TRS 1rZX0HTr2vNfmg7TLjdxGHRsMR2WO76k7, binder 16EyxTMfbpOIIwl4QLT8cGwsPzkN9XR31;
control 1-j1KJ9bgHcFyD08e7KHDyipS5OzKiOvx and 19l6AFwD6vYj9ueV4PQ1m8VZlEPTa-TUE;
attachment 1gsL3k7ODjAcWciina5fngI4HH2_4bxjJ and 1oZ5iIsCrTLlJ6qj2rMbVl-hi4lFzACDp.
Recomputed exact selected corner LBS, all 18 states, point max abs 5.5511e-16.
17 sampled directions from 8 shoulder-girdle/arm actions (within-clip
rotations >0.1 degree, singular moment fraction >=.01; exploration choices,
not legal rank or limits). Independent NumPy central difference h=1e-5 over
18 states x17 columns x3 material pairs, max abs error 4.38707e-11.
Exact new owner helper extracted for local CPU test: independent derivative
agreement 2.22045e-16. Three synthetic local isolated regressions passed
(mixed skin + anisotropic ancestry + moving anchor, invalid axis/address).
No whole-repo import/CI, network DNS unavailable. GitHub connector commits,
skip ci for quota. No model F/B.

## Diagnostic feasibility
Fixed reviewed right elbow +10 degrees; target both wrist-pair reference
gaps. Independent SciPy TRF uses existing compiler method and tolerances,
not production dispatch. Parameter box +/-10 degrees PER coefficient;
basis-dependent numerical experiment, not total joint angle bound or
observed motion envelope or legal authority. Reference local gap changes
within authored clip: left max norm drift .0078842, right .00500489;
therefore exact fixed source socket not established. Do not use
gap consistency alone to infer contact or authored constraints.

| Free candidate directions | Left residual chart L2 | Status |
|---|---:|---|
| reviewed left elbow | .0534210424 | HOLD |
| sampled left shoulder + elbow | .0234795439 | HOLD |
| add sampled wrist | .0172954712 | HOLD |
| add sampled clavicle | .0048336433 | HOLD |

Initial .0542834007, right residual ~1.11e-16 throughout. Last trial
reduced left residual ~91.1%, did not reach 1e-5 tolerance. Do not
compare sampled wrist basis box to earlier arbitrary xyz box as equivalent
physical domain. Full-surface real indexed LBS front/side point-cloud
atlas reviewed: improvement visible; no contact/collision verification.
No source authority: numerical optimizer can extrapolate sampled directions
and amplitudes; do not publish trial pose as qualified runtime output.
Local full JSON byte SHA256 760eb4998d7828b3a3f623cd4e181b8948a26bbe0a07c295af5d5c26d54711b3.
Actual local results and atlas not claimed uploaded to Drive.

Next: adapt existing multi-goal optimizer via shared residual/parameter
adapter, explicit finite-coordinate derivative or relinearization,
postcondition gates; inspect original source constraint metadata and
helper/twist chains, characterize independent endpoint control and
phase-varying relation. Preserve native teacher coverage independently.
No legal DOF, physical socket, teacher/training or generated runtime
admission. No GPU notebook needed for this CPU diagnostic.
