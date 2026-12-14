# V65.5 — finite native affine material-goal adapter, actual 2026-12-12

## Owner and contract
Commit 3a0cf606ec3f4c82ccdeef8d16bb3360cfa1c3b9 extends the existing
compiler/realsas_compiler_core/mechanics_multigoal_solver_v1.py.
Both the old declared rigid multi-goal path and the native research adapter
call the same bounded TRF numerical kernel with unchanged method, bounds,
max_nfev and 1e-10 xtol/ftol/gtol. No existing rigid dispatch changed.
Native adapter uses existing native_local_trs_worlds_v1,
native_material_pair_points_v1, native_material_pair_goal_residual_v1 and
native_affine_material_goal_jacobian_v1. No new FK, LBS, optimizer or
material-address representation; old experimental solver retained.
CPU float64; compact exact addressed corners permitted; no source
teacher access in the execution function.

For action k, v_k = sum_i q_i u_i, R_k(q)=Exp([v_k]_cross) R_k(original).
T/S unchanged. The differential is J_l(v)u, with
J_l=I+(1-cos(theta))/theta^2 [v]_cross
+(theta-sin(theta))/theta^3 [v]_cross^2. Small-angle series used near zero.
Normalize each effective instantaneous direction for the prior unit-axis
Jacobian and restore its norm by the chain rule. No successive Euler
composition, no unqualified rigid approximation. Explicit independent
orthonormal basis per action, bounded coefficient box contained below pi,
fixed and free disjoint, root excluded in this research adapter.
These are numerical policies, not inferred physical DOF, actuation or limits.
Goal postcondition evaluated in chart units for every selected material
pair. Optimizer success alone insufficient. HOLD publishes no pose, points
or world transforms. PASS_DIAGNOSTIC_GOAL is not release/physical authority.

## Real actor test
Same immutable Baron SK363 binder, control, attachment pins from
BUSTED_V655_NATIVE_AFFINE_GOAL_DIFFERENTIAL_ACTUAL_20261212.md:
f7fd3a9e8460488d5f3b5bb671c0625ffb8216a271aa7e39ef5222f88f7cc710,
ae161cd88866ee618fd4cced4cebd54b239195852e57dfb001d36b088a8c1b4e,
25ec2300dcd7fe9c134ce66b150877b1d610dec04ce0a8e00c5e2ea0a81c9c92.
All 21+5+6 arrays and matching state/lineage pins rechecked.
Eight free candidate directions, actions 26/31/35/39; right elbow 37
fixed +10deg where specified. Per-coefficient +/-10deg numerical box;
not total joint angle or legal authority. Existing exact face+beta pairs.
Independent NumPy native FK and CSR corner LBS recomputed final residual
at returned numerical parameters, agrees within 1e-12.

| Case | Initial max chart residual | Final max | NFEV | Result |
|---|---:|---:|---:|---|
| fixed grip reference goal, left/right pairs | .05428340067971409 | .004833643258558501 | 30 | HOLD |
| independently constructed reachable multi-axis target, 3 pairs, nonzero seed | .032872018561917404 | 5.2941507655041255e-11 | 5 | PASS diagnostic |
| authored state 5, its own 3 observed gaps | 8.673617379884035e-19 | same | 1 | PASS diagnostic |
| authored state 11, its own 3 observed gaps | 1.7482234731686756e-18 | same | 1 | PASS diagnostic |
| authored state 17, its own 3 observed gaps | 1.5332934166833742e-19 | same | 1 | PASS diagnostic |

Max finite-coordinate Jacobian error (central difference h=1e-5, seeds
and solved parameters across five calls): 2.7105810651573137e-11.
Constructed target is position-gap reachability only, not authored contact;
8 parameters, effective task rank 3, so no unique recovered control vector
asserted. Authored-state tests use own observed gap at same pose and verify
zero-command preservation, not retarget generalization. Independent
checks on these cases use actual full native graph, corner LBS, and
no invented control constraints.
Opened full actual geometry front/side point-cloud atlas; constructed
target has visibly nonzero left-hand gap as intended, so diagnostic PASS
must not be misreported as true grip. No collision or continuous dynamics.

## Regressions and provenance
Test commit 2806f83c9948231a868867cfecdb24f9343a903a, test blob
85f3f70cec16054e969012800fd3ae422d364184 verified against local.
Local isolated CPU pytest 5 passed (2.04s): nonzero SO(3) derivative,
mixed-skin anisotropic finite multiaxis target, immutable original pose,
HOLD without pose, duplicate basis/fixed overlap, chart/resource guards.
Local owner extraction uses existing FK/material residual/LBS function
bodies and previous exact affine differential, not complete repo package.
New adapter readback length 7360, FNV64 8f39c0204b02ed3 matches tested
source, shared kernel definition + two call sites. Full repo imports,
legacy solver regression, production dispatch and full model F/B not run.
CI skipped on these research commits to preserve quota.
Local RESULTS.json byte SHA256
33a2d3de111c7575b99ce484d2299983fb25931ec44449ed813a385171f63968;
atlas SHA256 a16fd5c47ea80b0a0f8a229d6efd1f6e8924c72781fd4cbc088b1bd97b4dbefe.
Local artifacts, not claimed uploaded to Drive.

Next: actual helper/twist path evidence, source authored controls/metadata,
directed host-only response and phase-specific contact qualification.
Native adapter is a nonshipping research capability, not authority or
native generated runtime integration. All existing HOLD/rights/split/
teacher/training gates unchanged. No new notebook required for this step.
