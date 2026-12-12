# V65.5 — native multi-action material goals (2026-12-12)

Parent actual attachment court 2ec24cabcd0bfd4c51543b6394f2ab9e5f9b21d9:
27 material pairs, 1829 pair-state observations, 90 signed trials.
No repeated full-cohort experiment.

## Actual Baron feasibility, independent NumPy/SciPy
Exact SK363 binder f7fd3a9e8460488d5f3b5bb671c0625ffb8216a271aa7e39ef5222f88f7cc710,
control ae161cd88866ee618fd4cced4cebd54b239195852e57dfb001d36b088a8c1b4e,
attachment 25ec2300dcd7fe9c134ce66b150877b1d610dec04ce0a8e00c5e2ea0a81c9c92.
All 21 + 5 + 6 array digests verified. Exact compact CSR corner LBS,
all three material pair IDs and barycentrics preserved. Reference pair
replay agrees with retained attachment arrays within 1e-12.
Explicit diagnostic goal: preserve reference gaps of both wrist-region
pairs in carrier action 64, fixed right elbow 37 at +10 degrees.
Test bounds +/-10 degrees per rotation parameter; not legal limits.
Reviewed free controls 14 (left knee), 35 (left elbow), fixed 37.
Initial residual .0542834006797138; final .053421042405609326;
rank 1, singular values .2440664788074627 and 0. Knee stays zero,
left elbow +2.506916155175457 degrees. Right gap residual roundoff.
Hypothetical expansion, NOT a reviewed control: action 31 left
shoulder xyz rotation-vector parameters plus left elbow, rank 3,
residual .023479543931457056. Add action 39 left wrist xyz,
rank 3, residual .009142746681660206, elbow and wrist parameters
saturate box. No physical authority, no inferred legal axes, no
global infeasibility proof. Expanded trial uses one exponential per
action, not three sequential Euler updates. Exact native full-surface
point-cloud front/side atlas opened, shows reduced left gap but not
complete grip. No new render or collision test.
Positive control: construct reachable targets from left -6 and right
+7 degrees, all three pairs, independent SciPy solve returns
-5.999999999999975 and 6.999999999999927 degrees, residual
4.1897322694044153e-16, rank 2. Constructed target tests algebra,
not authored contact. Diagnostic JSON SHA256
c7ac1d9fe183ee206efc78a81e7e035ca318cb32ca4b20834fb658eb8866de1c;
atlas SHA256 910ce90cd0d451e5030061651f25d3f5cfe545c88f897228ae6596379bbda42f.

## Runtime primitive and actual isolated execution
cb65dff adds models/rss_vnext/native_material_constraint_solver_v1.py,
bounded projected damped Gauss-Newton on explicitly reviewed first-axis
hinge controls, fixed/free disjoint, exact parent-local deltas applied
from same original pose then existing FK and material residual.
Caller supplies numerical box and per-pair tolerance. Rank/singular
values diagnostic, no lock/limit inference. No T/S, graph, bind or
skin modification. HOLD_RESIDUAL returns angles and residual diagnostics
but no pose/world/points. PASS is diagnostic only, not product authority.
cf39b6f adds tests for reachable two-action goal, fixed-command hold,
unknown control rejection and input immutability.

Local isolated execution verified Git blob hashes of four exact modules:
solver 02244b02f284031221b7734445ee482a82d00c6a,
FK cc0e515a2500049c3e2eb84d186c6781d4828903,
parent control ce612acd91e5cede6c4a12a108f818b617850d3f,
pair residual fdb4dfae2d51e979665e22198c7a64acb5f4ba5e.
Existing posed_lbs_from_joint_matrices function extracted verbatim from
animation_ready_mesh.py into minimal local package; full repo import
and full compiler dispatch not executed here. Exact test blob
623468066c53070f12d6aa34841ac1486ce70bda, pytest 2 passed in 1.61s.
Actual Baron same pinned source:
- reviewed free 14,35, fixed 37 +10: rank 1, HOLD_RESIDUAL,
  .0542834006797141 -> .05342104240560936, 33 iterations,
  no pose/world/points returned, right residual 1.1213568087765297e-16.
- constructed reachable all three goals, free 35,37: rank 2,
  PASS_DIAGNOSTIC_GOAL, 3 iterations, max pair residual
  1.4329785040479419e-11, recovered -6/+7 degrees to <1e-8 rad;
  original rotation array unchanged.
- unreviewed action 31 explicitly rejected.
Owner local output SHA256 a506e8afb966579b97aa578706606c81bc5a4a366cef5d8b548da8f0de88a12f.
No model, optimizer, contact or legal DOF claim. Local isolated tests
not whole repo CI. At prior 2ec24ca four CI workflows success,
current-mainline-ci cancelled; new head CI pending.

## Factory boundary decision
Native graph/skin/authored trajectories are the source of actual
mechanical supervision, including moving equipment. The numerical
constraint solver is runtime execution capability; it is NOT another
source teacher for already represented carrier motion.
Material address hypotheses and measured response remain typed
diagnostic evidence; source-authored physical attachment, socket,
pin and legal control permissions remain unknown unless separately
qualified. Do not reject an actor's valid TESSA/AXIS/MIRA native
supervision because an optional constraint target is missing; never
promote an unknown to a negative, locked joint or zero target.
Do not turn a hypothetical expanded shoulder/wrist control trial
into a label. Full generated native runtime remains HOLD until typed
authority, graph/address and product consumer integration are verified.
Next integrated Factory contract: exact per-actor immutable evidence
joins, per-owner positive/unknown applicability, explicit mandatory
versus optional loss masks, rights/split gate, no source privileges in
inference, real multi-actor native forward/backward and capacity before
mini-training. Independent generated IRIS/TRELLIS grid alignment,
complete L2 and physical limits remain separate open channels.
No new notebook needed for this local solver verification.
