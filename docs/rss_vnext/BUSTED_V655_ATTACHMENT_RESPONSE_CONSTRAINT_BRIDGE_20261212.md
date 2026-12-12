# V65.5 — native material attachment response / constraint bridge (2026-12-12)

Parent 82217fbc19ee940000ebe962a838ad10172b3cc1: all five CI
workflows completed successfully. Retain all prior FRAME, L1 and
observation courts. Do not repeat full LBS/renderer experiments.

## Actual Baron intervention, independent local NumPy
Exact SK363 current binder f7fd3a9e8460488d5f3b5bb671c0625ffb8216a271aa7e39ef5222f88f7cc710,
control receipt ae161cd88866ee618fd4cced4cebd54b239195852e57dfb001d36b088a8c1b4e,
lineage b89d223cd2288fc6699949442093eb907f5634bc0b186df0e4f0c385fcc3a5de,
carrier review d5cda98e4678c73d5f24cb434138b971d80330afb5bb3749060037a9b8ee4f29,
role receipt 3db4d32a906f8963fb4e174dde84d0c9cd821c3dcf62ca214ebb543f534fbeed.
Verified 21 TRS, 5 control array pins, carrier ordered face digest and
role ids, independent reference LBS error 1.9085364297858135e-15.
Weapon face range [29730,35342), 3181 vertices, every vertex has only
action 64 / source node 68 at weight 1. Under right wrist and right
elbow native subtree; not in left wrist/elbow subtree. Do not add a
redundant rigid socket to already working native carrier.
Original nearest pair 31977/15716 has mixed pelvis/lumbar holder,
NOT hand contact. Prior geometric proximity must not be a grip label.
Observed gap .00018066133513771796 to .011289466333733013.

For each reviewed wrist, choose candidate body faces entirely supported
by its native subtree (989 faces each), in host interval [0,28354).
Finite beta-grid denominator 4, nearest sampled weapon/body points.
This is an upper bound on distance, NOT semantic proof or exact surface
minimum. New pairs:
left 31292/1223 beta [[.5,0,.5],[0,0,1]], reference gap .0004096375100105948;
right 30531/829 beta [[.25,.25,.5],[0,1,0]], reference gap .0004037693241678803.
Sampled state distance ranges left .0003196355769401072–.007714378427025273,
right .0004037693241680021–.005005105330641182.
Left elbow action 35 +10 degrees: weapon max move 0, left gap .042671973971671925,
right gap .0004037693241678803. Right elbow action 37 +10 degrees:
weapon max move .1850968225334779, left gap .054537814758588946,
right gap .00040391732833598823. Reference front/side point-cloud atlas
opened, visually consistent with left grip separation. These are new
computational interventions, not observed lawful motions or contact labels.

Explicit hypothetical goal: preserve left pair's reference gap vector
in weapon action 64 coordinates while right elbow remains +10 degrees.
Allow only left elbow correction in declared numerical trial box [-10,10]
degrees (not a legal limit). SciPy bounded scalar minimization returned
+2.5069164143985736 degrees; chart residual .054283400679713434 before,
.053421042405608944 after. Not global feasibility proof; this tested
single-action correction is insufficient. Multi-action authority needed;
do not grant guessed shoulder axes or label this a source constraint.
Local diagnostic JSON SHA256 bb89b9990a820ff228b5685ee48ed7f9ce8768e13610065edbc2f5f1dc2a9f70.
Visual SHA256 27c5d932e756b10ba0002da5ffe7e59e605498d2d4ea0e61ca0b8bbf2952296b.

## Implementation
bfb8e7b models/rss_vnext/native_material_pair_constraint_v1.py:
existing LBS owner on unique native triangle corners then barycentric
interpolation. Explicit action-chart affine gap solve, chart-unit
residual g - A*g_target. Caller mask and nonzero offsets supported;
no proximity inferred permission, rigid projection or new solver claim.
898751d adds tests for mixed corner skin, affine gap, gradient and holds.
bb69f38 tools/truth_foundry/native_attachment_response_candidate_v1.py:
check prior old/new binder/lineage, exact 21 arrays and control receipt,
scope and reviewed carrier ranges. Transport exact face/beta addresses;
only compact CSR-to-dense endpoint rows, all retained state point
comparisons with independent source XYZ. Exact single carrier selected
only for the held endpoint with a single unit-weight action on every
active corner; merely its coordinate gauge, not contact/host label.
Signed +/-10 computational point trials using verified parent frame
mask, no whole-mesh LBS or reimport. Empty hypotheses remain no reviewed
pairs, not no attachment. 58aa7fa adds the two explicit Baron hypotheses.

Existing compiler mechanics_control_solver_v1.py supports canonical
rigid IK/AIM/FOLLOW/COPY_TRANSFORM/STRETCH. Do not silently substitute
native affine frames into it. Need typed native residual adapter and
feasibility/authority review before product dispatch. Source glTF
native reader preserves graph, skin, TRS and does not establish
authored IK/constraint semantics. Native authored pose objective
already learns actual equipment transport; no second learned rigid
constraint for that same effect. Explicit user-requested grip goal
may be solved in runtime when controls and feasibility are qualified.
Production indexed socket requires directed independently reviewed
endpoints, informative host motion, rigid offset and anchor-event
authority; keep existing admission gate. Physical hems/pins likewise.
No new model head, legal DOF, solver capability, contact or teacher
admission minted in this turn.

## Focused next CPU court
BUSTED_V655_ATTACHMENT_RESPONSE_CPU.ipynb SHA256
68d1dcc537e1546f981f0d9748379da7d61381bd876f398ab459d4668869bbf8.
Pinned 58aa7fa38729394ee8a8b5e6212b7d8b07b7ef20; prior rebind and parent
control result/status/manifest byte pins; exact existing review files.
25 retained address pairs plus 2 Baron hypotheses, 14 actors with
pairs and Astronaut NO_REVIEWED_PAIRS, expected 90 signed action trials.
Run new residual tests and prior typed parent control binding tests.
Only endpoint corner replay, no full-mesh LBS, Blender, GPU, source
import, model training or optimizer. Notebook syntax/format checked,
owner cohort execution and new CI pending. Output
MyDrive/BUSTED_V655_ATTACHMENT_RESPONSE_COURT/<run>.
Continue actual multi-action feasibility and integrated Factory audit;
do not jump to mini-training. Generated native product dispatch,
independent IRIS/TRELLIS grid, full L2, legal DOF still open.
