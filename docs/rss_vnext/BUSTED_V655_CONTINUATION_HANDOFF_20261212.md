# BUSTED RSS.vNext — V65.5 CONTINUATION / HANDOFF
**2026-12-12 — Sir's latest decision takes precedence over older next-step notes.**

## 0. Start here in the next chat

Repository: https://github.com/merynz/RealSaS-OPT
PR: https://github.com/merynz/RealSaS-OPT/pull/777
Branch: `alfred/v655-exclusive-bind-chart-candidate`
Last technical head before this documentation-only handoff:
`1488f9d8c4b30d15361f8ee57372e1bdb4c3f64a`.
PR OPEN; no merge authorized here. On that technical head, source gates
(model-mainline-source-gate, truth-foundry-v1-source), platform-go-contract-v1
and unified product/compiler integration passed; current-mainline-ci was
in progress when checked. Check current head and CI rather than assuming.

**NEXT SESSION INSTRUCTION:** Read this entire file and the referenced
owner code / actual court notes. Continue implementation and experiments
from the unresolved problems in section 6. Do not restart V65.5, repeat
successful notebooks, immediately bind everything, or start mini-training.
No new notebook is currently pending from Sir. When one is genuinely
needed, provide a pinned focused notebook, and on "bitti" inspect actual
Drive outputs before claiming success. User runs Colab when necessary.
Do not auto-run expensive CI or GPU without checking need/permission.

## 1. Sir's final clarification (2026-12-12, 08:54 message timestamp)

Sir did NOT ask to stop physical DOF, L2, generated runtime or any of the
other research. His question about "second compiler" was a request to
reuse existing implementation, not a request to restrict the research scope.
Factory work is already about earning native data for the model.
A reusable mathematical mechanism validated on one real actor today may
cover many actors in the eventual 10k+ dataset. Do not prematurely discard
it or declare the work unnecessary. No rush to training. **Close the open
problems properly, then final binding, integrated visual/math tests, real
model capacity tests and learning.** Earlier documents proposing immediate
integrated binding are superseded on sequencing, not on their factual evidence.

Owner-first: inspect existing model, Factory AND Compiler code before
adding a mechanism. Reuse/adapt it where possible. If the actual native ABI
cannot be represented, develop the missing capability in the appropriate
owner and validate it. Cross-layer engineering is permitted when required.
Do not create a second production compiler or duplicate working mechanisms;
do not use this as an excuse to leave a real problem open. Retain the
experimental native solver and evidence, integrate/adapt the existing
Compiler rather than silently replacing it. No deletion/move was done in
response to the conversation clarification.

## 2. Product and learning invariants

BUSTED product = editable puppet, not generated frames or mere export.
Image -> compile -> puppet. One model with IRIS / TESSA / AXIS / MIRA,
shared H, 3D mechanics / 2D presentation. Native-first two-phase learning:
(1) actor-local native surface/articulation encoding and exact indexed
replay; (2) image -> native representation. No cross-actor vertex-number
correspondence, no reintroduction of M*. Preserve native K,X,A, face +
barycentric material address, graph, skin, inverse bind, authored motion.
Anatomical roles are semantic/calibration, not a forced mechanical topology.
Keep each valid actor's mechanically consistent reference pose; no forced
A-pose. Source-native local axes/gauge can differ across actors. Orientation
review is not gravity or ground-contact proof. Do not force a shared
algorithm: shared model/world contract. Visual inspection BEFORE declaring
a real actor invalid; diagnose importer/render/address faults before
quarantine. Unknown mask only after making a serious attempt to obtain
valid evidence; do not invent or turn unknown into negative/locked/zero.
Mandatory vs optional targets per owner, not one all-or-nothing actor gate.
Data rights independently qualified (CC0/CC-BY/MIT as appropriate, exclude
NoAI), exact split and immutable receipt lineage. This cohort is VAL, not
train. Source-rights false where not separately established. Never repurpose
VAL as TRAIN by changing a flag. No target/source privileges in inference.
All present courts candidate only; teacher_admission=false,
training_admission=false. No production release.

## 3. What has actually been established (not just synthetic unit tests)

15 new actors in V65.5; Asuka earlier V65 (3744/3744 exact topology,
64/64 joint steps) is separate, not part of these 15 totals. Current actor
IDs in exact manifest order:
48bf215c0588fbe9a34b, SK151, SK175, SK186, SK204, SK240, SK274, SK290,
SK332, SK363, SK365, U1027, legacy__astronaut,
legacy__hashibira_inosuke, legacy__hitsugaya.
Use IDs, pinned receipts and reviewed atlas rather than guessing name
mapping. SK175 Epona, SK186 Ardeth, SK240 Kettle Samurai, SK290 Pumpkin
Knight, SK332 Link, SK363 Baron, U1027 Hawley, first Hand Painted Knight.

- Structural: 15/15 actual, 90/90 channel bindings, 215976 vertices,
  306604 scoped faces, 516782 edges, 1162 native actions, 899 states
  (882 nonreference authored commands), 20286 TESSA records, max 32
  vertices/record, 92860 cross-record faces (not missing geometry).
  All VAL. Original structural court receipts superseded by exact NEW
  binder and transported structural identity after global orientation rebind.
- Native TRS: local T,R,S, not common-reference rigid approximation.
  Relative chart shear arises from parent anisotropy, not a new authored
  DOF. Local native shear near roundoff in tested domain. Existing native
  FK and indexed LBS with output origin applied once outside weighted blend,
  raw source weight sums retained. Negative/singular scales or real
  native shear outside tested domain remain HOLD. Global rebind 15/15,
  max FP64 4.0852e-14, FP32 6.74753e-6. No artificial pose alteration.
- Appearance: 13 actors 706284 base samples, SK274+SK363 213528 typed
  diffuse samples; diffuse NOT base/PBR; actor scope excludes scene.
  Preserve separate typed objectives, no conversion by assumption.
- Observations: actual 15/15, 90 RGB + 90 normal, 17783221 geometric
  hits, zero alpha mismatch. All 15 six-view atlases visually inspected.
  Max projection 3.2685e-13 px. No rerender after coordinate rebind.
  Source normal triangle moment / geometric ray not independent shader,
  transmittance or footprint authority.
- Camera/grid: native physical front observer -Z, inward +Z,
  right -X, up +Y; det(right,up,inward)=-1; legacy virtual +det ABI
  distinct (cannot fix via proper rotation). Native camera policy wired
  into shared H/live IRIS etc. Source center from opposing camera origins,
  h=ortho width/2, grid=(X-center)/h. Actual projection max 3.6948e-13 px,
  inverse 2.22e-16, max |grid| .9433962. Measured source radius
  2.62032547..2.94339623, trial virtual radius 2 independent of source.
  This is NOT generated IRIS/TRELLIS grid truth.
- SLR: 67687 positive role faces (18419 anatomy, 9448 garment,
  9972 hair, 29848 accessory); 238917 unknown, no qualified instance
  IDs. L1 guaranteed/excluded/unresolved =152861/29848/123895;
  L2 =18419/63961/224224. 512-square retained ray measurement:
  L1 87323 guaranteed reveal centres /8245 distinct faces,
  L2 47146 /3870 (Epona only). No possible retained hit is not a
  missing-anatomy label. Source mesh that never modeled covered anatomy
  cannot provide it as observed truth. Need recover actual available
  anatomy, not hallucinate missing surfaces. Epona known torso/thigh,
  head, hands; torso ends at shoulders/knees, stockings ambiguous.
  L1 fully reviewed on SK186/SK290 (Astronaut complete L1 but no
  removal). Actual independent L1 render 2/2, 24 RGB+normal images,
  1910330 hits, 1910159 exact subset replay hits, depth/beta diff 0;
  88 ambiguous centres withheld. SK186 retain19154/remove3618,
  SK290 retain14134/remove3014. No new L0; zero alpha mismatch.
  No complete L2 or arbitrary instance teacher.
- AXIS roles: 281/285 positive A19; 881/1162 no positive label.
  Legacy numeric chart FRAME and legal DOF masks still false. Sampled
  rotation analysis of 1162 actions, 722 nonroot with >1deg observed
  rotation; does not imply other joints locked. 60 elbow/knee attempts:
  42 corroborated (max line angle .0176159deg, min leading moment
  .999999029), 16 partial, 2 missing landmark. All 15 atlases inspected;
  42 accepted direct chains, no helper/twist intermediary validated.
  Angle-squared moment not physical energy or legal rank.
- Affine controls: 42 + 3 (Link left knee, Baron both elbows) =45 in
  12 actors. 15/15 handling, ±10deg numeric interventions. FK all states
  max 1.0658e-14, independent CSR LBS at reference max 1.6947e-15,
  unrelated joint error 0. Parent-local R'=D R, induced chart
  C=A D A^-1; A*n vs A^-T*n distinct. T/S untouched. Not physical limits.
  Separate positive-only parent-control 6D head, causal pre-JOINT
  address, typed evidence binding, smooth L1 provisional weight 1.0,
  unknown rows no direct loss gradient. Tiny actual AXIS regression
  passed in attachment notebook; full real-actor objective F/B not run.
  Old checkpoints need explicit migration, no silent strict-load bypass.
- Attachment: 24 earlier groups /14 actors, 20 exact single-action
  groups and 4 mixed. Actual 27 address pairs (25 old+2 Baron), 1829
  pair-state, 90 signed action trials /158 pair-trial observations,
  max point replay 3.3827386e-14. 14 pass + Astronaut NO_REVIEWED_PAIRS.
  27 held endpoints exact single-carrier locally, not group-wide proof.
  Six pairs carrier-local drift <=2e-5 (Hand Painted Knight x2,
  Pumpkin Knight x2, Link sword, SK365 spear). Stability not socket
  authority; U1027 projectile gap 22.7063, Epona blade 1.456, Inosuke
  left 1.195, Hitsugaya sword .688, do not force constant attachment.
  Unknown comparison surface role, independent host motion and
  directed contact authority still missing. No physical socket/pin.
- Baron actual: weapon 3181v, unit weight native action64/source node68
  right wrist subtree. Pair IDs left [31292,1223], right [30531,829],
  original pair [31977,15716] mixed torso, not hand contact. Right
  elbow +10deg: left gap .0545378, right .000403917; right carrier
  residual 1.26e-16, left .0542834. Left elbow +10deg left gap
  .042672. Real atlas reviewed. With right elbow fixed, free left
  elbow and knee rank1, .0542834 -> .0534210 residual, HOLD.
  Hypothetical shoulder xyz+elbow .0234795; add wrist xyz .00914275,
  rank3, numerical trial box ±10deg (not legal ranges), no full grip.
  Constructed reachable goal -6/+7 recovers both, independent SciPy
  residual 4.19e-16. New diagnostic native solver isolated exact module
  test 2/2 and actual Baron: 3 iterations max residual 1.43e-11,
  infeasible trial HOLD with no pose, unreviewed action rejected.
  No full compiler dispatch, no real-actor neural execution.

## 4. Exact evidence map (reuse; do not rerun)

All run folders below are under MyDrive; use the exact run directory,
not a broad Drive crawl or latest ambiguous file. Pin canonical JSON
digests separately from byte SHA256; use existing digest_json and
array_digest_v1 owners. The actual court documents under
`docs/rss_vnext/BUSTED_V655_<suffix>.md` contain complete byte pins,
source commit, actor-specific hashes and review limitations.

| Stage | Drive root / exact run | Folder ID | Court document suffix |
|---|---|---|---|
| F00 | BUSTED_V655_F00_STANDARDIZATION_EVIDENCE/20261211T001100926183Z | 1ofuLAQn4KNb8hUtIam93d88gijS15Ffi | structural court links |
| Structural | BUSTED_V655_STRUCTURAL_BINDING_COURT/20261211T152842374225Z | 1sZ5ZY28SMIDzArk6SyJInJqNpP0mzlmj | STRUCTURAL_BINDING_ACTUAL_COURT_20261211 |
| Appearance | actual retry 20261211T163208737555Z | 1umZ30mpKNOxTkfsuQfdZdbSN7qA52fII | APPEARANCE_OBJECTIVE_BINDING_20261211 |
| SLR role | SLR role binding actual | 1nya8A89OKhjWzElk6JtOpoeij0yaWCW- | SLR_ROLE_BINDING_20261211 + GLOBAL_ORIENTATION_REBIND_ACTUAL_20261211 |
| Global rebind (authoritative NEW TRS) | BUSTED_V655_GLOBAL_ORIENTATION_REBIND_COURT/20261211T180908928689Z | 1X8S9jwCHNqhbzPwRGDZe1X-0g-ETwROb | GLOBAL_ORIENTATION_REBIND_ACTUAL_20261211 |
| Observations | BUSTED_V655_RETAINED_OBSERVATION_REBIND_COURT/20261211T185456025971Z | 1zVQTTDQTcOK59nUkzyfp-m6XJDiC2pKd | RETAINED_OBSERVATION_REBIND_ACTUAL_20261211 |
| Grid/reveal | BUSTED_V655_GRID_REVEAL_COURT/20261211T193552506981Z | 17dzdk0VvWlmJ3CxRfJQaZUXoKMANWeT2 | GRID_REVEAL_ACTUAL_COURT_20261211 |
| L1 render | BUSTED_V655_REVIEWED_L1_RENDER_COURT/20261211T195943886401Z | 1MCB6jQjqovDGv_tr-854YltQM3Ybem8f | REVIEWED_L1_REMOVAL_ACTUAL_20261211 |
| FRAME motion | BUSTED_V655_AXIS_FRAME_MOTION_COURT/20261211T203824071130Z | 1VpbovDteQNRiZJ0xrofB2mMRPbv5iAgt | AXIS_FRAME_MOTION_ACTUAL_20261211 |
| Parent control | BUSTED_V655_PARENT_CONTROL_COURT/20261211T205549387860Z | 1JST8xL4VpYCQsUAF0b3_HcY7wSWUMOM9 | PARENT_CONTROL_ACTUAL_20261211 |
| Attachment | BUSTED_V655_ATTACHMENT_RESPONSE_COURT/20261212T082855122569Z | 1UTtWBBvQiQO9A6-k-CCzaL4hVnAPNrto | ATTACHMENT_RESPONSE_ACTUAL_20261212 |

Important latest RESULTS byte SHA256:
global rebind 1d5fcebf25be60dfc5edee79d96c64c3f66bd7839710433cb04c252373273981;
observation 67c0c7c8c852b1287d5f35c9e4443bbe663dbda1de15ca4fc695d90b1eb1f864;
grid d08176fddd39dde5b5cfd0cd3dc2cbc311d29d368abf760d10c088a5a3312602;
L1 b4c23e0d09733993af8a4bec4435208e0e3e71d5eab7585b9b0fdce60d7e3b16;
FRAME 4732fcd337410749bc7cb4d651e0e31b37cd5e9c215d997866250cf6e4568659;
parent control 89300a4908951ed835ae1990d659025a7905e7aee844e410f7798aa8e02226e7;
attachment 0451c467bc5b32ad092edea2ba75b14ad96d8a29662873aeae217ba8adcae662.
Baron binder f7fd3a9e8460488d5f3b5bb671c0625ffb8216a271aa7e39ef5222f88f7cc710,
control ae161cd88866ee618fd4cced4cebd54b239195852e57dfb001d36b088a8c1b4e,
attachment 25ec2300dcd7fe9c134ce66b150877b1d610dec04ce0a8e00c5e2ea0a81c9c92.
Baron attachment receipt/arrays: Drive 1oZ5iIsCrTLlJ6qj2rMbVl-hi4lFzACDp,
1gsL3k7ODjAcWciina5fngI4HH2_4bxjJ.
Baron current TRS/identity: Drive 1rZX0HTr2vNfmg7TLjdxGHRsMR2WO76k7,
16EyxTMfbpOIIwl4QLT8cGwsPzkN9XR31.
Ardeth L1 atlas 1uwifD-rSRNUDzqCAIIEX0TmAYDkAa_kt; Pumpkin Knight
1PIcSMaPPnuxnUCEIVQizg7o8Hf37wZoD.
Do not assume any previous session /mnt/data cache exists. Same basename
downloads may overwrite; use actor-specific directories and verify hash.
Old source archive mapping in BUSTED_V655_NATIVE_TRS_BINDER_COURT/
20261210T223135476301Z/SOURCE_RESOLUTION.json. Never guess file paths or
search the whole dataset when an exact pinned actor path exists.

## 5. Existing owner map — inspect before developing

- `models/rss_vnext/native_local_trs_pose_v1.py`: native FK/skin matrices;
  `material_record_pose_v1.py`, `animation_ready_mesh.py`: indexed LBS.
  `tools/truth_foundry/native_trs_record_v1.py`,
  `native_trs_supervision_candidate_v1.py`: source exact TRS and binder.
- `tools/truth_foundry/native_actor_scope_candidate_v1.py`,
  structural binding owners; `models/rss_vnext/native_material_training_v1.py`
  native objective, current partial typed bindings. Read actual objective,
  no assumption of full production admission.
- `models/rss_vnext/experts/axis/rig_program_model_v6.py` (check actual
  model import/owner under models/axis too), native_local_trs_readout,
  native_parent_control_head. `native_axis_frame_motion_candidate_v1.py`,
  `native_axis_parent_control_candidate_v1.py`, `native_axis_parent_control_binding_v1.py`
  under tools/truth_foundry. `models/rss_vnext/native_parent_control_v1.py`.
- `models/rss_vnext/material_indexed_socket_v1.py` (existing socket/pin
  readout and receipt-gated losses); `tools/truth_foundry/native_source_mechanical_evidence_v8.py`
  prepare_reviewed_socket_candidate_v8, requires directed endpoints,
  independent host-only intervention, rigid offset/event authority.
  Existing `native_attachment_address_candidate_v1.py`, carrier review,
  observed relations; new `native_attachment_response_candidate_v1.py`,
  `models/rss_vnext/native_material_pair_constraint_v1.py` exact corner
  LBS then beta, residual g-A*g_target, diagnostic only.
- `models/rss_vnext/native_material_constraint_solver_v1.py` experimental
  projected damped GN; preserve as tested reference, do not promote
  parallel production solver. Latest doc NATIVE_MULTIACTION_GOALS_20261212.
- **Compiler existing:** `compiler/realsas_compiler_core/mechanics_control_solver_v1.py`
  IK/FABRIK, AIM/FOLLOW/COPY_TRANSFORM/STRETCH, final residuals.
  `mechanics_multigoal_solver_v1.py` nonshipping research multi-goal
  SciPy bounded optimizer, numeric and analytic Jacobians, drag/pin,
  position/orientation attachment, relative attachment bridges,
  active parameter selection, explicit RX/RY/RZ, numerical [-pi,pi]
  not legal limits. Its forward uses proper parent rotations + rest
  offsets, NOT full native affine TRS. Adapt missing native mechanism
  here/shared core; reuse all applicable goal/optimizer/authority logic.
  `mechanics_live_runtime_v1.py` dispatch FABRIK / DECLARED_MULTI_GOAL,
  temporal seeds and postconditions; `mechanics_attachment_socket_runtime_v1.py`,
  `mechanics_relative_attachment_bridge_v1.py`,
  `mechanics_attachment_feasibility_v1.py`, `rig_constraint_schema_v1.py`.
  `compiler/rss_vnext/workers/rss_vnext_final_record_mechanics_v1.py`
  existing final-record lowering/receipts. Generated native runtime
  currently fails closed MATERIAL_NATIVE_TRS_GENERATED_RUNTIME_PENDING.
- SLR: `native_reference_render_plan_v1.py` F05 reviewed actor L1
  opt-in, L2 withheld, old L0 immutable; `blender_native_reference_render_v1.py`
  actual render; `native_trs_retained_reveal_candidate_v1.py`,
  `native_trs_slr_role_binding_candidate_v1.py` source role/reveal.
  `models/rss_vnext/native_render_membership_v8.py` interval NLL /
  area-weighted point targets; `tools/truth_foundry/native_factory_shared_h_points_v8.py`
  existing registry + independent grid requirement;
  `models/rss_vnext/material_slr_v1.py` role loss and
  `material_slr_subset_v1.py` instance removal requires independently
  qualified same-pose render and instance/address/mask, not blanket L1.
- Camera/grid: `models/rss_vnext/realsas_camera_basis_policy_v1.py`,
  `realsas_scene_conditioning_v1.py`, `material_live_iris_v8.py`,
  `unified_character_model.py`, `material_observation_anatomical_frame_v1.py`
  translation/logscale assumes orientation, CanonicalGridAdapterV1;
  `trellis2_shape_producer_v1.py` predicted RGBA preprocess,
  sparse stride16, grid_to_mesh mapping, mesh_to_a trial;
  `material_flow_fields_v1.py` independent alignment registry,
  `tools/truth_foundry/native_trs_source_grid_candidate_v1.py`.
  IRIS [-1,1], TESSA [-.5,.5], cell-center (i+.5)*2/N-1,
  align_corners false. Never treat missing triplane axis as zero.
  Source grid isn't proof of checkpoint/preprocess/SLAT alignment.

## 6. Open problems and proposed execution order — DO NOT SKIP

**A. Full mechanical supervision and DOF.** 45 positive hinge frames
are a useful subset, not a final anatomical/control contract. Investigate
real sampled multi-axis motion (Astronaut, Samurai, Link elbows),
near-straight landmarks (Hand Painted Knight knees), absent ankle
role evidence SK240, head roles SK274/SK363, helpers/twist, shoulder/
wrist/hip/spine, appendages/rigid-object actions. Separate observed
motion subspace, numerical parameterization, anatomical meaning,
authored legal limits/permissions, and physical feasibility. Inspect
source original animation/control/metadata and actual geometry;
recover more evidence if possible. Use existing rig/DOF/probe owners.
A sampled clip cannot establish maximum legal angle or absent DOF.
Don't invent legal limits from generated trials. If source genuinely
lacks permissions, explicitly record unavailable and design an
appropriate evidence-backed runtime policy, not negative supervision.
Perform independent visual and math on different real rigs.

**B. Attachment / coupled constraints.** Reuse existing compiler
attachment/relative bridge/multigoal, extend native affine evaluator
where necessary. Refine real endpoint semantics (hand, hem, weapon,
carrier) and directed independent host-only interventions, not just
nearest point. Use sampled trajectory phases and motion support;
moving/projectile/weapon release isn't a static socket. Source graph
and skin already represent some carrier behavior; don't double-label.
Baron currently demonstrates insufficient reviewed control space;
explore additional verified axes and actual authored grip evidence,
do not just enlarge a numerical box to declare a pass. Physical
attachment, contact, constraint permissions and legal DOF remain open.
Keep exact material addresses and actual visual inspection.

**C. Complete SLR / L2 geometry.** The previous research is not closed
at complete anatomy. Prioritize actual hidden geometry availability
and primitive/component review on Epona and other heterogeneous
actors. Distinguish semantic labels, membership intervals, topology,
actually present hidden surfaces, visibility/reveal, source absent
surface, removal and image generation. Recover as much real evidence
as possible; if a source has no modeled underbody, seek source with
valid underbody rather than label an invented one. Reuse existing
F04/F05 membership and renderer owners. Expand L1/L2 only with valid
addressed geometry, visual math and independent removed-level render.
Do not redo existing L0 or successful two-actor L1. No shortcut
promoting F04 ray centers to pixel-footprint/instance/full anatomy.
Resolve pixel footprint, transmittance/normal transport and
instance-specific removal evidence where applicable.

**D. Independent generated IRIS / TRELLIS / H grid alignment.**
Source grid established, upstream predicted grid still false. Audit
actual upstream checkpoint path, predicted RGBA preprocessing,
native physical camera policy, grid/stride/mesh_to_a mapping, separate
translation/scale and orientation, independently compare actual
predicted shape against reference observation without source privilege.
Require real upstream run (GPU if genuinely needed; coordinate
only after owner/code audit) and visual+math evidence. Do not use
source grid as predicted teacher. Test actor-disjoint Stage B.
FLOW capacity/distribution remains open: pretrained TRELLIS.2
shape producer vs own MaterialRecordFlowV1 p(D|memory)p(Z|D,memory);
not direct pretrained flow transfer. Small cohort tests mechanism,
not generative prior or generalization.

**E. Generated native runtime closure.** Audit exact compiler final
record and existing C++/2D presentation path. Preserve native TRS
graph/skin/inverse bind/material face addresses, no source privileges.
Use existing compiler authority with native affine support rather than
a second production solver; distinguish optional physics/XPBD and
kinematics. Check generated graph/order/address, attachment controls,
pose/skin/render parity and HOLD on unsupported domains, no fake
authorization. Verify existing model/compiler code before changes.
Research may require new code in any correct owner; Sir explicitly
permits this. Do not defer solely because it is Compiler work.

**F. Final unified Factory contract only AFTER open mechanism research
is resolved to the extent valid evidence permits.** Consolidate actual
per-actor immutable binder/structural/appearance/roles/reveal/control/
attachment/observation/grid pins, mandatory vs optional owner targets,
loss masks, purpose/split/rights, teacher qualification, independent
evidence, no duplicate representation or target privilege. No
all-or-nothing quarantine for missing optional targets. Justify residual
unknowns with actual attempted recovery. Test stale/tampered receipts.
Finalize model/Factory/Compiler shared contract, not a new Factory
compiler. Real data visual AND math across heterogeneous actors.

**G. Model capacity and training (not started).** Full real native
model F/B all intended owner losses, shared H/gradient partitions,
TESSA record topology and cross-record faces, AXIS graph/TRS/FRAME,
MIRA skin and authored replay, free decode, FSQ IDs, holdout actor/
motion tests, memory/capacity budgets, inference no source target leak.
Use Asuka plus varied real subjects; final real compile test Pieta,
Knight and another distinct character (not Pieta-only fit). Separate
Phase A native learning from Phase B image-to-native. Need valid TRAIN
rights/split and adequate supervision count per owner before training.
Historical target at least 200 per owner for initial training, 10k+
dataset eventually; no proof this VAL cohort meets that. No mini
training/optimizer until admission and Sir's sequence satisfied.

**Immediate next action (proposed):** start A+B jointly by inspecting
existing Compiler DOF/attachment/relative bridge and AXIS source
control owners, recover evidence on actual multi-axis/straight/helper
cases including Baron, compare with existing native observations;
then advance L2 and predicted grid/runtime tasks. Do not run another
cohort notebook merely for a status check. Prioritize actual progress
over repeated candidate-only summaries. Report concrete code paths,
hashes, tested scopes and blockers, not invented successful runs.
