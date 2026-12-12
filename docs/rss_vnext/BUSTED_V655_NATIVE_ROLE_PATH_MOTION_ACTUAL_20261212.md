# V65.5 — native semantic-role path motion and intermediate actions (2026-12-12)

Candidate-only Factory evidence. No graph simplification, source frame
rewrite, teacher, legal DOF, twist label, physical constraint or training
admission. Preserve original native graph, T/R/S, indexed LBS and bind.
Reuse existing rotation6d and within-clip state pairing owners; independent
NumPy chain product is a diagnostic cross-check, not a new runtime FK.

For a semantic role edge, find the actual ancestor path (excluding the
proximal action, including the distal). Missing role and nonancestor
are explicit statuses, not negative supervision. Relative affine transform
is the ordered product of all native local matrices along that path.
Check against inverse(W_proximal)*W_distal. For two consecutive states,
P_new-P_old=sum_i new_prefix_i*(L_new_i-L_old_i)*old_suffix_i.
Split the local difference into translation, (R_new-R_old)*S_old,
and R_new*(S_new-S_old). Attribution order proximal-to-distal, T/R/S;
it is not unique causal attribution or a physical rank, stiffness or
independent control permission. No matrix projected into SO(3).

## Real data and exact lineage
Five actors, 549 states, 331 native actions, 432 consecutive same-clip
transitions. 90 semantic edge attempts, 87 observed, 3 missing roles,
0 nonancestor, 14 multi-action paths. 8752 path-transition observations.
Six unique unlabelled intermediate actions in six paths; eight other
multi-action paths traverse already-labelled intermediate actions.
All 21 TRS array hashes, positive role payload/masks, canonical binder
and role-binding digests matched pinned global orientation RESULTS bytes
1d5fcebf25be60dfc5edee79d96c64c3f66bd7839710433cb04c252373273981.
Drive https://drive.google.com/drive/folders/1X8S9jwCHNqhbzPwRGDZe1X-0g-ETwROb
Exact actor folders:
SK240 1pTTVCSH63CmjkxVScDntwg32WXNeNdSj;
SK332 1djSsfcbTFSXruOFH1Tr465BmvF21y6aa;
SK363 1aFN9qo-Jr8CnicJe9O3mBXm0TzxRAXBb;
legacy__astronaut 11YfbRsVzxCltJeWO09kTtTVhYv06A24K;
legacy__hashibira_inosuke 1c5vniGCNaJn5nC07vpOhckrs1x1iLkhB.

Max relative affine FK comparison 8.665270649806572e-16.
Max ordered channel reconstruction 4.440892098500626e-16.
For each of six unlabelled intermediate actions select the consecutive
sample maximizing norm of that action's ordered T/R/S contribution.
Isolate its observed local TRS change while holding all other action
locals fixed at first state. This is a constructed diagnostic hybrid,
not an authored isolated control, not physical/legal authority.
Recompute independent native FK and full-surface indexed CSR LBS.
Unchanged vertices outside the descendant influence set max shift 0.
Baseline native replay max abs 2.220446049250313e-15, independent
subtree affine transport max abs 6.800116025829084e-16.

| Actor | Native action/source node | Path | Moved vertices (>1e-6) | Max chart displacement |
|---|---|---|---:|---:|
| SK240 | 8/56 | pelvis to hip_l | 875 | .1342837922 |
| SK240 | 9/63 | pelvis to hip_r | 933 | .1529699894 |
| SK332 | 4/17 | pelvis to lumbar | 11298 | .0105004068 |
| SK332 | 10/19 | lumbar to chest | 10331 | .0070632388 |
| SK332 | 17/65 | chest to neck | 5734 | .0491197830 |
| SK363 | 11/23 | lumbar to chest | 10798 | .0052673824 |

All six have measured surface response; none can be treated as absent
merely because positive A19 role is missing. Moved counts overlap within
an actor and must not be added as unique vertices. All three actual
front/side full geometry atlases opened (Samurai lower body, Link spine/
neck, Baron upper body/weapon). First plotting attempt had a matrix-column
indexing error, fixed to translation column and regenerated before review;
numerical results unchanged. No renderer or collision qualification.
No unlabelled intermediate elbow/knee-to-adjacent-role limb twist path
in these five actors. The six examples support general native path
mechanics, not a specific twist taxonomy. Original authored control
metadata/channel semantics not independently inspected in this step.

## Implementation and tests
aafda9fe8abac83194dd62111547230e643c313f
tools/truth_foundry/native_axis_role_path_motion_v1.py
fff4157f92124bdf127c35df2ac51bf72168dafd
tests/models/test_rss_vnext_native_axis_role_path_motion_v1.py
Exact readback blob pins 66b4874bdf5495e0f0fe2f3f76bda6eee271bb4b,
69ab7f4d24f57bd8d2b743f6e59ebf6dec471e7d match tested local source.
Local isolated 4/4 tests pass: noncommuting affine/T/R/S attribution,
missing role, nonancestor, invalid graph/duplicate role, no transitions.
Complete package/CI not run; [skip ci] preserves quota.
RESULTS local byte SHA256 fe17446ebef74402820aee747aeb3528c550253ea0d69945469cd0f81aaa6b69.
Atlas hashes SK240 c1cc6c8ece8899690f90c2c9ba38e513da9c0094f72c95124d1b4268fb9d6843;
SK332 bcfacb92d76adb681154b012287d2138165238cc214810a91e9c19fbb11db71c;
SK363 204efb69c250b4957ed96d97fa01ce6fa463e975450c8ff2dc41c8d87c4be294.
Local results/atlases not claimed uploaded to Drive.

Next: inspect remaining cohort for genuine limb twist/helper chains and
source animation/control metadata where accessible, including native
nonpalette ancestry and channel ownership; do not infer independent
actuation from co-motion. Use existing compiler native adapter for
explicit directed host-only experiments and typed event/contact evidence.
Source controls, physical limits, L2, generated grid/runtime still open.
