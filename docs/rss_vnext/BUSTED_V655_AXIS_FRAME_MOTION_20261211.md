# V65.5 — native AXIS sampled motion and anatomical hinge frame (2026-12-11)

Parent 8ba97b4e49a9fc2b4a6a924fccd634b50a48189f. Successful L1 removal
court remains unchanged. Distinguish native TRS action coordinates,
anatomical control frame, sampled motion, and legal control permission.
Existing AXIS FRAME stores source-referenced basis vectors and DOF labels
TX/TY/TZ/RX/RY/RZ/SX/SY/SZ. It has an all-false numeric FRAME mask in this
native diagnostic route. Do not substitute a new semantic convention
for this ABI or interpret missing evidence as locked DOF.

Actual independent SK290 local analysis, exact new binder
f037273c7b5e8df44bfb46d263b6228107f319645984cd343ce0bc5b4f3736dd,
role binding 781cda05ff2681cff6afd3374cbd938f6962e1e412fe4ecbf563adaab21e2723,
structural binding f3668e47fba77a1a58353ec4d4a074665abca7691a8226703c033926f6c88342.
All 21 TRS array pins, exact structural digest and role ids/known array
pins checked. 60 native actions, 18 selected-reference motion states.
Independent NumPy local TRS FK, immediate parent-local rotation
D(t)=R(t)R(ref)^T. Unsigned axis projector P=(sym(D)-cos(theta)I)/
(1-cos(theta)); angle-squared weighted second moment, >1 degree samples.
Compare dominant line to reference role-landmark bend-plane normal in
same parent-local chart. Results (role, native action row, active rows,
max excursion degrees, dominant moment fraction, unsigned line error deg):
- elbow_l, 23, 15, 13.636629830271731, .9999999999926167, .000026148342467805902.
- elbow_r, 25, 14, 3.935364672782176, .9999999996692454, .00023361749482615586.
- knee_l, 6, 16, 16.570945791941092, .9999999999987766, .00005975195722641721.
- knee_r, 8, 16, 18.174873845692563, .9999999999997428, .000036051091381499185.
Reference parent condition ratios 1.00000018–1.00000052. The sampled
angle-squared moment is NOT energy, legal DOF rank or physical limit.
Near-zero local translation and logscale variation in these samples do
not prove lock. Motion axis sign is undetermined by its line.
Local diagnostic JSON SHA256
0f11a778349df64fa0caa7ab0ef8db43b524c8272295f99aa7e530b051f00d20;
visual point-cloud/joint overlay SHA256
c95dcd2f67b9c8e4c9ac51254ed5125e2e99af008e8f6bef6c8b1909d47b7262.
Opened both projections; positions and coincident axis lines visually
consistent. Diagnostic includes raw source vertices (small scene points),
not new RGB render or independently reviewed anatomy. Original code
owner not executed locally.

9e06b67 adds tools/truth_foundry/native_axis_frame_motion_candidate_v1.py,
d3e4e6f hardens exact binder schema/array domain. Check pinned new binder,
structural/role identity and old positive role subset, all 21 array hashes.
Use existing native FK owner for joint positions, no redundant LBS replay.
Measure rotation angles/projectors, spectra and translation/logscale
excursions for every action, sign invariant including pi; no dominant line
for static/equal leading eigenvalues. Root motion retained in diagnostics
but not counted as nonroot rotation. For each elbow/knee require known
proximal/joint/distal landmarks and native ancestry, record intermediate
action path. Reference bend normal and sampled motion line kept separately.
Proposed review filter: >1 deg activity, >=2 excursions distinct by .1 deg,
bend sine >=.1, top moment >=.995, unsigned alignment <=5 deg and
parent condition <=1.0001 (near conformal). These are transparent candidate
review parameters, NOT legal DOF or universal thresholds. For supported
rows emit an explicit anatomical candidate basis (X directed bend normal,
Y proximal-to-joint, Z cross X,Y). Source raw TRS, inverse bind, reference
and original AXIS masks unchanged. No legal DOF, FRAME teacher or
training admission. Need review actual geometry, runtime mapping and
intermediate helper motion before any loss binding.

aa9aa8b adds tests for signed-pi line, static/equal spectrum ambiguity,
synthetic hinge basis, stale array and role pin rejection. New tests
not yet executed.

BUSTED_V655_AXIS_FRAME_MOTION_CPU.ipynb SHA256
520e7617654e81cc0be96d56597aae488480d822229a225a0eb734e2765e15e9.
Pinned aa9aa8bc35eaf253a15acf2fdc66b40463e8e38f; exact prior global rebind
result/status/manifest byte pins and original role subset. Existing
scope owner replays actor-only selection for front/side point-cloud
landmark review (not a fresh render). 15 actors, 1162 actions, 899 states,
281 positive roles; no expected count for frame candidates. All per-action
diagnostics and candidate frames serialized separately. Outputs
MyDrive/BUSTED_V655_AXIS_FRAME_MOTION_COURT/<run>. Notebook AST and
nbformat validated, cohort execution pending. No source import, Blender,
ray cast, GPU, optimizer, model forward/backward or training. Attachment,
constraint evidence, full semantic FRAME/DOF and integrated Factory
admission remain open; do not train on guessed axes or sampled limits.
