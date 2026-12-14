# V65.5 — affine-safe native parent control (2026-12-11)

Parent 03be55b3de0a46bfa5d365ebaf5de918c688c9a9.
Do not rerun the completed 15-actor FRAME/motion court. Its 42
corroborated hinge candidates are retained. Existing AXIS FRAME teacher
is not equivalent to a parent-local control ABI: generated_role_probe_poses_v1
uses chart axes and rotate_joint_probe_v1 on the canonical route.
Do not silently substitute a parent-local basis in that consumer.

Actual independent local NumPy experiment on SK332 and SK363, exact
current binder + all 21 native array pins and exact FRAME motion
receipt + all 13 frame diagnostic array pins for both. Positive
reference parent A. Apply +10 degrees left delta to R of chosen
action, preserve local T/S; propagate all retained states via FK.
Independently transform only descendant influence contributions in
reference sparse LBS by C=A D A^-1 about pivot. Compare against fresh
FK and LBS from original graph/skin. All non-descendant world rows
bitwise unchanged, max FK error 5.551115123125783e-16.
Link knee_l action 5, condition 1.2322200536727914, 3 descendants,
max LBS L2 error 2.459394992999531e-16, naive pure chart rotation
vertex error .01712328049165737, local logscale excursion .05394782617476281.
Baron elbow_l action 35, condition 1.0130323475886824, 17 descendants,
LBS 5.688200336284365e-16, naive .00020531291632517728.
Baron elbow_r action 37, condition 1.0142687950961646, 19 descendants,
LBS 7.108895957933346e-16, naive .002227260676012441.
Actual diagnostic JSON SHA256 5881bae2648aeb906674e30a1f757d8bf55bffa327d36985d9439e793d110b7f.
Actual native point-cloud comparison visual SHA256 c3a755001ecd68546bce307fcabc61b8f21ee481b05146bd08f08801c9dc8477.
Opened visual: Link knee/foot change localized; Baron right elbow moves
weapon along with skin, left elbow moves hand. Do NOT treat this as
bimanual constraint or socket proof; native skin response only.
No repository owner execution claimed for these independent local checks.

832dbe1 adds models/rss_vnext/native_parent_control_v1.py: explicit
parent-local rotation delta, proper left update to native R, existing FK,
no T/S or graph changes, differentiable angle; chart affine conjugation,
reject singular/reflected parent and invalid axes/deltas. No permission
or limit inferred.
05732e4 adds tools/truth_foundry/native_axis_parent_control_candidate_v1.py:
verify exact binder/FRAME result and all array pins. Preserve previous
42 candidates, consider only additional rows rejected specifically by
nonconformal parent with all other prior evidence criteria satisfied.
Require direct proximal-joint-distal path. Separate directed parent
orthonormal basis, reference chart geometric basis, parent linear A,
transported axis direction. Chart plane normal A^-T*n and direction A*n
distinct; neither supplies SO(3) world response under affine parent.
For +/-10 degree trial compare descendant FK with exact affine
conjugation in every retained state, compare native CSR LBS with
independent per-influence correction at reference, preserve unrelated
world rows. Test inputs are interventions, not observed legal limits.
c4ef9f9 adds synthetic affine chain, gradient, conjugation and rejection
tests. Full repo owner tests not locally executed.

BUSTED_V655_PARENT_CONTROL_CPU.ipynb SHA256
c7121e10102e134254106f3e353855db12973cedd93f4e4c376486ab623958b0.
Pinned c4ef9f944354d51b2d6e054e496d345d1c6c5739. Exact previous
FRAME result/status/manifest and rebind result byte pins, actor evidence
and visual bytes. Expected 15/15, 1162 actions, 899 states, 42 prior
+3 affine control candidates. Output MyDrive/BUSTED_V655_PARENT_CONTROL_COURT/<run>.
New execution required to claim 45 owner passes; syntax/nbformat only
validated here. No renderer, source import, repeat full frame analysis,
GPU, model or optimizer. Native control primitive is not yet connected
to product compiler dispatch or AXIS objective. Need explicit versioned
FRAME target/runtime semantics, partial masks and downstream owner tests;
no legal DOF, physical limit, authored control, attachment, teacher or
training admission. Non-hinge and helper-chain evidence remains partial.
Do not convert unobserved actions to locked. Next attachment/constraint
evidence and integrated Factory before model capacity/mini training.
