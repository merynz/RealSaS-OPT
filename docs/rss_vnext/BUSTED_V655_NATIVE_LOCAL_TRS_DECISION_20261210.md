# V65.5 native-local TRS decision — 2026-12-10

Eleven humanoids / 24 source clips / 419 sampled states (17 per clip plus default).
Independent raw TRS and indexed LBS, no Blender. No thresholds changed, no
admission. Anatomy frames are provisional, not new authority.

Existing material_record_pose_v1.predicted_canonical_skin_matrices_v1 consumes
rotation6d and root translation only. Existing AXIS DOF vocabulary contains
TX/TY/TZ/RX/RY/RZ/SX/SY/SZ. Current MaterialBindRelationHeadV1 produces rigid
bind frames. These are distinct execution/learning capability gaps.

Counterexperiment: common-reference relative actions factor as proper
rotation + upper triangular stretch + translation. Full affine replay
max 2.82e-14 provisional anatomical units; dropping shear gives Link 0.0132754,
Baron 0.000238434. Restricting translation to roots causes large errors.
However source native local TRS and projected palette-local native TRS have
relative QR shear at machine precision (all eleven actors). Therefore do
not invent a shear control. In particular common-reference chart shear
(Link ~0.0237471, Baron ~0.000519052) is not an authored DOF.

Preferred candidate: preserve native local axes and positive fixed scalar
node-local gauge D_i. Let T be anatomical linear similarity without origin
translation, C positive scalar input chart. W'_i=T W_i D_i^-1,
L'_i=D_parent L_i D_i^-1, root L'_root=T L_root D_root^-1,
I'_i=D_i I_i C^-1, x'=Cx. Thus W'_i I'_i x'=T W_i I_i x.
Apply anatomical origin offset once after LBS, not per influence; raw
FP32 source weight sums need not equal exactly 1. Do not renormalize.
This construction includes explicit native rigid object-action chart rows,
which are not necessarily anatomical bones. No altered source graph or
skin weights. Parent-first ordering is a permutation/projection with original
node addresses retained. Results: max FP64 surface 3.09e-14, max FP32
7.24e-6 (Hawley); 11/11 sampled actors. Continuous time not established.

models/rss_vnext/native_local_trs_pose_v1.py provides factorization and
differentiable execution (six local tests). Existing material_record_pose_v1
exposes an explicit native_trs_replay_candidate_v1 using current indexed LBS;
default rigid head unchanged. Regression test guards origin outside blend.
This is not a full learner integration. Next: seal scalar gauge and chart
evidence at Factory source owner; define predicted bind inverse and native
local frame targets without source leakage; integrate existing AXIS/MIRA
material codec loss/rollout and compiler execution; test stationary and
generated closure, gradient ownership, visually qualified reference, all
authored DOFs and held-out poses. Do not merge/admit merely on replay.

Hawley extreme authored Object_9 motion remains open scope review. Negative
or singular scales / actual native shear outside tested domain remain HOLD.
