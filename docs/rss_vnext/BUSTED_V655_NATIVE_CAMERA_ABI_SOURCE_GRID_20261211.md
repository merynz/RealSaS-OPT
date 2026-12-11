# V65.5 — explicit native physical camera ABI and source reference grid (2026-12-11)

Prior completed observation rebind 5fdd46502afd5c9139360d92a0fdce2c4ce373d1.
No repeat render, pose change or orientation rebind.

## Actual mismatch
Reopened all 15 TRANSPORTED_SOURCE_CAMERAS.json files (90 camera rows)
from https://drive.google.com/drive/folders/1zVQTTDQTcOK59nUkzyfp-m6XJDiC2pKd .
All actual front cameras look inward +Z, screen-right -X, up +Y.
Every (right,up,inward) determinant is -1 within 4.45e-16.
Right = cross(inward,up) within 2.23e-16. This is a physical camera
basis, not a left-handed actor chart. Existing
realsas_virtual_camera_policy_v1.py defines old front observer at +Z,
inward -Z, right -X, up +Y and positive determinant. A proper rotation
cannot identify all three rows; front comparison yields diag(1,1,-1).
Legacy view order also differs. Do not use legacy MV-Adapter virtual
policy as authority for native Stage B. Critically, native Stage B
image-only source validation in realsas_native_stage_b_reference_v1.py
already demands negative determinant. Existing shared H entry required
positive determinant, rejecting valid physical native banks.
ObservationAnatomicalFrameHeadV1 is translation/logscale only; do not
make it learn this deterministic ABI difference.

Independent camera-only calculations for all 15 real actor banks:
front/back midpoint determines apparatus center. Max transverse optical
axis residual 8.881784197001252e-16; equal camera radius residual
1.3322676295501878e-15. Native chart half-span 0.6969798545773086 to
1.523714540896242; normalized measured source radius 2.6203254706806534
to 2.943396226415095. No automatic image flip, geometry rotation or
physical-contact claim. Previous rebind already verified original
camera byte pins; new independent local pin spot audit SK290 below.
Camera rows evaluated through connector arithmetic, not full new owner.

## Implemented policy and integration
6e67f1f models/rss_vnext/realsas_camera_basis_policy_v1.py: explicit
legacy virtual +det ABI and native physical -det ABI, fixed native
view axes with reviewed front observer -Z, centered normalized camera
bank and equal radius/half extent. Both require orthonormal axes; reject
wrong sign, ordering, shifted optical center. No inference from det.
Native-reference policy selects physical camera ABI; legacy reference
policy retains historical ABI. Native camera evidence/receipts must be
re-reviewed, not relabel old virtual camera bytes. Candidate virtual
bank radius=2/half=1 is a deterministic trial apparatus, independent of
native data, not generated camera truth.

d6774b8 realsas_scene_conditioning_v1.py: carry camera basis policy in
native B bank, exact named B->H permutation of RGB, normal and cameras;
preserve old receipt format for legacy, pin policy for native; validate
at actual shared H entry. 9d797a3 unified_character_model.py forwards
explicit policy. f202274 material_live_iris_v8.py pins it in native
condition fields, joins raw execution reference policy, H replay and
live/frozen IRIS path. 787cea4 raw-condition factory uses same native
policy and requires separately reviewed camera receipt. 09e322d
single-reference inference uses same policy. a5d801e S-LRM shared H
trainer replays native bank policy and includes it in source receipt
expectations. Old legacy virtual camera function untouched. No registry
or task checkpoint minted; actual A/B generated execution not run.

e007f94 tools/truth_foundry/native_trs_source_grid_candidate_v1.py:
use pinned observation receipt and exact transported source cameras.
Center from opposing camera origins, half-span from physical square
orthographic apparatus. Use existing CanonicalGridAdapterV1(center,half,1).
Check all six named cameras and prove affine screen projection equality
to candidate fixed virtual camera grid. Keep measured normalized source
camera distance separate from trial distance. Native mesh bbox and
hidden geometry do not enter the calculation. Candidate receipt explicitly
marks generated_camera_review_qualified, iris_grid_qualified,
trellis_grid_qualified, teacher_admission, training_admission false.

Actual independent SK290 numerical test: downloaded observation receipt
canonical digest 01bf202dfc5e95d46e944aa860a8cc075375d5c4f6d15a8dcd4d20fe6b851889,
camera digest 6f5d7437fd50223fb488e4d4e73e841867a878d7e268f8f0c2c206842dc1fc4f,
new binder f037273c7b5e8df44bfb46d263b6228107f319645984cd343ce0bc5b4f3736dd
all match actual receipt. Existing new TRS arrays retained from previous
audit. 10027 native vertex rows, 10023 scoped actor vertices.
Camera-derived center [0.09864590680305581,0.4668801485440261,0.23841687377027454],
half 1.3366723248563306. All six cameras, all vertices: maximum
source-to-trial pixel projection difference 2.504663143554353e-13 pixels
at 512 square; max inverse grid error 4.577566798522237e-16;
actor grid max abs 0.8831093557387624 (no clipping). Source camera normalized
radius 2.9433962264150946; trial radius 2 does not affect orthographic
screen projection. This is an independent NumPy calculation, not repo
owner execution or new rendered teacher.

357b9b36492b8fe25d5ef5316532d0a6e29d12ee adds tests for explicit sign
and order, source camera center/scale and pixel projection, pinned
observation tampering, actual tiny shared H forward/backward on
native bank, policy receipt and level drift. Tests not executed locally;
CI pending. Need actual full owner tests and native generated A/B
execution review before qualifying IRIS grid; TRELLIS mesh_to_a /
sparse grid stride and predicted preprocessing must be measured
separately. Neither the existing adapter nor renderer proof establishes
upstream checkpoint parity. Do not use candidate source-reference
adapter as observation_grid_target production teacher.
No new notebook or training run in this turn. Remaining SLR reveal,
per-joint FRAME/DOF, attachment and complete Factory audit still required.
