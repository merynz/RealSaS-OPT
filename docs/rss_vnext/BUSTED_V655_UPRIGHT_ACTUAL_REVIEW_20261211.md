# V65.5 upright observation actual run review — 2026-12-11

Pinned run at 5f38def5ea1636cb979390b60b710534e6a211de:
https://drive.google.com/drive/folders/1qHymPBlTQpJZxW_iUzEsg9hx7biH9dg7
CI 5/5 pass. SOURCE_JOIN, F04_REFINED, SOURCE_STATE, OBSERVATION_CAPABILITY,
F05 each 15/15. BLENDER_RENDER, F06, VISUAL_COMPARISON each 14/15.
84 RGB and 84 normal views in 14 completed six-view banks,
15316122 geometric hits, zero recorded RGB/normal alpha mismatch.
All 15 planned camera up vectors source Y-up, original selected pose unchanged.
Downloaded all 14 comparison atlases and verified byte SHA256 against RESULTS.
Inspected front/right RGB and normal comparisons; improved support orientation
especially SK290, U1027, SK240, SK175. Airborne-looking SK204/SK365 preserved.
No physical ground-contact qualification. Knight old/right and new/right
camera forward dot -1, front dot .9942013829609266, same source XYZ hash
55fe7b92d05e2513df218311dadf0010a6a31c113c4cf08113d073a4b34bb048.
This is a view convention difference, not flipped geometry/changed pose;
use common new camera order, not mismatched side labels as a pose comparison.

SK332 only HOLD: actual worker failure FACTORY_REFERENCE_OBSERVATION_CAMERA_PROJECTION_DRIFT
at third view (right), after V0/N0 and V1/N1 saved. No complete receipt.
Plan 09a876dc2f15504237d644bec63c115f7bf2ff9474c0edbe239dc92f989eb9e9,
ortho width .11142891580114539, source XYZ bounds
[-.02730502,-.0011359,-.02781952] to [.05422742,.09867161,.03994794].
All six mathematical camera matrices proper rotations (orthogonality error
<=2.31e-17). Right direction is almost cardinal; default Blender Euler
matrix decomposition is a candidate explanation, not a confirmed cause.
Explicit source-mode quaternion + unit scale assignment in render owner,
same intended transform and existing independent projection tolerance 2e-5.
No change to legacy non-source path. Renderer hash changes, old 14 receipts
remain immutable and their exact prior owner pins retained. Do not relabel
old receipts as new renderer evidence. Targeted SK332 notebook first probes
old matrix assignment and explicit quaternion on saved plan with real bpy,
then retries just SK332 through pinned new owner if quaternion projection
passes. No source import/pose change, no retraining, no new 14-actor rerun.
Actual probe, new owner runtime and CI pending. Training admission false.
After corrected Link, proceed to attachment and actor-domain topology/loss.
