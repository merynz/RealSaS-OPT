# V65.5 — within-clip parent-local rotation evidence, actual 2026-12-12

Candidate-only extension, no teacher/training/production admission. No legal
DOF or physical limits are asserted. The prior 45 affine parent-control
candidates are unchanged. No source import, prior render court, or LBS court
rerun; no Colab/GPU run. Owner reused: native_axis_frame_motion_candidate_v1
rotation6d decoder. New clip-motion candidate uses SO(3) logarithms, separating
reference-relative, clip-start-relative and consecutive within-clip samples.
Cross-clip transitions are prohibited. 0.1/1/5 degree thresholds are sensitivity
diagnostics only; moments are not energy, physical rank, or legal authority.
Consecutive finite displacement is not instantaneous angular velocity.

## Actual inputs
Global orientation rebind RESULTS.json bytes:
1d5fcebf25be60dfc5edee79d96c64c3f66bd7839710433cb04c252373273981
Drive folder https://drive.google.com/drive/folders/1X8S9jwCHNqhbzPwRGDZe1X-0g-ETwROb
Exact actor folders:
- SK240: 1pTTVCSH63CmjkxVScDntwg32WXNeNdSj
- SK363: 1aFN9qo-Jr8CnicJe9O3mBXm0TzxRAXBb
- legacy__astronaut: 11YfbRsVzxCltJeWO09kTtTVhYv06A24K

All three binder canonical digests, role-binding canonical digests, all
21 TRS array digests per actor, positive role and frame payload/mask digests
matched the existing rebind lineage. No role/frame admission changed.
343 states, 200 actions; 340 reference-relative, 320 clip-start-relative
and 320 consecutive same-clip state pairs across the three actors.
Max rotation-vector matrix reconstruction absolute error 8.881784197001252e-16.
Local isolated exact decoder extraction and new candidate tests 5/5 passed.
Repository-wide package/import and CI integration not run in this session:
local git network unavailable; GitHub connector used; [skip ci] protects
quota. No claim of full real actor model F/B.

## Actual per-joint moment fractions at >1 degree
| actor / role | reference-relative | consecutive |
|---|---|---|
| SK240 elbow_l | .79639/.19643/.00718 | .76533/.21607/.01860 (106 active pairs) |
| SK240 elbow_r | .81524/.17651/.00825 | .57272/.35049/.07679 (153) |
| Astronaut elbow_l | .88809/.08564/.02627 | .80422/.13175/.06403 (29) |
| Astronaut elbow_r | .65009/.24650/.10340 | .51609/.41671/.06720 (17) |
| Astronaut knee_l | .98209/.01637/.00154 | .98415/.01212/.00373 (7) |
| Astronaut knee_r | .98292/.01693/.00015 | .98356/.01370/.00274 (8) |

Multi-direction sampled elbow rotation persists within clips; not merely
a clip offset. No conclusion about independent actuators. Astronaut
reference bend sine .123/.139 increases to .916-.993 at selected bent
states (elbows and knees). All three actual front/side landmark/retained
geometry atlases visually opened; landmarks visually plausible, not a
complete pose/deformation/semantic authority. Samurai ankles still lack
role landmarks; not missing physical feet. Baron right knee still has no
sampled >1 degree rotation. At >0.1 degree, Baron left elbow has 14
consecutive active pairs, leading moment .9999649074; left knee 16 pairs,
leading moment .99999999999; both zero at >1 degree. Shoulder left
at >0.1 degree has .625884/.321056/.053060, right
.755831/.161479/.082690. These support further native control
investigation, not shoulder xyz authority.

Full local result byte SHA256:
687882ad7fe0cd319cbd18f170d23b5d9b8caec59df5258fe4944812ba5e5451.
Result is per-action and per-threshold; local artifact, not claimed uploaded.
Code a480a97d260b2d2c04a0d1570a12f0cca58779b8;
test commit c1ce97cd3f9df1ce53146816dfee131409da4be6.

Next: inspect source control/channel evidence and affine chain response for
multi-direction and helper actions; distinguish observed rotation, actual
deformation, geometric/anatomical frame, independent directed actuation,
runtime authority. In particular use Baron shoulder/wrist evidence to
guide further grip feasibility without assuming XYZ permissions. No
new teacher, no forced fixed attachment, no change to generated runtime HOLD.
