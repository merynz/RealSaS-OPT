# V65.5 — actual native AXIS FRAME/motion court (2026-12-11)

Actual run 20261211T203824071130Z, pinned aa9aa8bc35eaf253a15acf2fdc66b40463e8e38f.
https://drive.google.com/drive/folders/1VpbovDteQNRiZJ0xrofB2mMRPbv5iAgt
RESULTS byte SHA256 4732fcd337410749bc7cb4d651e0e31b37cd5e9c215d997866250cf6e4568659
STATUS byte SHA256 e1009ee4579fa90d017307329cc58fcbeee4c72e53eee1b5aadc41f5fffbcb21
MANIFEST byte SHA256 b15fae8af1682bac00296f5b73b658c7c6655eddaebec40d5dcf84c252151265

15/15 PASS_CANDIDATE_ONLY, pytest 8 passed in 11.06s, 8 existing
PyTorch warnings. Independently aggregated all rows, checked manifest
order, 15 unique candidate pins, unchanged 1162 actions, 899 states,
281 positive anatomical roles. 722 nonroot actions have at least one
sampled relative rotation >1 deg. This is not the count of unlocked
joints; 440 remaining action rows include roots and insufficiently
excited nonroots. Do not mark them locked or mechanically absent.

60 reviewed elbow/knee attempts: 42 corroborated frame candidates
(10 left elbows, 10 right elbows, 11 left knees, 11 right knees),
16 partial geometry/motion, 2 withheld missing landmark.
42 accepted from 12 actors (10 actors x4, 2 actors x1).
Maximum accepted unsigned line-to-bend-normal angle 0.017615906002185124
degrees; minimum leading angle-squared moment fraction 0.9999990289732398.
This moment is not physical energy or legal DOF rank. No intermediate
action between accepted landmark triplets (all 42 intermediate count=0),
so these results do not validate auxiliary/twist chain cases.

Actual held causes (not exclusive in general):
- Hand Painted Knight 0/4: elbow line errors 7.0559/41.6740 deg,
  both knees no sampled >1 deg motion. Do not discard native action.
- SK240 Kettle Samurai 0/4: elbow moments 0.796395/0.815237,
  line errors 18.0471/19.2661 deg; two knee attempts missing ankle
  landmarks. 239 states, not lack of animation.
- SK332 Link 1/4: elbow errors 52.7144/68.0066 deg, left knee
  good line alignment .613899 deg and moment .99996969 but reference
  parent linear condition 1.23222005. Right knee passes.
- SK363 Baron 1/4: elbows good line alignment .491222/.151403 deg
  and moment >.999997, but reference parent condition 1.01303235/
  1.01426880; right knee no sampled rotation >1 deg; left knee passes.
- Astronaut 0/4: observed multi-axis rotation and line error
  5.907–11.935 deg; do not force single hinge or straighten reference.
All other actors 4/4. 3 parent-condition holds are a specific next
affine-transport investigation, not permission to relax threshold.
Under nonconformal A, axis direction A*n and plane normal A^-T*n
are generally distinct; proper chart SO(3) convention cannot stand
in for full conjugated action A*D*A^-1. Separate native replay from
anatomical control convention.

Actual all 15 front/side point-cloud review atlases opened. Knight,
Epona, Ardeth, Inosuke and Hitsugaya accepted markers consistent
with visible landmark placement; Lizardman, Hatssut and Valkyra
retain nonstandard native body/wing/tail geometry. No visual evidence
of a new pose or graph replacement. Hand Painted Knight knees nearly
straight; Astronaut reference arms/legs nearly straight, weak bend
normal; Samurai ankle role absent, not absent physical foot;
Link and Baron held rows still have plausible pivot placements.
These are sparse selected-reference geometric diagnostics, not
continuous deformation or signed control-frame intervention tests.
Actual Knight binder state IDs independently reopened: default +
17 samples of source clip 0 from t=0 to 2.3599998950958252; no
generated intervention claimed. Other source clips inherited exact
prior binder provenance; not independently reopened every clip.

Independent Link spot audit: candidate canonical digest
43b4ec235204266f88bbd2d3558051778e70aa78d2e8ad9ac992ab62522c5d60
matches result. All 13 NPZ payload hashes independently recomputed,
mask only action 6 (role 17 knee_r). Other 14 payloads covered by
actual notebook owner; not all independently downloaded.

At d8d6b6e7da603609a2cac56cb4ca406336a64656 four CI workflows passed,
current-mainline-ci pending when checked.

Close sampled motion and 42 typed anatomical hinge candidates only.
Full AXIS FRAME numeric teacher mask remains false; 42 candidate frames
not yet attached to objective because native/source frame convention,
reference/control transport, sign and runtime interpretation need
separate qualification. No legal DOF, limits, control absence, constraint,
socket, teacher or training admission. No real actor model execution or
optimizer. Next investigate affine-safe reference/control transport and
explicit typed frame target contract, then attachments/constraints and
integrated Factory; avoid repeating this successful court. Source grid
is not predicted IRIS/TRELLIS grid; incomplete L2 remains withheld.
