# V65.5 — SK175 orientation and anatomical layer review (2026-12-11)

Owner correction: visual audit must check whole-actor orientation, not just
visible geometry. Declared glTF RH_Y_UP is a coordinate convention, not
evidence that an authored actor or pose is correctly upright. Do not select
a camera convention by assumption. A valid anatomical calibration is not
necessarily an upright observation frame. Do not straighten an authored
pose or change native TRS, geometry or weights to make a picture vertical.

The prior geometric reveal court used identity anatomical-chart camera
basis. Its source-address replay remains valid for those rays, but it
did not qualify observation orientation. Prior source-up render court
qualified camera execution, not actor posture or physical ground contact.
2c562df added the existing source-up basis transport; 561fd3a replaces
the implicit choice with explicit DECLARED_SOURCE_UP / ANATOMICAL_CHART_UP
diagnostic modes, pinned binder identity and orientation_review_qualified
false. fd2ce5e adds transport parity and no-auto-authority regression.
New repo tests pending. No rerun of the previous cohort notebook as-is;
its signature predates explicit camera mode.

Actual SK175 Epona: selected binder
fda67d6e0bafdb483fe3880166afb75e345de4c9a4bb6c8e7e5315b1d491c65c.
21/21 array digests, canonical binder and ordered faces verified.
Actual reference default + 17 authored state rows. Independent NumPy
local TRS FK and native indexed LBS replay reference max L2 residual
1.5650705580005959e-15. Source-up to anatomical-chart-up angle
14.00785360749428 deg. Reference pelvis-to-chest chord vs declared source
up 3.655998727389649 deg; sampled state range 2.828512413583007 to
44.23024765515479 deg. Ankle height difference in chart-length units
0.021562901995229717 reference, range -0.06159352599474096 to
0.30041141055943615. No physical contact inferred from those values.
Reviewed exact textured primitive atlas (25 primitives), four-view
reference review and new independent geometric two-basis comparison
atlas. New atlas uses approximate depth-sorted polygons for visual
diagnostics only, not measured RGBA/visibility. Source-up is visually
more appropriate for this selected Epona pose, not a cohort decision
or gravity proof. No automatic full actor orientation admission.

Layer result: 8725 guaranteed L2 faces of 58480, 0.5811251776941486 /
3.9948549121025447 reference area = 14.546840635779054 percent.
Known anatomy raw boundary edge count 1369 (raw UV seams included;
not a missing-anatomy metric). Primitive 11 independently isolated
torso/thigh geometry (3151 faces) stops at shoulders and above knees;
known head and hands separated. Textured atlas primitive 3 is stockings/
legwear candidate, not qualified underlying leg anatomy. Existing
unresolved fragments not silently relabeled. Isolated known anatomy
visibly incomplete, complete anatomical supervision not admitted.
Positive reviewed hidden torso/thigh surfaces preserved. No inference
that every unresolved face lacks underlying anatomy; no global negative
completion label. Further exact per-region review required.

Next: compare selected pose orientation in all 15 actors using prior
reference/primitive atlases and pinned joints, explicit observation
frame review distinct from anatomical frame and contact. Then solve
unresolved layer regions and qualify reveal channels. FRAME/DOF and
attachment remain required before training. No new optimizer or
training admission. No topology change.
