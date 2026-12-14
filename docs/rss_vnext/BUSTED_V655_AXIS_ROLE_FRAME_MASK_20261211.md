# V65.5 — positive AXIS role candidate and independent FRAME mask

Parent fcb4f4cce08b2bd3cce2bedbb67ed0e838c0e4d4. Preserve all 90 existing
structural binding identities. No new F00, render, source-motion, optimizer,
or model training.

Independent local review: loaded all 15 F00 identities/array pins; compared
role subset from previous actual ROLE_FRAME owner results and exact prior
manifest. All 281/285 positive role candidates unique, in source palette,
and every retained anatomical ancestry relation agrees with native source
graph. No zero-length retained parent-role chord. 3 withheld calibration
roles: SK240 ankle_l, ankle_r (15,18), SK274 head (4); SK363 head has no
mapping. 1162 native action rows survive, 881 without positive anatomical
role label; never classify those as negative or AUX from missing role.
Three 10-panel geometric atlases inspected: all 15 actors front/side,
actual selected TRS geometry/joint locations for 10 locally retained
records (all array pins verified), independent raw default indexed LBS
and landmark-oriented diagnostic view for other five (reference default).
Those five diagnostic views are not a reissue of their exact calibrated
chart. No RGB/normal regeneration. These are position/ancestry checks,
not independent per-action anatomical rotation or legal DOF evidence.

Critical owner issue: qualified_axis_rig_skin_sequence_loss_v6 previously
always computed FRAME regression even with frame_dof_qualified=False.
Now optional explicit per-token frame_supervision_mask separates numeric
FRAME truth from structural event and legal DOF. Unknown frame payloads
must be zero before conditioning; unknown rows cannot train FRAME loss.
Existing legacy route with no mask is unchanged. Existing positive-only
body role CE is reused, not a new head. The native bound diagnostic route
requires zero FRAME values, passes all-false frame mask into encoder and
AXIS loss, and optionally verifies exact role binding from prior frame
evidence / subset + pinned binder + structural binding. Unknown zero is
not a rotation and is not used as a numeric target. Native local TRS
mechanical readout stays fully supervised; no reparenting or change to
source graph/skin. Legacy unbound diagnostic remains reproducible but
does not confer semantic authority. No fabricated full SO(3) from global
calibration, mechanical polar projection, or one bone direction.
Actual cohort role binding and full neural objective execution pending.
Test covers omitted FRAME loss and head gradient, positive subset and
rejection of nonzero unknown conditioning. Production teacher/admission
remains closed. Next actual role binding owner CPU, then separately
review per-action axes where evidence exists and appearance bridge.
