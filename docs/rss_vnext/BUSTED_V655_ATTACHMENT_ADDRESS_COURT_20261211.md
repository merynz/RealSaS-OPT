# V65.5 native attachment address and carrier court — 2026-12-11

Parent 7295dd7f16c24013a14d656d83963f219513ccec. Source-up observation
15/15 remains intact. No render, model forward/backward, or optimizer run.

## Actual independent audit
Verified all 15 pinned F00 identities/array hashes, all selected TRS identity
and array hashes, exact ordered faces, and all 15 retained textured atlas
byte hashes against R2 review. 306606 original faces, 899 saved state rows.
Use R2 carrier memberships (including the Epona expansion), exact reviewed
SK290 actor scope 3827cc2350439a22088692aad75f669f4c9a2d7509802c082851d2c04a065338
to exclude its two SCENE faces from selection and comparison visualization.
No topology rewrite or source weight normalization.

24 visually reviewed equipment groups on 14 actors; Astronaut has no
reviewed equipment group, NOT a verified negative. Finite reference sample
grid beta=(i/4,j/4,(4-i-j)/4), 15 samples per native face. Choose closest
sample pair to other non-equipment-reviewed candidate rows; these include
unknown semantics and are NOT certified holders. This is a finite sample
upper bound, not exact continuous minimum, not a source socket review.
Preserve addresses across all saved states. Add the already reviewed Knight
face5549/3151 pair separately: total 25 pairs, 1789 selected-reference/authored
pair-state measurements. Default retained separately when not selected.
New core computes points by interpolating posed native indexed LBS vertices;
no barycentric averaging of skin parameters before LBS. Pin review, binder,
source and resulting arrays independently, no admission. Local numerical
core actually executed all 25 pairs and two synthetic pytest cases passed.
Repository wrapper + third synthetic test execution still pending CI.

Reference / max gap (anatomical chart units):
Hawley projectile .0009797347664916626 / 22.706314782444135;
Epona blade .004301429818205996 / 1.4559622661463136;
Inosuke left .00046538897784856054 / 1.1952678829580161;
Hitsugaya sword .0018027030238946865 / .6876461933154964;
Pumpkin Knight scythe .001718799019502575 / .0017188827032897829.
Knight sparse grid .13496991432348385 versus prior fixed continuous
address .005692085973576141: coarse sample cannot be treated as min distance.
Five geometry projection atlases (reference and max observed gap, fitted
individually, painter approximate, not RGB/visibility) reviewed. Inosuke's
left candidate other face is boar-head surface; reject as grip evidence.
Hawley projectile travels far from actor; not forced fixed socket.
22 comparison endpoints have unknown semantic group. No contact labels.

20/24 equipment groups: all covered vertices have exactly one source
action with weight exactly 1. Independent local TRS FK + indexed affine
skin replay for all those group vertices in all saved states, maximum
L2 residual 3.1887955513483207e-14. Not proof of rigid Euclidean motion:
maximum relative linear singular-value deviation 0.0003494831624193395
(SK363). Four mixed-action groups: Epona expanded blade (102..106),
Hawley bow (78..81), Inosuke right (50,51), left (34,35).
Single action is not fixed host: projectile local matrix change
22.188094287917757; Hitsugaya sword 1.340450105918138; SK151 pitchfork
1.0232465630797976. Projected action graph parent is not necessarily
immediate raw source parent. Do not reparent or replace graph/skin.

## Actual existing model owner and decision
Current native route is models/rss_vnext/material_indexed_socket_v1.py,
NativeIndexedSocketTargetsV1, native_indexed_socket_loss_v1: exact native
face targets [A,2], known mask, AXIS source socket anchor event order,
canonical witness/frame/native joint order, trusted independent registry.
Existing tools/truth_foundry/native_source_mechanical_evidence_v8.py
prepare_reviewed_socket_candidate_v8 requires reviewed directed endpoints,
distinct components, proper rigid frames, informative host motion and
host-local offset replay. A pair distance or single-action skin cannot
supply those authorities. The older Mstar live/seeded correspondence
routes are not needed for this native-address diagnostic. Unified model
configures max_faces=131072 with COMPONENT_SLR_V2, otherwise 32768;
do not assert the default cap is the active configuration. Exact profile
and per-anchor pair budget still require admission verification.

Factory decision: native action/skin is the primary mechanical carrier;
retain independently animated, shared-action, and multi-action groups as
authored. A socket/constraint is a separate optional teacher channel,
not a requirement to preserve native motion. Unknown/unobserved endpoint,
physical pin, and attachment event labels stay masked or absent; never
NO_FACE by default. No fabricated AXIS event, no source contact receipt,
no projection or forced rigid conversion. This solves preservation
policy, not production socket qualification. Actual directed event,
geometry/host-only intervention and qualified pin evidence remain open.
Do not block other eligible structural channels on unavailable optional
socket labels. Native TRS production teacher contract remains pending.

Independent audit JSON byte SHA256
bedc61beb925eccbfc0b85d9ec78115fba7d4489f92b3833260572f124dccbf6;
local exact pair review JSON byte SHA256
e074e63e309da081b0cb7677ab9624182b4cc28e76caa12cf968c344609c03c0.
Repository pair evidence retains original addresses and pins; use that
file's own per-review digest when replaying. Review file is hypothesis
inventory, not semantic or contact authority. Next: existing owner
qualification for independently evidenced socket events, then actor-domain
topology/loss; do not regenerate completed observation or F00.
