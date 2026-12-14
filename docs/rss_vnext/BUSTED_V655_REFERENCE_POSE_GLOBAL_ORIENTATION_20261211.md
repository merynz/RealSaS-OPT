# V65.5 — distinguish reference pose from global orientation (2026-12-11)

Owner decision: preserve native mechanically valid reference pose; do not
teach avoidable arbitrary global pitch/roll/yaw. Do not equate declared
source Y-up with correct actor orientation. Neither anatomical up nor
source up is automatically a world upright. Need independent visual and
mechanical orientation review, distinct from per-joint FRAME/DOF.

Root cause confirmed in models/rss_vnext/material_canonical_frame_v1.py:
calibrate_anatomical_frame_v1 uses lateral = right hip - left hip and
up = chest - pelvis, then projects up orthogonal to lateral. This transfers
authored hip inclination into global chart orientation. Useful anatomy
calibration, not necessarily presentation/learning orientation. Scale uses
median reviewed bone chord ratios and origin uses pelvis; neither requires
a forced A pose. Existing native binder already accepts an explicit proper
frame rotation; avoid a parallel binder or silent override.

Retrieved selected TRS identities for all 15 actors from pinned run
https://drive.google.com/drive/folders/1w9GQWRUgP7VoUpTWvD8NkKhoLfJQ4U76
and compared declared Y with chart Y from frame_rotation[1][1].
Angles (deg, full precision retained in source records):
48bf215c0588fbe9a34b 6.173194; SK151 .015386; SK175 14.007854;
SK186 7.025492; SK204 16.864942; SK240 17.669043; SK274 2.484565;
SK290 23.279383; SK332 .950012; SK363 9.437325; SK365 15.795879;
U1027 9.973561; legacy__astronaut .000006; legacy__hashibira_inosuke
21.319112; legacy__hitsugaya 1.815375.
6/15 exceed 10 degrees (descriptive only; not a rejection threshold).
Source identities fetched; complete cohort array/pin audit not rerun here.
Reopened all 15 existing four-view reference atlases, including Epona in
previous turn. Visual review: Inosuke and Kettle Samurai have bent limbs;
SK204 and SK365 display floating/flight-like poses. Do not manufacture
ground support or force ankle levels. Pumpkin Knight old scene shadow
plane visibly tilts in chart side views; excluded scene geometry is
not certified physical ground. Existing atlas 180-degree panel often
shows front; azimuth labels alone not a front authority. No cohort-wide
corrected orientation or front label admitted from this review.

Actual independent NumPy experiment on SK175, binder
fda67d6e0bafdb483fe3880166afb75e345de4c9a4bb6c8e7e5315b1d491c65c:
verified canonical identity, all 21 arrays. Same 46,611 vertices, 100
action nodes, 18 saved states. Candidate B source-up projected heading
solely for numerical experiment (not admission). Q=B^T R, det(Q)=1.
Rotation magnitude 14.008376382890217 degrees. Transform only each root's
local rotation and translation plus output origin offset. All 99 nonroot
local rotations/translations bitwise identical; all logscale, bind
matrices, topology, skin and state IDs unchanged. Same chart origin/scale.
Compare independently replayed old and new indexed LBS on all states:
FP64 max new vs rotated independent source 2.410194607601094e-15;
equivariance 1.4582412008466079e-15.
FP32 max new vs rotated source 1.5660235425316917e-6 (old 1.4591474323943278e-6);
equivariance 6.195222591989005e-7.
Independent NumPy not actual repo migrated binding; no new receipt.
Thus a proper global gauge change need not alter local mechanics.
A new approved frame would require actual binder owner and full dependent
receipt regeneration (geometry/AXIS addresses, record partition, camera,
IRIS grids and attachment). Do not simply modify camera or relabel old
hashes. Do not apply Q per joint. No forced skeleton, no source-up default.

Next compare both orientation alternatives with exact native geometry
and reviewed landmarks on all 15; choose or withhold orientation on
actor-specific visual/mechanical evidence. Evaluate any different native
reference state only if genuinely improves reconstruction without changing
native mechanics. Then complete SLR geometry, per-joint FRAME/DOF,
attachment/constraints and full Factory checks before training. 
All candidate/teacher/training admission remains false.
