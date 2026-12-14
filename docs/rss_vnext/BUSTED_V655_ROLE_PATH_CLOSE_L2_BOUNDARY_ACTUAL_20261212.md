# V65.5 — 15-actor native role-path close and L2 anatomy boundary entry (2026-12-12)

## A: Remaining eight actual actors
Existing native_axis_role_path_motion_v1 used without changing the
representation. Exact per-actor binder and role hashes, all 21 TRS
arrays, role and FRAME masks checked against global rebind RESULTS
byte SHA256 1d5fcebf25be60dfc5edee79d96c64c3f66bd7839710433cb04c252373273981.
Drive folder 1X8S9jwCHNqhbzPwRGDZe1X-0g-ETwROb, exact actor folders
SK151 1ihun_oSMgp-gjUNY3q7vtsmt8mHNGKmq,
SK175 13wIheqY4MA6T58M0Qw-BSYT4LL1lWv2e,
SK186 1z-Lb2aRqLq3nKZPflglN5lLzk8fbvbAO,
SK204 1fx_uZbI38dRAitN3YOle7nb6sAAWdNvm,
SK290 1p0gSEJo0jP8qTgdE-xYoUdoc0bkOcQHf,
SK365 19gMj5eds5qnvUMmxKjgAQxe2-B3qRO7o,
U1027 1Fp4iNHmSlgtVgjH6BKwy40nBplYCHA0r,
48bf215c0588fbe9a34b 1IH1BSBX6mtaymheprbAxa7a3CzIx_wAG.
Eight new actors 144 states, 710 actions, 128 same-clip transitions,
144 observed semantic paths, 27 multi-action paths, 2304 path-transition
observations. Cumulative 15 actors (Asuka separate), 899 states, 1162
actions, 832 consecutive clip transitions, 266/270 observed paths,
4 missing, 0 nonancestor, 50 multi-action, 14496 path-transition
observations. Max ordered affine delta reconstruction 4.440892098500626e-16,
relative FK compare 8.665270649806572e-16 cumulative.

Nine additional unknown intermediate actions; choose largest observed
ordered contribution, replace that exact local TRS at sample source
pose while all others remain fixed. Independent full surface CSR LBS.
These are hybrid diagnostics, not standalone authored controls.
| Actor/action/node | Moved vertices >1e-6 | Max chart displacement |
|---|---:|---:|
| SK151 5/16 | 7329 | .1606511926 |
| SK175 10/43 | 36453 | .7315235494 |
| SK175 15/44 | 35537 | .5691801429 |
| SK186 13/21 | 8487 | .0588056314 |
| SK204 11/23 | 16220 | .4781248357 |
| 48bf 7/141 | 2950 | .0176586254 |
| 48bf 21/143 | 0 | 6.6671181e-16 |
| 48bf 31/144 | 0 | 6.7135367e-16 |
| SK365 9/26 | 12949 | .6735607184 |

Two near-static examples still have skin support (558 and 542 vertices);
no negative role, locked DOF, or removal inference. All new isolated
trials unchanged outside descendant support exactly zero; baseline
replay max abs 1.9984014443252818e-15 and independent subtree affine
max abs 8.881784197001252e-16. Six actual actor front/side point-cloud
atlases inspected as montage; large hybrid displacement does not
qualify physical pose legality. Cumulative 16 unknown intermediate
actions, 14 measured deformation (not including the 4 Baron
source-named twist side branches). No repeated prior successful court.
Source metadata coverage remains partial (Baron and Link), not a full
A or physical controller-law closure. Local new RESULTS byte SHA
30b82af6be05abc1b8820f8ebf57d6727e12ac6e06788011f0be87ed971ecb0f;
merged COHORT_RESULTS acb1c345752a2fac0959ba7e9529e631892fe9cf6d6657d40c73897eb0ee2db4;
montage c3d392e562ff26519049af0f6ae4255d5feadc012376c95df6e3244c49bbd2fc.

## C entry: native anatomy evidence is NOT full L2
Existing F05 actor-scope layer review supports L1 only. Do not simply
enable L2 by selecting role==anatomy, or equate SLR role with membership,
surface completeness, removable instance, visibility or pixel footprint.
Existing complete L0/L1 renders not repeated.

081de004479cd260f758b610d19e7355e519929e extends existing
tools/truth_foundry/native_trs_slr_role_binding_candidate_v1.py
with native_slr_anatomy_boundary_evidence_v1. Exact original indexed
edge incidence on reviewed anatomy faces, partition into source-open,
anatomy interior, cut to known other role, cut to unknown, cut to
out-of-scope, and nonmanifold. No vertex welding, no geometry repair,
no role/instance/membership generation. Open edges can be seams or
actual geometry termination; never certify absence by edge counts.
265c62bc1a8d875a0a162d95b6aa66cc8e0beee4 adds regressions:
3/3 isolated PASS (domain, no weld, nonmanifold, unknown and outside
scope classes). Exact readback function length 2592 FNV64
18ed53b3877adb08, test blob 95f638638a0a75f6a8e6d61bb4f9ece0efefb877.
This is a diagnostic owner helper, not a new model loss or renderer.

Actual SK175 Epona and SK186 Ardeth: all 21 binder array hashes,
all four SLR target arrays, role/visual carrier review digest pins,
native face address order and VAL split verified. Independent replay
of explicit carrier group to SLR role decisions agrees exactly with
stored masks; no name-based inference. Both actor domains contain
all native face rows. Instances all -1, no reviewed pairs.
SLR binding pins:
SK175 a9550682b065d6086dc040b5e4acadc63e28c77e7e8ae5ffdcadaea7ad25b4a1,
SK186 f6f333eb5ab968c3a026daf9d8e701971cae2bba7d1f8f963ed7cf6ada0a2032.
| Actor | All faces | Positive anatomy | Unknown role | Anatomy reference area fraction | Source-open anatomy edges |
|---|---:|---:|---:|---:|---:|
| Epona | 58480 | 8725 | 32671 | .1454684064 | 1369 |
| Ardeth | 22772 | 352 | 18802 | .00022937187 | 32 |
Epona anatomy source-open groups: hands 552, torso/thigh 367,
eyes 40, mouth/teeth 124, head 286. Ardeth eyes 32. In both actors
all other boundary classes zero except interior (12403/512).
Reference area fractions measured on actual posed triangles, not body
coverage or screen-space area. Projected triangle atlases inspected:
Epona positively reviewed torso ends at shoulders/thighs, separate
hands/head; lower leg and covered limbs are not established by this
positive subset. Ardeth positive anatomy is only eyes; unknown
armored surfaces cannot be called absent anatomy. Atlas uses depth
sorted triangle projections, not alpha-aware independent F05 renderer.
Initial plot titles called XY front/ZY side; corrected to explicit
projection directions to avoid camera semantics claims.
No true L2 render qualified, no body completion invented. Next inspect
unreviewed original primitive/component geometry and material evidence,
then use actual full-underbody assets if not present. Extend existing
F05 only for independently complete reviewed selection; keep
partial observations and optional target masks otherwise.
Local result byte SHA 467d576d8cde6e9406eeed5fae600e28daba350dd0b980f84e144ffaf8492157,
atlas SK175 23b477a782594f62ff928862a1e29f1461f5e2b5c38a9a02901c71baa1acd6f1,
SK186 c7bd1b8c39ad085130b74e627ccc6b4a3e86f2aa4bcc3e4ea72d22876c3797df.
Local files not uploaded to Drive. Full repo CI, full model F/B and
physical authority not qualified. No training, no notebook, no merge.
