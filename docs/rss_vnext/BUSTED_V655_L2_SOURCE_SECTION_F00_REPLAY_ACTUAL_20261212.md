# V65.5 — L2 source geometry versus alpha, and refined SLR F00 replay (2026-12-12)

## Existing cohort screening
All 15 exact orientation-rebound native reference records and all 21 arrays
per actor checked against original global orientation RESULTS byte SHA
1d5fcebf25be60dfc5edee79d96c64c3f66bd7839710433cb04c252373273981.
Primitive-colored XY/ZY triangle projections inspected for all 15.
No complete underbody was established by this broad visual screen.
This is NOT an exhaustive absence proof for every source; mixed
primitives may hide meaningful surfaces, and primitive ID is not SLR.
No successful prior L0/L1 renderer court rerun. No inferred anatomy.

## Two additional actual VRM0 source diagnostics
Existing Drive BUSTED_VROID_AI_TRAINING_SOURCE_v1 folder
12ejc8lwVTZaIBr_Mu4OVt9X5fQi_W621; download_manifest.jsonl
1eU2wrQR8AWtP3e6XQg0_pN8T5pGHMNcM byte SHA
5f85a9d18af9d61fee20abd43845ce3cd1b8d44bb2efa80bdbf3bdd23f07e1b5.
3709 manifest rows, 2565 DOWNLOADED, 1144 UNAVAILABLE; only 2
DOWNLOADED rows with literal ai_training_evidence=EXPLICIT_ALLOW.
Do not treat other rows as disallowed merely because this field is
missing, or these two as rights-admitted. Both NOT_EVALUATED,
embedded VRM licenseName Other. Research geometry audit only.
Exact raw_vrm folder 1SGUiSfsGTShe6Zym7EIY-7EpQRHuw1nV.
Exact names located by folder pagination after filename search missed.
3546853004395375224.vrm Drive 1orTu0skKTnffZLRry673A8UEodQhoNe2,
SHA 6631fdca419cdda182968b8a7d4157480c4f5da65519c809f9ecb4ddc6a7f82d.
5683552399841674566.vrm Drive 1inyUnRepzRQirWtn5FWss1PdsTD1P6Kv,
SHA b6e34aef10f48b7fc63533cc1cb6a50521a6f32081ddf6491f220bb14a7281e8.
Both match original manifest bytes. Parse GLB header/accessors with
offsets and stride; preserve shared mesh vertex accessors across
primitives, source faces, skin weights and actual source hierarchy.
Independent source default FK and LBS on face/body/hair meshes;
max LBS vs node-transformed bind XYZ L2 1.257647726249951e-7.
Not an RSS binder/structural admission. Default source morph weights
zero, no animations in either source. Both contain explicit body skin
material 8, separate garment materials, 54 humanoid role entries.

| Model | Body skin faces | Skin vertices | Raw open edges | Centroid alpha pass/fail | Empty selected, nonempty body plane /63 |
|---|---:|---:|---:|---:|---:|
| 3546853004395375224 | 10029 | 6158 | 2153 | 9875/154 | 14 |
| 5683552399841674566 | 7628 | 4630 | 1534 | 7586/42 | 20 |

Positive skin support on all four arms and both hands does not imply
complete geometry between joints. Both actual skin-only projected
triangle atlases inspected, with alpha disregarded and with diagnostic
centroid alpha coloring. First has gaps in both forearms; second
has gaps in arms and upper torso. Material names guided explicit
candidate selection, not a universal role classifier. Centroid alpha
uses nearest UV sample only; not actual texture filtering, normal
transport, alpha-aware render, or pixel footprint. Both body materials
MASK cutoff .5. No alpha override used as a training image.

63 section probes each (7 actual humanoid segment axes, fractions
.1-.9): bilateral upper/lower arm, bilateral upper leg and hips->chest.
Plane through actual source pivot interpolation, normal along segment,
entire body mesh compared against explicitly selected material 8;
no radius heuristic. A plane with no selected triangle incidence
even before alpha demonstrates the gap in that selected geometry.
Positive intersection anywhere is not proof of intended limb coverage.
First model empty selected at both forearms fractions .1-.6 plus
right upper arm .8-.9. Second empty at bilateral upper arm .4-.9
and bilateral forearm .1-.4. Each such plane intersects full body
mesh; no complete L2 qualification for either source.

## Implementation
07149f10ba7dd9deda28b4ca77846c3152b49926 adds
native_slr_section_evidence_v1 to existing
tools/truth_foundry/native_trs_slr_role_binding_candidate_v1.py.
Exact triangle signed distance min/max, classify crossing vs touch
within explicit tolerance, whole mesh and selected face counts.
No new topology, distance-to-bone association or new authority.
fe2ca44d23cf0bba092ac7afd0264658a19c174a adds 3/3 locally passed
isolated tests: empty, crossing, touch, all-unknown, invalid normal,
negative face address and no mutation. Readback function length
2173 FNV64 bc2e34748be96e38 matches tested source; test blob
54f049193658d79b50eb3d06044dd31badc79ec1. No complete repo CI.

## Replay of previous SK175/SK186 SLR refinements
Recover original F00 snapshots, SK175 F00_BLAS1
1TjNbVKmdTMRrX6RmqrcTA5CFG9THxyc9, SK186 F00_BLAS2
1eoN7wITFlSgKrsXn34LtyLfF20qLLwwA. All 18/20 raw F00 arrays
verified via existing _valid semantics, external candidate pins
0efd4d58084816c0acc9a3f74f380165f075aceb22b54c6ef0beb89108646fdc
and 47230a587216bd78207156622a20d05407e8dd2be639ee377802bae579876f8f.
Exact faces, vertex rows, primitive owner, source asset, scaled bind
XYZ join with already pinned TRS records. Extracted existing carrier
compile and SLR role transport function bodies executed locally;
prior carrier namespace/role hashes reproduced exactly, new role
arrays equal previous independent refinement diagnostic. No previous
known label changed. New candidate carrier namespace/role hashes:
SK175 e975e144492063d57765f930323e13c0facf10e42eff9625fd5de456a76bc33f /
4d28273fc78a18287a109d13f5bec0c167bfb5c6866cd0e2bfdba8b3c8af7a1e,
35500 known, 22980 unknown.
SK186 1928b30db27fe2712940bec62568a598c2814a99e2d5e35a8ba1fb701414d510 /
84f785b5d83941525e2218e53e20d145353a3e7cefcc61cca4f0d9fd8e17448e,
5578 known, 17194 unknown.
This is F00 + carrier + role transport replay, NOT full structural
witness or model objective replay; no newly bound teacher or training
target. Prior pinned attachment/structural receipts remain unchanged.

Local artifacts v655_l2_screen SHA256:
SCREEN.json 387212d9cf4afe149dedea9c741aa816869d06fb91af610881852c0218b7cc90
COHORT_PRIMITIVES.png 49f1be707b5318c3bb801dba21c5477b2b73d063f453a55d71682874eb5d56a6
VRM_SCREEN.json d27ffea16b86138d61bbda8ec19a60836c2e0e3b2c58aa10bab147c6a7380e84
3546853004395375224_BODY_SCREEN.png e4590a2b41a716ce8d2901a9f6b2c5ec48535ab6dc4d9079d3ffb24fb787726c
5683552399841674566_BODY_SCREEN.png 0b57bdb043c73c0ec996520b0610f8d960baafcfab62ea45c9ba0b85ac63ab11
CARRIER_ROLE_REPLAY.json d7fe4fefbcb9a7ec1fc39e01c721554604b3e0f7e8a7bcc20617252a40b91911.
Local results not claimed uploaded to Drive. Full L2 remains HOLD.
Next: use targeted source with verified complete underlying body and
separate garment geometry, rather than assuming VRM Body names or
opening thousands of unqualified candidates. Preserve positive
geometry where present, unknown elsewhere. Existing F04/F05 owners
for first actual complete L2 selection and independent render.
No notebook/GPU/CI/merge or teacher/training admission.
