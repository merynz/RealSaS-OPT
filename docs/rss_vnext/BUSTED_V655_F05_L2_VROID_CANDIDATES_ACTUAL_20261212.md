# V65.5 — scoped F05 L2 candidate and actual VRoid underbody evidence (2026-12-12)

## Existing F05 owner
12c4508d69d4c2f46218cce5dabc450bb2cf49a0 extends
tools/truth_foundry/native_reference_render_plan_v1.py with
reviewed_actor_l2_selection_v1 and optional actor_scope_l2_review /
actor_scope_l2_review_sha256 in build and replay.
L2 remains withheld without explicit scope, complete actor-local
membership, L0/L2 level review and independently supplied anatomy
coverage review digest bound to the F04 level-2 review. Retained/excluded
native rows pinned; shared raw vertex index across retained and
excluded is HOLD. Explicit ANATOMY_ONLY_SOURCE can retain all rows,
REMOVAL_FROM_LAYERED_SOURCE requires nonempty exclusion.
No auto-label from SLR, no new renderer, no teacher/admission.
This verifies selection and external review lineage, not the actual
truth of anatomical coverage; a digest alone is not sufficient.
Existing L0/L1 and unscoped path unchanged by design, not full
regression-tested. e0d751fe7409479cb01820ad73e296f16a90be37
adds tests/models/test_rss_vnext_native_actor_l2_selection_v1.py;
5/5 isolated tests PASS, extracted function readback length 3454
FNV64 27e352a99f656040. Full planner/worker integration not run.

## Source screening
Three exploratory Quaternius modular files (Beach, Casual_2, Casual)
did not yield a complete-body candidate. The LBS-vs-node-coordinate
comparison has an unresolved ~.96 discrepancy, so do not treat
these previews as independently qualified native reference evidence.
Local RESULTS byte SHA c95dcb1cd14b2124ab7d33186f8485d94927df99dc647a7abb1a08f6254ed8c0.

Sir redirected to existing VRoid pool. Exact manifest
download_manifest.jsonl Drive 1eU2wrQR8AWtP3e6XQg0_pN8T5pGHMNcM,
2565 downloaded models, 2086 distinct character IDs, ~41.91 GB;
all VRM0 according to manifest. Header metadata is not anatomy.
Eight additional exact manifest files fetched (not a pool-wide
geometry scan). Two have no matching Body/Skin material name;
one has only four matching triangles. Unknown naming is not
negative anatomy. For matching source primitive candidates, full
file SHA verified, native default FK and indexed source LBS replayed
with actual GLB accessors, preserved shared position/skin addresses.
No independent F00 comparison in this new scan. Nonzero default
morph or unsupported accessor/skin is HOLD, not a negative label.
90 crossing probes per candidate: 10 actual humanoid segment axes,
nine fractions each. Whole selected triangle crossing and nearby
centroid radius .75*segment length are screening evidence only;
nonempty planes do not guarantee closed limb geometry.
Four of the eight new sources had selected crossings in all 90
local probes; body-skin material texture alpha checked directly.

| Model ID | Body skin faces | Local probes with selected crossings | Whole body texture alpha |
|---|---:|---:|---|
| 4522828981943316565 | 7732 | 90/90 | 255 throughout |
| 7420377494869812317 | 7732 | 90/90 | 255 throughout |
| 4821941168720689408 | 7340 | 90/90 | 0..255 |
| 5004303770765001684 | 6148 | 90/90 | 0..255 |

Choose first two for explicit L2 source review. Exact Drive raw IDs
16E1SThXz-LhogqtQKgvn2C4RpwBWm_CD and
1aEAVUsbzTmJFRyg5wu1Ep3blh8MG1THO, respectively. Source SHA256
9763434de205e4303bad23b514403d7355c2d1056f344d898527aa7170c19cc4
and aa9c73a9f087e48c8d28f27bec905f057880eeb9bc8bd0fe012f832417019a2b.
Separate character IDs 8120551812195084994 / 7434374823209090759
but shared topology family possible; not independent diversity proof.
Both have 7732 body-skin triangles, 3150 face/eye/oral/overlay
candidate triangles, 10882 total source selection. Source addresses
(node,primitive,material,face count) for BOTH:
(0,0,0,496),(0,1,1,96),(0,2,2,384),(0,3,3,224),(0,4,4,160),
(0,5,5,192),(0,6,6,192),(0,7,7,1064),(0,8,7,278),(0,9,8,64),
(1,0,9,4360),(1,1,9,844),(1,2,9,2302),(1,3,9,226).
Other mesh triangles 14006 / 13970; not yet qualified membership.
Six-view neutral projected triangle atlases inspected for both:
apparent complete silhouette, head+limbs, no filled-in geometry.
Not alpha-aware F05 render, no opaque replacement of source texture,
no face overlay role/physical instance decision, no claim of
watertight or complete anatomy. Whole body texture alpha is uniform,
face materials still have alpha semantics; appearance review needed.
Rights are NOT_EVALUATED in source manifest, no teacher/training.

Local artifacts v655_vroid_scan:
scan.py SHA 9ed2fe057cd6835541d2eb0307a18dd8157c466c8f19b91936ae119d04b2ee19
inspect_candidates.py 916ad43e4fcb6850f25078430d8a3f8f2d765d89c2b9d44723d703bd79b62fd7
LOCAL_RESULTS.json 1ce02b7edd2acabbf275cc2ea7c4b24790d00aed4f7279c18fad6159b96621b2
CANDIDATE_REVIEW.json b7bb93534075c3d4ef6d6265f2101a5083e4d34e574aa2ac513ee0181d35483c
452..._ANATOMY_REVIEW.png 6c5e40994777ae61a6a221dc3831580a0104d5a5bd82b7708d35d19b1eba28ef
742..._ANATOMY_REVIEW.png dfb68b991eb9314dbcaf5f021f6a0e8e1db8d4b952bcbc1bb515e01911a588a1.
Local artifacts not uploaded to Drive.
Next use first two exact sources for existing F00/F07/F04/F05 chain,
not thousands of downloads. F00 reader accepts .glb/.gltf not .vrm;
byte-identical .glb copy is possible but existing source-address
snapshot is glTF-only and must be reviewed for GLB support; no
fabrication of binder/pose/camera/rights receipts. Full independent
render and source membership reviews still HOLD. No GPU/CI/merge.
