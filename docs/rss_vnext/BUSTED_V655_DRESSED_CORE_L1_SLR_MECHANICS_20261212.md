# V65.5 — reviewed dressed core, native appearance and independent mechanics (2026-12-12)

Product-owner clarification 87bcf3c56af55c1d61e40c634dfd57901a424022:
minimal core may preserve fitted/painted clothing and source appearance.
No need for naked anatomy or independent physics of every garment.
Reopened both actual L0/L2 RGB + normal six-view atlases. These two
body/core appearances are acceptable as native minimal core candidates;
previous clean-texture HOLD on this ground is superseded. Do not remove
authored paint, invent a surface or relabel baked masks as removable.
Full independent normal/camera/appearance qualification and rights
remain separate. No registry/admission issued.

## Actual L1 source review
Both pinned VRM sources and all 40 raw F00 array hashes rechecked.
All 48 previous PNG bytes and their four receipt byte hashes verified
against prior actual F07/F04/F05 results. Actual geometry, texture
centroid projections at six angles inspected; proxy is not F05 render
or exact alpha integration. Explicit per-source material decisions,
not an automatic classifier: materials 0..9 retain core, 10..12
retain dressed (tops, bottoms, footwear), 13..15 full-only hair.
All 148 primitive owner/material ranges verified against actual raw
source addresses. No shared retained/excluded vertex index at L1;
all retained triangles have positive posed area.

| Source | L0 faces | L1 faces | L2 faces | L1 excluded hair |
|---|---:|---:|---:|---:|
| 4522828981943316565 | 24888 | 16282 | 10882 | 8606 |
| 7420377494869812317 | 24852 | 16246 | 10882 | 8606 |

Old L2 face addresses unchanged exactly. Actual L1 retain/drop array
digest A 064fc9ca662531e6d21a7803b0c77266432282079ca53992d4f471ebb1355b00 /
48c5999c942b348a9276bf553411f6e0c58cd90a276493e17950fdb926c3eebb;
B 45d8c99ac480b49e21110640aa96cb470bcd63e5a603cd4dfd1f6b137c4ff79b /
4bb633e46a9865cee8b9073b551e878605e8fb81a198cf3d89523dbcd8abda74.
Actual F04 isolated existing membership operator reproduced both prior
canonical membership candidate pins exactly. New ranges narrow
previous intervals only, all three levels reviewed candidate, no
unknown intervals, identical L0/L2 sets. New membership candidate pins
0ffa9612d8edd5652a1f5a273067b34b1e8a0657ca87b42f7ca8548ebb5e4c3e /
a00b2177542cf034ee389f77f3917c316651e543aa7183356fd6db1af2ecd969.
Dressed review pins
7a63dfc5529a47c2dce8ded4c86c6baf2786fb7ca3c50ded6b75a261bf291e3f /
2ac3bbcda307e03900ba473bbca0d4fad7a78febcc0c98aca320b1199347c04c.
This does not qualify removable instances, physical controls or
mechanical attachment; no new SLR role targets assigned.

## Implementation
bb4bca5dcd60e5b4271d15cbeb096e0474f00912 adds reviewed_actor_dressed_core_selection_v2
to existing native_reference_render_plan_v1.py. New explicit review
schema, pinned F04 level-1 review and scope, fully resolved membership,
exact retained/excluded addresses, shared raw index HOLD. Explicit
REVIEWED_NO_OP allows identical L0/L1 without forcing artificial
separation. Original equipment-removal v1 branch unchanged. Existing
plan replay supports the new schema through same actor_scope_layer_review.
ec5387ab5fa206b9f8f0255dffe5f347c6f63e3e forwards L1 review through
existing native_reference_render_geometry_v1.py TRS bridge.
6ccfb51b9cef81a870015f3acf4690931dff1f23 adds tests/models/
test_rss_vnext_native_dressed_core_selection_v2.py. 4/4 isolated tests
PASS (extracted function, existing digest semantics; no full repo
execution). Function readback length 3203 FNV64 6ecbe942d144e2a7.
No new model head, objective, or renderer.

## SLR and mechanical connection
Actual native_material_training_v1.py _memory adds predicted face
SLR mechanical features through AXIS relay attention only under
E3_PREDICTED_CONDITIONING; _surface_context adds predicted face-to-
vertex delta for MIRA only under E3. MaterialSLRHeadV1 produces
role logits and normalized instance embedding; positive/negative
instance pairs are independently reviewed. Default config
material_slr_policy=E2_DIRECT_SUPERVISION, not E3. Current diagnostic
role-only targets have no qualified instance pairs. Do not enable
E3 by default, claim trained mechanics, or conflate Stage B
membership with instance/attachment supervision. Future actual
instance target and F/B audit must assess gradient and information
routes separately. No physical authority inferred.

## Targeted L1 court
Local BUSTED_V655_VROID_L1_ONLY_CPU.ipynb SHA256
f4eb6840741827f38ba1e502d309f411a779ac7f21966412c1deee83ce0a56d3.
Exact repo 6ccfb51b9cef81a870015f3acf4690931dff1f23. Reuses previous
F00/F02/F07 records, verifies all 48 historical images. Runs new
L1/L2 selection tests, existing F04/F05 owner, 24 new PNGs only
(6 RGB+6 normal per actor), fresh or existing Blender 4.0.2 CPU.
New membership changes reference-program/plan digest; planner source
change also changes renderer pin. Notebook compares exact geometry,
cameras and L0/L2 face addresses with old plan, but does NOT rebind
old receipts to new identity. Historical renders stay valid for their
own plans; cross-plan joint bank qualification requires explicit
equivalence/provenance review. No repeated F00/F02/F07 computation or
L0/L2 rendering. Notebook syntax/schema checked, not executed.
Output MyDrive/BUSTED_V655_VROID_L1_COURT/<run>.
Local REVIEW_RESULTS.json byte SHA
b7f52a8bacdf9c47d3cb7fb9f64187aaf661da5151783d34c49c8b3e9db879ae;
F04_REFINEMENT.json byte SHA
8d9e8e950754b429d60e9b91cdcc781c973a49d3837fb316c660321001561dc3;
L1 atlases b8d687b12f8dc9c268cecdbb8ee5478436291292e7b89ba60c3243ed63e66776 /
28e2097f79908e45818c44bf61ebc73c20a6d8de4cf30bc5b9ff81e209907cdd.
No GPU, CI, merge, teacher or training admission.
