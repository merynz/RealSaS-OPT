# V65.5 — original-source SLR refinement, not L2 completion (2026-12-12)

Recovered original SK175/SK186 archives from the exact source resolution.
Drive IDs 1FIujD6GToplcWCTt0hg6_qO8Vjgvw6PX and
1LtPklIfN6BBzunchpZeu_WnHYk0bPRMr respectively; archive byte SHA256
20a29aa9ffdb47f715fa631a49f2d0690549bc13d3793bae24e571221488b4ce,
d4a45eaf0eda3541a98644fe6c71ff485966bc60b38235380d2e085a99b83a76.
Both glTF byte hashes match pinned binder source_asset_sha256. All
21 binder arrays and prior SLR role payload/review/carrier pins checked.
Read raw glTF index accessors including offsets/strides, compare every
triangle in exact order after primitive vertex offset, not just counts.
81,252 triangles across 29 source primitives match exactly. SK175 25
primitives, 1734 raw index components; SK186 4 primitives, 263 components,
201 in mixed body primitive 0. No welding, topology or source pose change.
Source base-color nearest UV centroid sampling visual diagnostics, depth
sorted triangle projections, not actual alpha-aware render or F05 proof.

## Explicit visual refinement candidates
SK175 Epona:
- source primitive 3 (foot), 1324 boot/stocking faces, garment
  (opaque white fitted footwear, heel, no naked anatomy claim).
- source primitive 20 (shoulder_upper), 1222 blue textile shoulder/fringe
  faces, garment; existing carrier name was not relied on.
- source primitives 22/23/24 (staff_1/3/2), 7145 faces, accessory.
  Same-scale combined geometry forms staff; not instance/contact proof.
- keep other ambiguous metal/trim/eyelash groups unknown.
SK186 Ardeth:
- raw component IDs [77,78,81], 1608 faces; separated blue muscular
  torso and paired upper-arm geometry, positive visual anatomy candidate.
- body-like hands/thighs (82,84,55,65) inspected but withheld: material
  ambiguity. No extrapolation to source head/forearms/pelvis/lower legs.
Both positive selections are review judgments based on source texture
and geometry, not a material-name classifier. No full anatomy guarantee.

| Actor | Old known | Refined candidate known | Added | Unknown |
|---|---:|---:|---:|---:|
| SK175 | 25809 | 35500 | 9691 | 22980 |
| SK186 | 3970 | 5578 | 1608 | 17194 |

All previous positive roles unchanged. All new decisions cover entire
raw-index components. Explicit range coverage and component homogeneity
and independent role mapping checked on actual data. SK175 anatomy count
8725 unchanged, source-open edges 1369. SK186 anatomy 352 -> 1960,
source-open edges 32 -> 258. The source has some separate body pieces,
but selected anatomical surfaces incomplete. Missing/unknown not
negative labels. Neither actor full L2 qualified. The candidate role
counts do not replace previously pinned global orientation receipts.

## Implementation
cc980f56aa990c0dcae221442b1a109f188df01d extends
tools/truth_foundry/native_trs_slr_role_binding_candidate_v1.py
refine_native_slr_component_review_v1.
Externally pinned old carrier/role review, new decision and source asset,
exact raw face component addresses. Explicit new groups, positive-only
(no known role replacement), complete component coverage, no repeated
selection. Preserve historical receipts, produce new review candidates
for existing carrier/SLR owners; no new loss/head or automatic attachment
rebind. Actual local test used equivalent extracted digest/component
semantics and independent replay; full structural and carrier/SLR
owner execution not rerun. Thus these are review candidates, not a new
bound model target. b0d169419c1a3b39a98b9b6c83acb509fd521ce3 regression
tests; 4/4 isolated pytest PASS. Function readback length 4253 FNV64
90e1456712c036e5 matches tested source except local relative import
is resolved by isolated test harness.
Refinement canonical SHA256:
SK175 e071cbcde082687370091278d07dc5ac409c290b6d545a1398bef9f0fa68c881,
SK186 284ef69ca699e4754ea437ef11db5ff18e254d368633775ec3eb9f51be1e35e5.
Candidate carrier/role SHA256:
SK175 168b411c9add9e2afaced133575503c39b59f8f2ec40fa1f4f25d87c3d8a7d53 /
4a961dbb3f9a875534e70e17f1760942c03e205cf03c5b32c9203242f45d42df;
SK186 4f5affafdd8e2cb219e6436e480c92bad3f859cfc5d94ef5651424a7875cb94d /
5f0e6e0b246fb0889fe8ea334120db52313a9a8cc6995151a1191721a451f8cf.
Local artifacts v655_l2_source RESULTS.json byte SHA
fb2a80aea2262cd2c0fdd551b52e71818fbe898200f3d256c55574edbfd822ef;
same-scale visual comparison byte hashes SK175
e30cc2bf08dc510f29d221ad646082053e2707ad370f2c6f6d3c04bad3951514,
SK186 e897b2e7165c70d5041344ba06db8337550df77865f658340d1fd4efb9b3c96b.
Local candidate JSON/NPZ and atlas not uploaded to Drive.
Next: find genuinely complete source underbody actors and replay new
reviews through existing full owners before F05 L2 review/render.
VAL only, no training/teacher, no CI/GPU/merge. No full instance,
pixel visibility, anatomy completion or new physical authority.
