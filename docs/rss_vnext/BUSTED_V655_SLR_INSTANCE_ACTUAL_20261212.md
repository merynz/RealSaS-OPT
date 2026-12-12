# V65.5 — actual equipment SLR instance supervision and gradient probe (2026-12-12)

## Actual source review
SK363 Baron and SK332 Link, prior VAL structural receipts unchanged.
Exact rebind actor Drive folders 1aFN9qo-Jr8CnicJe9O3mBXm0TzxRAXBb
and 1djSsfcbTFSXruOFH1Tr465BmvF21y6aa. Fetch binder, TRS arrays,
structural receipt, prior role arrays, role and carrier reviews.
Both independently pinned binder and structural identity digests
match prior court; all 42 binder arrays and all 8 role arrays
match their receipts. Prior role and carrier review digests agree
with prior role receipt (not a new independent full role replay).
Actual original archives SHA256
SK363 e1e810e744c001f4189a4779ed1a4ebd4eef1fd68dcf497feaab173b90477461,
SK332 d58323b4dfae53138c1dd1eb0f1c629a2a33a8fcf3531e79a33775f4edbe4349.
glTF source asset hash exact to binder. Independent index accessor
decode: all 57,778 source triangles in 9 primitive ranges equal
native faces exactly, owner rows exact. Both full actor face/vertex
domains identity ordered. Visual projection atlases at retained states
0 and 9 inspected. Explicit new instance review for pole weapon,
sword, shield; do not turn all carrier groups or role IDs into instances.
Host, face armor, eyes and scabbard left unknown. 18 retained states
per actor examined via proper rigid least-squares fit (Kabsch) of
each selected surface against state 0. No new FK or authored pose
court repeated; uses retained posed_xyz. No physical release claim.

| Actor / instance | Face range | Faces | Vertices | Skin action | Min max weight | Max rigid residual | Max displacement |
|---|---|---:|---:|---:|---:|---:|---:|
| SK363 pole weapon | [29730,35342) | 5612 | 3181 | 64 | 1 | .00024256181526384878 | .03391355534741407 |
| SK332 sword | [17020,18506) | 1486 | 943 | 68 | 1 | .000003674143588222479 | .4290195248594768 |
| SK332 shield | [18506,20716) | 2210 | 1278 | 56 | 1 | .0000015115519006064176 | .1613840634706425 |

Residual/displacement in existing actor chart units. Each selected
group shares zero native vertex indices with the complement and
all selected posed triangles have positive area. Rigid skin support
does not prove legal motion, exact rigidity or attachment/release.
No inferred negative between equipment and unknown body. Explicit
instance ranges visually reviewed; sparse face pairs sampled on
that reviewed partition by deterministic area-stratified 32 face
representatives per group in source address order, pairing halves,
and reversed cross-group pairs for Link. No pair explosion.
Baron 16 positive, no negative; Link 32 positive, 32 negative.
9308 known instance faces, 48470 unknown, 80 pair observations.
Review canonical hashes 00be2d865586d7e1c05d901e9da4983f79880bc30b7695694f41a08a41dd2108
and 20c54d91767d93fb0725fea45da093845962a551b2ff1281d8329f32d72a9475.
Exact machine-readable reviews persisted in
docs/rss_vnext/evidence/v655_slr_instance/{SK363,SK332}_INSTANCE_REVIEW.json
(commits 560ec6c14a0519d4589de60ecceef0b2471ae25b and
cdd8dc4099000a3f27fc44c6285e9e0150d4be1d; JSON readback exact).
Atlas is projected geometry, not independently rendered reveal.

## Existing owner changes
a18b7a5ed17182b52678cddfa732d70ecf6728cd adds independent
prepare/verify_native_slr_instance_binding_candidate_v1 to
tools/truth_foundry/native_trs_slr_role_binding_candidate_v1.py.
Requires previously replayed structural owner; pin actual actor
native face address map, exact binder/source/structural/witness
lineage, review and source face digest, explicit disjoint group
ranges and sorted unique reviewed pairs. Compact native transport,
unknown stays -1, pair support only. No role/skin/component
inference. No physical release/contact/control or admission.
Actual isolated replay using pinned structural receipts and full
face domains (not full structural owner rerun) reproduces all labels
and pairs; 12/12 rehashed adverse mutations rejected. Binding pins
SK363 c82542e5a473ea5ffad691addd71aca35177df29f20e109230abecff85735cd0,
SK332 26f3052a16a2ed63b2e12456e1650615157510a78601d69d0d53fb50ccbcd3d7.

47ca7577c4a08629135ab0facce66fd6efa57953 adds
native_material_slr_instance_candidate_loss_v1 to existing
models/rss_vnext/material_slr_v1.py. Shared exact existing
balanced BCE reviewed pair risk, no new head or objective weight.
Only unique reviewed endpoints enter head; remap pair rows and
preserve existing production risk formula. Empty explicit pairs
supply no loss. 2273be4bb587a23464f5f3e7caeb10a6d698f502 binds
optional slr_instance_binding_evidence in existing
native_material_trs_diagnostic_objective_v1, E2 only, independent
of role evidence, with existing slr_instance weight. No training
registry minting; no E3 enabling. Existing absent path unchanged
by design; full model objective not yet exercised.
ef5f2779c6fc65f2d75ef41c41ca922cf3482790 adds compact mapping,
unknown/scope/overlap/duplicate and loss-gradient regression.
4/4 isolated pytest PASS (extracted function/class bodies and
digest semantics, not full repository import). Exact readback
binding 5043 chars FNV64 dd4a17be6eccaa52; risk 1379 chars
FNV64 5521e12b5c342ac5.

## Isolated actual-geometry head gradient court
Torch CPU, seed 42, width 12, deterministic features [x,sin x,
cos x,x^2] as diagnostic surface_h, not TESSA encoded latent.
Actual source reference XYZ and exact retained face pairs.
| Actor | Sparse loss | Full face loss | Pair endpoint faces | Supported vertices |
|---|---:|---:|---:|---:|
| SK363 | .07001757621765137 | .07001757621765137 | 32 | 95 |
| SK332 | 1.2740484476089478 | 1.2740484476089478 | 64 | 175 |
Exact zero direct XYZ/feature gradient outside sampled vertex
support, finite nonzero instance-head gradient, no direct role
or mechanical projection gradient from pair loss alone.
Separate mechanical_context squared-norm probe produces nonzero
instance/role/projection gradients (.038829/.008953/.066659 and
.034656/.011520/.073371). This is the actual head's isolated
context function, NOT full AXIS/MIRA forward/backward, learned
instance accuracy or E3 performance. No optimizer step.
Remaining: broader instance evidence for useful deformable parts
and controlled E2 versus E3 real model ablation with native heldout
poses and predicted context only. Do not make this a prerequisite
for starting generated geometry court; full F/B belongs to G.
C visual geometry done candidate on VRoid, independent instance
binding candidate implemented on two equipment actors.
Proceed D generated IRIS/H/TESSA path and E native runtime; retain
open physical release, source rights, independent pixel/normal/camera,
full model F/B, registry and training. No CI/GPU/merge/admission.

Local v655_instance RESULTS.json byte SHA
d9b080da902f57ef766ce130a7851a3cb960438854685146981a2f78dc586e4a,
BINDING_RESULTS.json 47432c56f06520a1f4524be406b997aea529c3f79e13c5ff6a7867300f113b6a,
GRADIENT_RESULTS.json be542272135a5cf71af1ac2f64629e2f2d329ec25a3425f7ca933a5ba9185b4e.
Atlas SHA256 SK363 14e356358c6398d214ab58249e5c3e5c5475ab634b34a700496a8322f6085671,
SK332 9b8f5632523d0395de4d309de002e3bd3519457ffe4d8a42fe1fa91b1717a9e6.
Local artifacts not uploaded to Drive.
