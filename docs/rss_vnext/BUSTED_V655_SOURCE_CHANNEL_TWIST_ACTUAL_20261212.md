# V65.5 — source channels, side-branch twists and role-path extension (2026-12-12)

## Role-path extension
Same immutable orientation rebind global RESULTS byte SHA
1d5fcebf25be60dfc5edee79d96c64c3f66bd7839710433cb04c252373273981.
Existing native_axis_role_path_motion_v1 executed on two additional actors,
no repeated five-actor run. All 21 TRS hashes, role payload/masks and binder/
role digest matched global pins. SK274 folder 1IYwhazWZ2BRWfCmbNmb4itYj3Mnfngk9,
Hitsugaya 1QpV8-YP6HeGAiHbveXmS3y1eB99muNra.
SK274: 18 states, 65 actions, 16 within-clip transitions, 17 observed
role paths, 1 missing, 5 multi-action, 1 unlabelled intermediate.
Hitsugaya: 188 states, 56 actions, 176 transitions, 18 observed paths,
4 multi-action, no unlabelled intermediate. Max telescoping error
3.131191623657e-16. SK274 action 16/node 27 path [16,23] isolated
observed local TRS replacement: 10144 moved vertices (>1e-6),
max chart displacement .013438370883850269, endpoint .003983620269720289;
unaffected shift 0, baseline replay max abs 1.2212453270876722e-15.
Actual front/side atlas opened. Cumulative 7/15 actors in path court;
8 remain. No role inference or twist absence inferred from path search.

## Original source recovery and channel ownership
Exact SOURCE_RESOLUTION.json Drive 1ylbBkZ92hq5w5sy3pY-G5owQUJg-Jlm9
byte SHA 4dd36db865ad59115402fa7f185b3009464e3a7ab0ecefa672ae8e2ca9674715.
Archive names initially absent in short folder listing; larger page found
exact names. Source archive hashes matched resolution, scene.gltf bytes
matched existing binder source_asset_sha256.
Baron SK363 archive 1DCZmfNHXfJzSTJiLwGaKgw4vWENpWVmw:
e1e810e744c001f4189a4779ed1a4ebd4eef1fd68dcf497feaab173b90477461,
gltf f8191f4d53ab5a89760729756921d586996e0dfe3570cbf1bc19f94eb6c63b0a.
Link SK332 archive 12wkAVKmi_p_ueaxHH6B5EakKNfJ3mtX6:
d58323b4dfae53138c1dd1eb0f1c629a2a33a8fcf3531e79a33775f4edbe4349,
gltf e97040ae977b7fcc10ca7bd1874da2aec58ac926b9c3446d634483a8f7dc04cb.
Both are Sketchfab glTF exports, one animation each. Only material
extensions observed, no top-level or node extras carrying controller
metadata; no authored physical joint ranges or solver permissions
qualified. Asset extras report CC-BY-4.0; rights admission unchanged.
SK274 original archive located but 91.9MB not fetched in this step.
Legacy archive entries null in this resolution, not evidence of absence.

New source_channel_ownership_v1 uses existing native_palette_graph_v8
to rederive exact pinned graph from original glTF forest. Direct source
palette TRS channels map to their own native local. A skipped ancestor
maps to each local whose recorded skipped path contains it, not to
all descendants' locals. Unmapped kind/outside projection explicitly
retained; no negative labels, no physical control inference.
Baron 178/178 DIRECT_PALETTE_LOCAL. Link 213 direct + 4 folded:
source node 62 -> native action 56; 85 -> 61; 88 -> 62; 91 -> 11.
These are rotation channels on nonpalette ancestors. This establishes
address provenance, not a new exact arbitrary-pose TRS decomposition
or source control coupling. No importer or solver replacement.

## Actual source-named forearm twist side branches
Baron source nodes 45,69,46,70 map to native actions 36,38,40,42.
ForeTwist branches from UpperArm parallel to Forearm; ForeTwist1
descends from ForeTwist, NOT on anatomical elbow-wrist path.
Each has source T/R/S channels and 202 rotation keys. Independently
read original float32 glTF accessor bytes with offsets/strides;
LINEAR quaternion slerp at 17 clip states. Max source-vs-binder
rotation angular error 1.8269216829395343e-14 degrees (68 comparisons).
For each twist node replace only local R with its largest observed
consecutive rotation sample, preserve T/S and all other locals.
Full native FK and indexed CSR LBS; actual front/side atlas opened.
| Action/node | Source name | Observed delta degrees | Moved vertices | Max chart displacement |
|---|---|---:|---:|---:|
| 36/45 | Bip001_L_ForeTwist_035 | .6645453 | 622 | .0020498172 |
| 38/69 | Bip001_R_ForeTwist_058 | 2.8397392 | 624 | .0097681249 |
| 40/46 | Bip001_L_ForeTwist1_036 | .4972612 | 479 | .0009637703 |
| 42/70 | Bip001_R_ForeTwist1_059 | .2850249 | 479 | .0005475084 |
All positive anatomical role world transforms unchanged exactly;
outside descendant skin support shift exactly zero. Vertex counts
overlap; do not sum as unique. Source name + authored rotation + actual
skin response establishes source-named twist behavior, not control
law, independent actuation, physical DOF/limits, or inferred target.
Hybrid trial is not an authored standalone control. Anatomy-only
landmark supervision cannot identify this deformation; native graph/TRS
and MIRA replay must remain intact. Side branches must be examined
rather than assuming twist always lies on semantic role paths.

## Implementation and verification
316b472e9d8c51cfa06059e24ac688bb988a3f08 adds
tools/truth_foundry/native_source_channel_ownership_v1.py.
4a9b2c961fdc8a9bf62c001586c21a2021c22168 adds tests.
Readback blobs e376407c0d3fd080c6d84b4fbf20eddeea6f890a and
16d98bd41522e7b3e4f8bf9a37c2b48f928e26c1 match tested local source;
existing palette projection blob c481518b0d7dd10e7ce57ad10c98499fef688204
verified. Local isolated pytest 3/3 pass; folded fanout, explicit unmapped
kind, outside projection, tampered source/graph, duplicate channel.
No whole repo CI, no model F/B; skip ci conserves quota.
Local artifact byte SHA256:
RESULTS.json d7a53244a0c5a9582af16dddc4702b5ee81547145f2d0f8b7b9e52c18412661d
SOURCE_ACTUAL.json a27b39a204738e1497a115fe54ad58b893f522543c790b6a88efefe5d3e9273a
CHANNEL_OWNERSHIP.json a5c44b0dc5eaa8b156d30e3f6912307a207c88ab47b4aed275e65a847ceaa1ec
SK274 atlas 7117e473945f4fcfbb5849f3e5f72c7289ff56c754ce2037e573c2f8f3668a24
Baron atlas 5a84c456686c62bdd49766de30d6a2017c9cd8e8e5e4173bc603da0754becf5c.
Local artifacts not claimed uploaded to Drive.

Next: directed host-only control response and coupled phase-specific
relation, then remaining source coverage/metadata and A exit assessment.
Do not elevate observed source channels into a controller law. Physical
DOF/limits, L2, generated runtime and admission remain HOLD. No notebook
needed for this CPU step.
