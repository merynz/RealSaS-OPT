# V65.5 — VRoid shared source rows and GLB address snapshot (2026-12-12)

## Actual blocker
Two opaque underbody candidates from prior L2 source review, exact
source/manifest pins unchanged. Both VRM0/GLB have 74 primitives
across 3 source mesh nodes. Within each node all attributes and
morph target accessor addresses agree across material primitives.
Original F00 allocates the complete POSITION accessor per primitive
even when identical; this exceeds the existing 262144 vertex budget
and loses shared native index incidence. Do not raise budget, weld by
XYZ or discard unreferenced copies after a lossy import.

| Model | Legacy allocated rows | Exact shared rows | Faces | Source domains |
|---|---:|---:|---:|---:|
| 4522828981943316565 | 455470 | 17283 | 24888 | 3 |
| 7420377494869812317 | 456190 | 17373 | 24852 | 3 |

Exact byte SHA256 respectively
9763434de205e4303bad23b514403d7355c2d1056f344d898527aa7170c19cc4,
aa9c73a9f087e48c8d28f27bec905f057880eeb9bc8bd0fe012f832417019a2b.
Source manifest byte SHA256
5f85a9d18af9d61fee20abd43845ce3cd1b8d44bb2efa80bdbf3bdd23f07e1b5.
Independent local GLB accessor/FK/LBS court: exact source face
order, all 49740 face rows, all posed corner XYZ and UV preserved
between duplicated primitive and shared native source-domain layouts
(max absolute error 0 for both). No vertex unused in shared layout.
Max skin simplex error 7.078051567077637e-8, maximum actual source
default LBS vs node-transformed bind vertices 1.1075342788828361e-7.
All three source skins in each model have identical inverse bind
matrices and palette order. 111 palette entries. Not an independent
Blender join, complete F00 reader or F07 binder execution.
Existing proposed 10882-face anatomical selection per model has
zero shared vertex index between selected/excluded geometry. This
is source separation only, not proof of physical removal, full L2,
pixel validity or semantic role. No new visual rendering in this step;
previous six-view candidate geometry atlas still applicable.

## Existing owner implementation
0a39bbe6a756211e33c76c2047f85e448a83eb7b adds
tools/truth_foundry/native_source_shared_rows_v1.py:
claim_shared_source_rows_v1 claims exact (source node, POSITION)
domain. All attribute and morph target addresses, mesh, skin and
count must match before reusing. Different nodes or POSITION
addresses remain different. Conflicts HOLD. No spatial welding.
42a8541d997d5d55c2cf5c3c955e05f074419d67 adds 5 regressions.
50474581d9e51c202debb57d90d085cefe9e91d8 extends existing
read_native_source_scene_v8 with preserve_shared_accessor_rows=False
(default legacy unchanged). Only explicit all-skinned raw profile;
combined other experimental profiles held. Allocate bind/CSR rows
once per exact domain; all faces, face_owner, UV/corner rows and
per-primitive material/gauge records retained in source order.
Require complete referenced row coverage. Identity
shared_accessor_row_policy=EXACT_SAME_NODE_ATTRIBUTE_AND_MORPH_ACCESSORS_V1.
Existing source teacher preparation explicitly HOLD on this profile
until downstream address and witness validation. No production release.

d7de6cc41b0b4a31fb194e09586811de45bcbd46 extends helper with
externalize_embedded_glb_buffer_v1: exactly one embedded BIN, legal
zero padding only, bounded original bufferViews, immutable original
doc, only add one derived buffer URI. All embedded images remain
same bufferView/bytes. 18b24364f1a12f47aaaaa761448304476dcc6286
extends existing tag_scene with explicit shared_accessor_rows flag.
Reuse identical FLOAT row-tag accessor and exact range across
source primitives, preserve strict overlap HOLD by default.
bb63a6a9a29e9cbc6d18e543e5a913839d7a71e2 extends existing
pinned_native_source_address_snapshot_v8 for explicit shared GLB
profile. Original source byte pin retained; source not modified.
Derived embedded bin included in snapshot byte budget, collisions
HOLD. Strict Blender worker and audit_rows bijection unchanged.
66904f9b9a0e908cef9ea498339444d20eb6e15e adds four regressions.

## Local actual tag snapshot court
Both exact GLB documents externalized, all 148 primitive row tag
accessor ranges checked against shared native address allocation.
Three added tag accessors per model, 69132 and 69492 row buffer
bytes. Remove derived URI and tags: original document equals
original JSON exactly. Embedded bytes unchanged except legal BIN
padding excluded. Actual source files remain unchanged.
Model 452...:
control 02a81fd36c6ddc0e5d4927c49ce92b3c99ae385a5db944995cc7e7765f70f1f5
tagged 5004bce4b52d7624e1db2a47a810561d9f9f9dfe3032c34bb62cb971bf98c7c2
embedded 3e24418ec46506d9ef8f3260a7c5ea4ab4c412f5f2a1a9193598e88cc5691000
rows 4266fc58f73105177e165825f70a1b55d08cadbac362a5af3a6ef8a2861efa1c.
Model 742...:
control e80c3f097cbd9daa400ab04f257c5df0aef48bff3605a57608539c4c8c48c6fe
tagged 67089c1ea50206f7cc44fed654acd42d8a1c72abc91b88a14077ba1c9f33b730
embedded 1d99c6b313fbc02c75f6f17c84043d7ca936c9eb7a482114db913be34a3b0568
rows ebd654f15a36b560e968371776542b7d135f7f3cb23c1bdbba809b7f40fa487e.
These are local diagnostic copies, not actual importer outputs.

Local 9/9 isolated pytest PASS (helper exact source; tag function
body locally extracted with relative import resolved). Readback
helper blob e1b23b52fddff6366d6313aba53de7a804491262 matches local.
Tag function readback length 3289 FNV64 ab4100f613aea240 (local
import relocated); source owner blob 9e5145d10f58f00ce29fb6e3a16d91abbde8b8e6.
Full F00 source module import and full repo CI not run. No Blender
4.0.2 or bpy installed in local environment, no network repo clone.
Actual local RESULTS.json byte SHA
7db0a746f26f256738f964485cd951365086df4cb947baae7fbc84c62486ecb7,
SNAPSHOT_RESULTS.json byte SHA
a0776dda31e323b86577921a5ffebae37091dc0f00c5cc3a22c2ee10270de592.

## Next targeted CPU notebook
BUSTED_V655_VROID_SHARED_F00_F02_CPU.ipynb prepared locally,
pinned execution commit 66904f9b9a0e908cef9ea498339444d20eb6e15e,
exact Drive root MyDrive/BUSTED_VROID_AI_TRAINING_SOURCE_v1,
only two known manifest rows/source hashes. Runs exact repository
new tests, F00 reader, actual Blender 4.0.2 control and tagged import
plus independent world worker, existing strict default source world
join. Reuse existing Blender binary or attempt official verified
release download, explicit HOLD if unavailable. No old cohort runs.
Writes fresh MyDrive/BUSTED_V655_VROID_SHARED_F00_F02_COURT/<run>
STATUS/RESULTS and per-actor evidence. Notebook syntax/schema
validated locally, not executed. If F02 row bijection fails due
importer material split, diagnose actual tagged ID multiplicities,
do not silently weaken existing audit or use XYZ matching.
Only after actual evidence proceed to F07, independent F04 membership
and F05 L2 render. Rights and family admission NOT_EVALUATED;
diagnostic VAL, no CI/GPU/merge/teacher/training.
