# V65.5 — reviewed display orientation decisions and native rebind (2026-12-11)

The actual 15/15 comparison court is completed at e12d334; 899 states,
306604 scoped faces, max FK equivariance 7.105427357601002e-15.
This turn reopened the retained textured reference atlas of every actor
and compared it with the previously reviewed paired geometric atlases.
The old textured 180-degree panel corresponds to the front; in the
comparison preview panel 0, forward +Z looks from -Z, and exposes the
same front features. Do NOT infer the sign from the old azimuth labels.

Explicit per-actor candidate display orientation decisions:
- 48bf215c0588fbe9a34b: visor and halberd; retain soles and torso lean.
- SK151: carved pumpkin face; alternatives nearly identical.
- SK175: face/chest armor, remove spurious chart lean, keep asymmetric pose.
- SK186: chest armor/shield/sword, retain natural stance.
- SK204: face/chest versus dorsal tendrils; floating presentation gauge.
- SK240: visor/chest/scabbard, preserve staggered bent stance.
- SK274: snout/teeth/ventral chest; retain bent neck/tail.
- SK290: pumpkin face/shield/scythe, remove chart-induced pitch; scene
  shadow excluded from actor, not physical ground evidence.
- SK332: face/tunic/shield; retain crouch.
- SK363: chest armor/front cloth/axe; retain stance, no head role inference.
- SK365: face/chest versus dorsal wings; floating presentation gauge.
- U1027: face/bow vs rear quiver; retain archery stance.
- legacy__astronaut: visor/belt buckle vs rear port, preserve T-pose.
- legacy__hashibira_inosuke: boar eyes/snout/chest; preserve authored crouch.
- legacy__hitsugaya: eyes/front robe vs rear scabbard; retain authored pose.

For these specific reviewed actors choose the declared-source Y-up
alternative and the reviewed front observer at comparison panel zero,
rather than forcing anatomical pelvis/chest chord to vertical. This is a
common presentation/learning gauge decision with actor-specific review,
not evidence of physical gravity or a general rule for future actors.
No pose change, no contact inference; no automatic source-up authority.
Exact source-space front = negative third column of reviewed source-up
basis, replayed from exact old binder and diagnostic Q. Front sign and up
decision fixed before notebook runs, never selected from angle threshold.

Decision inventory V655_GLOBAL_ORIENTATION_DECISIONS.json byte SHA256
3b7a30991161c58d3f967b4afb8a850315a082b4ccb87b55d4ded9ba0b3c864a.
Every row pins actual diagnostic row, both atlas hashes, old binder and
selected reference. Candidate-only, no production orientation admission.

Implementation 65e096b02a037e9046a542dea5762e43899e2112 updates
tools/truth_foundry/native_axis_positive_role_candidate_v1.py:
explicit orientation ancestry branch replays the original A19 calibration
receipt rather than treating the new display frame as anatomical evidence.
Exact old/new source identity, selected state, immutable array hashes,
review digest and Q checked. No changes to role mask or FRAME/DOF targets.
97bd43e4d82c44593e8a50c1466ddd391986c68e adds positive and tampering
regressions. New tests not executed locally.

CPU notebook BUSTED_V655_GLOBAL_ORIENTATION_REBIND_CPU.ipynb SHA256
39c2047112bc777767197c7e1c7b7ef971eb52d36d36293fd13dccf386bbf2d8.
Pins commit 97bd43e4. Exact paths for prior structural, orientation,
AXIS role, appearance and SLR candidate runs. Prior result bytes:
orientation df8a2232a4373322bd8c1c7586df1f294b44a6c95ad3adf47e3ebdc29122fe93;
appearance 3b631c38b21d095234dd8804c75355e8b810b0e3ae67e1bd4b70200838e1a1e0;
AXIS c5f143468a895972aed506bf8f57416eb3ff208ecdfcd9b1d5acb908b7002d00;
SLR ba889fc3cd6ddd56dc9a2c025c0ade4f92e17c4c745d5fde29c0d16a9e72b2fb.
Uses existing global migration owner and exact original source evaluator
pins. Rebuilds six structural channels, AXIS role, appearance and SLR
role on new binder; asserts invariant native skin/bind/graph targets,
original AXIS role and frame-mask arrays, appearance array hashes and
SLR role/instance arrays. Carrier review transported only on immutable
source face addresses, preserves original visual decisions and lineage.
F04 membership candidate replayed but reveal/render not recomputed.
New actor-only candidate camera bank, no new observation teacher.
Outputs per-actor new binder/NPZ and binding receipts, lineage.
Prior source data never overwritten. Status requires 15/15, 899 states,
306604 faces, 281 roles, 67687 SLR faces, 706284 base and 213528 diffuse
samples. Syntax/nbformat checked; real execution pending.
Output MyDrive/BUSTED_V655_GLOBAL_ORIENTATION_REBIND_COURT/<run>.

Pending: camera RGB/normal observations and IRIS grid, F04 geometric
reveal, anatomical FRAME/DOF, attachment/constraint evidence. No
training, optimizer, model execution, rights or teacher admission.
Do not run the old comparison again. Complete remaining channels before
native capacity and mini training.
