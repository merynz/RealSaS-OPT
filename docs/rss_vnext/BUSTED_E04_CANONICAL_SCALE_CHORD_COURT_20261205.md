# E04: scale chord structural evidence — 2026-12-05

Eight source numeric pivot graphs (same ten-actor cohort; Pieta and Son Goku HOLD for independent world pivots/rig replay). All eight packet SHA256 values verified against archived reports. Synthetic probes: 64 deterministic rotation-only FK samples per graph, random local axes and angles in [-30°,30°], fixed offsets. Source numeric coordinates used; no source legal DOF, A19 map or actual animation inferred. Ancestor pairs up to four edges, separate same-parent sibling pairs; max chord deviation normalized by original path length, siblings by original chord. Exclude zero/near-zero endpoints for ancestor chords. Results:
| Actor | Single nonzero offset count | Multiple offset count | Multi >1% | Sibling count | Max multi drift |
|---|---:|---:|---:|---:|---:|
| Animated Warrior |29|59|59|26|25.79%|
| Arcee |99|236|235|88|31.30%|
| Dark Priest |126|345|339|52|25.28%|
| Faputa |119|292|279|232|29.51%|
| Kirito |82|236|230|136|29.07%|
| Panda King |74|195|193|53|24.56%|
| Sakuyamon |86|197|189|56|34.70%|
| Zephys Sentinel |55|144|144|35|24.20%|

All tested single-offset and sibling chords below 1%; near-zero chord division can amplify floating-point error (Kirito max single-offset 0.1605%, not asserted exact numerical invariance). Single-edge absolute drift normalized by maximum edge <= 6.61e-16. No claim that every multi-offset path is unstable under *authored* constraints.

A source chord is signed sum of local translation offsets transformed by their parent linear world maps. Under fixed local translations/uniform scales and arbitrary proper local rotations, all nonzero offsets in a single parent frame imply constant chord norm. Multiple moving parent frames generally do not. Nonuniform/reflected/singular local frame disallows this sufficient proof. Actual authoring may lock independent frames, so a separate independently reviewed reference chord can remain usable at one declared reference state. No motion invariance inferred from that review. Source lengths and actor scale stay fixed for the reference transformation. No path-length replacement of reference chord: that would alter semantic scale calibration. Review mode, per-edge evidence SHA and structural result pinned into existing F01/F07 program. Expanded V8 source candidate admission requires this review; legacy candidate path unchanged. Actual selected A19 mappings and evidence for real actors remain missing. The new structural proof assumes fixed offsets and scales, not source-authored legal motion.