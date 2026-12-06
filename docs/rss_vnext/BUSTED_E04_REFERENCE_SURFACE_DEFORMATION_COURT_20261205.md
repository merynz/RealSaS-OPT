# E04 native reference deformation court

## Metric
For a source triangle with edge vectors e,g, form orthonormal intrinsic coordinates: l=||e||, projection p=e·g/l, height h=||e×g||/l. For corresponding posed edges E,G, F=[E/l,(G-p E/l)/h]. Its two singular values are intrinsic principal stretch, product is area ratio. Invariant under independent proper rigid source/posed transformations, and simultaneous uniform scaling. Source orientation/normal flip is not an intrinsic inversion test in 3D. Exclude source triangles with ||e×g|| <= 1e-8 max edge length squared, report source area coverage. Weight by source, not posed, area. Record source face counts, q01/q99 and fractions below .5 / above 2 / near rank loss below 1e-4. These thresholds are measurement bins only, not universal acceptance criteria.

## Actual diagnostic
Eight archived rig graphs, 16 synthetic local rotation-only FK+LBS probes each (8 at ±15°, 8 at ±30°); native numeric pivots and weights, hypothetical bind-relative world action, no legal source DOF. Pieta seven archived same-index posed snapshots, manifest numeric file SHA verified, not new independent rig replay. Son Goku rig HOLD. No new A19 mapping.
|Actor|Measured source area %|Max compressed area %|Max stretched area %|
|---|---:|---:|---:|
|Animated Warrior|81.5497|2.8705|.7391|
|Arcee|100|.1472|.0769|
|Dark Priest|100|4.1249|2.7212|
|Faputa|99.1240|2.0566|2.5760|
|Kirito|100|1.4524|.5977|
|Panda King|100|1.1773|.4697|
|Sakuyamon|100|2.5029|5.6932|
|Zephys Sentinel|100|4.3888|2.8789|
|Pieta archived poses|100|2.1361|5.5913|

Max fractions across probes, not same pose necessarily. No near-rank-loss on measured support; rigid control max singular-value error 4.665e-11. Pieta actual snapshot q99 max stretch reaches 3.9421, demonstrates rejecting all faces/actors over stretch 2 is not justified. Data does not establish authored motion quality or valid canonical reference. No raw arrays committed.

## Factory
Existing F07 geometry candidate emits report and exact metric input identity (source witness, reference xyz, pose program, metric version). F16 expanded V8 bind remeasures and requires registry review with explicit actor and all supplied component limits plus independent review/policy/evidence SHA; material receipt pins review. Does not label source component IDs as semantic instances. Unmeasurable components hold this expanded profile; legacy and independent A/B paths unchanged. This is a narrow local stretch check, not collision, self-intersection, source DOF or acceptable visual appearance. Family/pose policy calibration with reviewed real data remains open.