# Factory10 V3.3 — source graph and bind equivalence
Date 2026-12-07. Candidate mathematics only. No admission, no renderer rerun, no model ABI or source mutation.

## Actual source graph candidate
Read original glTF archives c6df8d472552a9c9079c22b223cc1a631c0b7904b31d730d30256381e28fce48 (Arcee), c81b713e877e6756c4bbb27f7eec43e692a176d45dbfffce5ca3e529b579b87c (Bombshell); compare default indexed positions against V3.1 Blender exports. Re-read native_source_scene_v8.py, native_source_gauge_v8.py and native_factory_actor_v1.py actual owner contracts at parent SHA. Preserve raw weight values, not a renormalization. Exact source row mapping and complete original scene arrays retained in local diagnostic NPZ. All source vertices including separate equipment used in replay; body rows identified separately. No guessed SLR or scene authority.

First candidate positive-weight closure + provisional anatomical landmarks + all ancestors: Arcee 77 scene nodes/71 palette, Bombshell 65/59. Opened Arcee graph overlay against actual V3.1 front RGB. Rejected treating zero weight outside closure as sufficient reason to exclude: unweighted hand/foot/equipment sockets can be legitimate controls. The graph overlay is a first diagnostic, not a reviewed control classification.

Second (preferred diagnostic) minimum incompatibility isolation: Arcee 92 scene nodes, 86/91 palette, all 68 positive-weight palette joints and all 11,543 vertices, all original faces/UVs retained. Only palette 71,72,73,74,89 (glow/path/smoke) omitted from rigid candidate; all original source arrays remain. No retained palette descendant under omitted nodes. Bombshell 86 scene nodes, 80/86 palette, all 55 positive joints, all 15,020 source vertices; six reflected unweighted terminal palette rows 56,60,64,68,72,85 isolated. Their role as control/end nodes not denied; no source deletion.

Fixed positive scalar source gauge (same for all samples):
| Measurement | Arcee | Bombshell |
|---|---:|---:|
| source local/world max similarity Gram |1.11e-15|1.272e-6|
| inverse-bind source similarity Gram |6.825e-7|4.015e-5|
| common bind input ratio error |1.849e-7|1.004e-5|
| normalized default pose Gram |1.776e-15|1.272e-6|
| normalized bind Gram |8.771e-7|6.023e-5|
| default action matrix algebra residual |3.331e-16|2.776e-17|
| FP32 bind cast abs max |2.980e-8|1.862e-9|
| default FP32 LBS max L2 (source units) |4.113e-8|2.047e-9|
| ordered independent Blender default XYZ max L2 |3.941e-7|2.437e-8|

Arcee satisfies the measured numerical thresholds of existing scalar gauge on this candidate domain, Bombshell does not. This is local algebra reproducing the owner equations and comparisons, not execution of the complete current owner or a source qualification.

## Across authored motion, exact equivalence does not imply rigid eligibility
All 26 Arcee and 31 Bombshell clips; five quantile time samples per clip; LINEAR TRS and shortest-arc quaternion interpolation, STEP supported, retained closure channels only. Outside-closure animation cannot influence retained glTF FK paths, but non-glTF/control semantics still require review. Same fixed gauge, no per-state refitting. No independent Blender animation replay, not full continuous-time validation.
Arcee: 130 samples, 97 pose-frame rigid within 1e-5, 17/26 clips have all five sampled poses rigid; max pose Gram 2.75972 (transform01), max LBS equivalence 5.714e-8.
Bombshell: 155 samples, 114 pose-frame rigid within 1e-5, 20/31 clips all five sampled poses rigid; max pose Gram 0.999936 (walk01), max LBS equivalence 2.072e-9. Bind gate still failed. Some transformation/show/walk/skill motions have animated scales: not rigid OBS/DOF truth. Rigid pose sample result is necessary but not sufficient for F10. Keep valid affine source states for potential qualified geometry/deformation evidence; do not pass them as rigid or blanket accept a clip by five samples.

## Bombshell supported inverse-bind anisotropy: exact per-influence equivalence candidate
After minimum graph isolation, only node77 bind Gram >1e-5. All its 428 influenced vertices have one CSR entry with coefficient exactly 1. Let B be normalized inverse-bind inverse, and B' a proper rigid frame using its polar rotation and identical translation. Change this joint's inverse bind I'=inv(B') AND for its exclusively supported vertices X'=B'I X. For each positive influence require I'_j X'_v = I_j X_v in homogeneous coordinates. All other vertices/inverse binds unchanged. This is NOT rounding a matrix and keeping its original point, and is not generic for shared weights. For any W(q), multiplying the equality preserves that influence's exact contribution; therefore all indexed LBS replay in FP64 is invariant for arbitrary worlds, even affine worlds. Original native addresses and raw arrays unchanged, but derived bind-space coordinates are different; explicit provenance, physical bind geometry/appearance and typed owner review required.

Actual test: node77 428 exclusive vertices; normalized max bind Gram 6.02260e-5 -> 7.05895e-7 across candidate palette; max all positive-influence local point residual FP64 1.39862e-17, FP32 1.85982e-9 source units; default indexed replay difference 1.85982e-9, max bind point displacement 2.54689e-7 (3.58999e-6 of full bind bbox diagonal). No source data modified. This does not prove correct DOF semantics, bind-pose appearance, topology incidence after change, or acceptance by current common-gauge owner. No need to change tolerances or drop 428 vertices. Candidate can be further verified; not an accepted repair.

## Exact owner blockers (not data quality verdict)
1. native_source_scene_v8.py _review_actor_mesh_scope_v8 rejects exclusions of skinned or hosted geometry (ACTOR_SCOPE_EXCLUDED_HOSTED_OR_ANCESTOR_HOLD). Arcee/Bombshell reviewed-looking body-only image hypotheses exclude skinned separate equipment. Cannot submit these as accepted full actor scope. Need explicit source configuration/assembly semantics, not bypass.
2. _prepare_native_source_payload_v8 requires axis_nodes set exactly equals raw palette, and source gauge validates ALL scene local/world matrices and all bind rows. A mathematically equivalent scoped candidate is not a current admissible raw source. Preserve original graph/controls and review distinct physical representation; no fake registry and no deleting useful zero-weight nodes.
3. Bombshell per-influence reparameterization falls outside current single common scalar/source gauge. Requires approved native representation and owner replay of same indexed addresses; do not call canonical source bind identical to original.
4. F05/F06 normal/alpha, F04 physical layers, F00 rights/family, actual teacher and trainer still outstanding. Ten-actor visual-first exit not met. No new model code, source deletion, CI manual trigger, freeze or merge. Two positive RGB bank candidates, zero F16.

## Production rule refinement
Keep native control graph distinct from deforming palette, with explicit source identity and required causal/attachment closure. Zero support alone never authorizes exclusion. A coordinate change must preserve every positive weighted local point (or all exact skin actions), all relevant source semantics and independent replay; source-authored affine motions are not rigid labels. Different actors can require different representations but common model contract cannot be silently changed. This pilot justifies a focused review of existing source-scope/palette owner extension rather than relaxing numerical tolerances.
