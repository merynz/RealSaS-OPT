# RSS.vNext — engineering research notebook / diagnostic index
2026-12-12 | architecture reference fe83618883a8d527b71e3576624763fa8a621f72
Owner purpose: a technical reference to consult when actual training or product behavior fails; not a competing architecture, a new admission gate or a reason to delay training. Broad humanoid with variable auxiliary anatomy, garment, hair, accessory and attachment; no fixed deform graph or global mandatory A-pose, no cross-actor material correspondence (M*). "COMAR" was a joke, not a rename. All source pins and access limitations are stated in individual notes. Later main changes require re-checking the actual owner and ABI.

## 12 research documents
| Domain | Document | Section IDs |
|---|---|---|
| Architecture baseline | [Architecture-first review](RSS_VNEXT_ARCHITECTURE_FIRST_REVIEW_20261212.md) | architecture, F00–F16, learning and execution |
| Overall failure map | [Failure-driven notebook](RSS_VNEXT_FAILURE_DRIVEN_LITERATURE_NOTEBOOK_20261212.md) | R01–R10 |
| Chain, part, skin, AUX | [Chain/part/skin](RSS_VNEXT_CHAIN_PART_SKIN_RESEARCH_20261212.md) | part hierarchy, geodesic, skin and coverage |
| Latent learnability | [Latent learnability](RSS_VNEXT_LATENT_LEARNABILITY_RESEARCH_20261212.md) | L01–L08 |
| Structure distribution | [Structure distribution](RSS_VNEXT_STRUCTURE_DISTRIBUTION_RESEARCH_20261212.md) | S00–S06 |
| IRIS and priors | [Observation priors](RSS_VNEXT_OBSERVATION_PRIOR_RESEARCH_20261212.md) | O01–O06 |
| Topology | [Native topology](RSS_VNEXT_NATIVE_TOPOLOGY_RESEARCH_20261212.md) | T01–T07 |
| Mechanics and motion | [Mechanics/motion](RSS_VNEXT_MECHANICS_MOTION_RESEARCH_20261212.md) | M01–M06 |
| Training/data | [Training/data efficiency](RSS_VNEXT_TRAINING_DATA_EFFICIENCY_RESEARCH_20261212.md) | E01–E07 |
| Compute/memory | [Compute/memory](RSS_VNEXT_COMPUTE_MEMORY_RESEARCH_20261212.md) | C01–C07 |
| TRELLIS foundation and transfer | [TRELLIS transfer](RSS_VNEXT_TRELLIS_TRANSFER_RESEARCH_20261212.md) | TR01–TR08, T0–T7, EXP-01-T |
| Rig/chain-aware FLOW | [Rig & chain-aware FLOW](RSS_VNEXT_RIG_CHAIN_AWARE_FLOW_RESEARCH_20261212.md) | RC01–RC06, EXP-01-R |

## Priority experiment — EXP-01 (owner-approved research, planned)
[Oracle Structure / Coupled Latent Generation](RSS_VNEXT_EXP01_ORACLE_STRUCTURE_COUPLED_LATENT_20261212.md). Existing three-arm evaluator: native D/native Z, native D/sampled Z (central experiment), sampled D/sampled Z. Run with actual stationary NATIVE/TOKEN and trained FLOW parent; not a prerequisite to start native training. If A passes and B fails, follow B0–B7 latent/decoder/conditioning/coupling diagnostic sequence. If A and B pass but C fails, isolate sampled structure and downstream sensitivity. A small held-in pilot is mechanism evidence, not generalization. Oracle structure supplies real spatial support and counts; not a product input. Status: PLANNED_NOT_EXECUTED.

## Foundation transfer research — R11
[TR01–TR08](RSS_VNEXT_TRELLIS_TRANSFER_RESEARCH_20261212.md) audits actual frozen TRELLIS.2 G/P consumption, source compatibility, pretrained training scale, discrete part/layer task differences, KaiNinja, and candidate uses. If EXP-01 B fails, isolate G/P conditioning benefit and native decoder before testing residual conditional transport (T1), hidden features (T2), compatible backbone adapters (T5). If C alone fails, T3 correlated structure prior. TR08 adds TERZI (24 Nov 2026), body-conditioned separated garment proposals and decoded collision-aware loss; no persistent topology or cloth dynamics. EXP-01-T is planned, not executed. No change to baseline or new training prerequisite.

## Mechanical organization research — R12
[EXP-01-R](RSS_VNEXT_RIG_CHAIN_AWARE_FLOW_RESEARCH_20261212.md): Rigel3D separate/coupled representations + TailorRig hierarchical joint/chain prior, not a direct transfer of known template or labels. If B fails on graph/coupling with native decoder and observation adequate, investigate oracle vs predicted context, soft relational bias, chain hierarchy, then structured context and optional compute routing. Status planned, no mandatory new gate.

## Decision tree: find the first failing owner
1. Visual source review and independent math receipts. Invalid import/frame/rights/source data or mask? Correct/qualify first; don't diagnose learning from broken evidence or automatically exclude complex actors. Missing optional target is UNKNOWN, not negative.
2. Native D/native Z: if wrong, isolate count, oriented pointers, skin hard replay and behavior on SAME native address domain (T01–T07, L01, chain note, M01/M06). If clean native failure on train, inspect E03 optimizer/grad and C07 resource. Do not debug FLOW before native.
3. Native D/generated Z: if native good but this fails, inspect L02–L07, O01–O06 and E04. Oracle D is diagnostic only. Token stationary code phase separately checked.
4. Sampled D/generated Z: if native-D sample succeeds but free-D fails, inspect S01–S06, independent conditional count/support, prior coverage. D addresses are not material instance identity; alternative valid topologies allowed.
5. If raw native generated good but final EDIT poor: T07/O06/M06; compare actual KEEP/EDIT/SPLIT/DELETE/ADD candidates and fresh mechanics, no stale skin.
6. If static puppet good but pose/motion poor: M01–M06 and chain note. Determine graph/skin/pose/controls/retarget/contact/Physics separately; never repair mesh or skin silently in Motion.
7. If train good but family-heldout poor: E05/E06, R05 and O06; source/aux coverage, not only total actor count. If resource HOLD or OOM at any stage use C07 before capacity cuts.

## Lookup table
| Observed symptom | First test | Read next / candidate reference |
|---|---|---|
| Count or local slots wrong | Free vs oracle count by occupancy | T02c/L01; Meshy T2 |
| Correct vertices, wrong faces | N03 prefix/free, cross-record route | T02/T04/T05; Meshy T2, LATO.2, MeshCarve |
| Exact reindex changes result | N01 coherent permutation, same-cell ties | L06/T01; Meshy T2 OT |
| Good geometry but wrong rig/chain or cross-bank incompatibility | EXP-01 B, graph/skin/action isolation | R12 RC01–RC05, Rigel3D + TailorRig |
| Good native, unstable sampled Z | Frozen covariance, perturbation, actual hard decode | L02–L05; AniGen, TRELLIS.2, RAE, CovAlign |
| Good native D sample, bad free D | IID empirical oracle, count calibration | S01–S06; TRELLIS, AniGen, Count-FM, Point Set Diffusion |
| Missing tiny AUX/garment | First stage of region loss, known masks | O06/S05/chain note; TailorRig, StdGEN++ |
| Close layers collapse | Review raw G/P and native free output | O03/T03; TRELLIS.2 limitation, Meshy T2 |
| Hidden structure treated as absent | Original vs generated authority, ray/membership conflicts | O04/O05; Amodal3R, GenComplete |
| Wrong skin despite correct graph | Group/within group TV, hard vs soft FSQ, geodesic/component | Chain note; TailorRig |
| Pose / grip / collision wrong | Same valid puppet, actual legal controls, relation residual | M02–M04; Kinematic Prior Refinement, ReCHOIR |
| Missing independent auxiliary action | Actual F10/role/action coverage | M05/M06; RfM, AniAct/Ani4D (availability/rights unverified) |
| No gradient or persistent opposition | Exact owner reachability, weighted gradient and update | E03; GradNorm, PCGrad, CAGrad |
| Generalization gap or rare group failure | Family-disjoint curves, macro + area metrics | E05/E06; Group DRO, TailorRig |
| OOM / slow training | Peak memory and stage/owner/time breakdown | C01–C05/C07; SDPA, FlashAttention, torchao |
| Slow FLOW inference | Fixed D, same noise, NFE/quality comparison | C06/L07; solver/reflow |

## Evidence and experiment discipline
- First preserve the selected mini-training baseline. Existing phase-local gates apply. No paper or speculative candidate becomes a prerequisite.
- KEEP / MODIFY / REPLACE / OPEN; no automatic adoption from generic mesh benchmark. Actual model owner, source revision, exact data/math contract, native/topology/replay and heldout auxiliary outcomes matter.
- Distinguish primary method read, abstract/project/README only, code read at pinned revision, actual executed upstream experiment, actual own measured result. The latter two were NOT done for this notebook. References with inaccessible full text/code remain leads, not verified claims. Released implementation may differ from paper (AniGen L1 vs released default L2 and branch-specific noise); consult detailed notes.
- Do not use native oracle targets at inference, infer independent evidence from shared predicted branches, merge raw material identity, impose common topology/skeleton, or relax gates to pass. Independent supervision masks and actual source rights remain mandatory where selected.
- One failure record: date, baseline SHA/parent/seed/actor/family, visual and mathematical evidence, first failing phase, metric/denominator/support, candidate section and pinned source, controlled comparison and falsifier, runtime and adverse effects, decision and next owner. Prefer one intervention and same admitted evidence/compute, then family-disjoint evaluation; UNSEEN locked.
- Do not assert completeness of literature or definitive solutions. This is the initial scoped notebook, not an exhaustive review. Some previous notes cite research from abstracts or method sections; audit primary full text and actual relevant source before any adoption. No training, CI, dataset admission, GPU measurements or model code modifications were performed in this research branch. No main merge performed.
