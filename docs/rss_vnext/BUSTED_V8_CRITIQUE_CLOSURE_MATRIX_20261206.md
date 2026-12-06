# V8 critique closure matrix — 2026-12-06

Source: BUSTED_V8_MIMARI_ELESTIRI_DEFTERI.md (2026-12-05, original main 3324ec6), BUSTED_V8_EXECUTION.md, current execution board and PR #770. IDs follow the execution document's disambiguated names. Last independently checked all-workflow-green baseline: 5f16efe78729ca94508b462d3fa33466a40414f1 (7/7 PR workflows). This is a closure inventory, not a new architecture, independent source review or training approval. Changes after that baseline require CI. Each line states the engineering mechanism and what remains; "implemented" does NOT mean learned or production qualified.

Status key: **IMPLEMENTED** = concrete addressed engineering defect/scope, fixture evidence only unless stated; **PARTIAL** = mechanism exists, unresolved engineering or missing diagnostic; **EXPERIMENT** = retain baseline until evidence, not permission to ignore problem; **BLOCKER** = unresolved first-delivery contract/implementation; **KEEP** = positive invariant.

## Canonicalization and IRIS

| ID | Status | Mechanism / remaining evidence |
|---|---|---|
| CAN01 | PARTIAL | Reviewed scale chord selection, fixed scale across poses, explicit rigid-path/independent reference qualification (E04 chord court). Leave-one-out and cell churn on actual cohort remain. |
| CAN02 | PARTIAL | Shared-parent AIM_GROUP, source replay, intrinsic P1 distortion, explicit AUX/host decisions. Actual independent reference pose/collision/visibility coverage and A/T/open comparison remain. |
| CAN03 | IMPLEMENTED | Stage A predicted detached clean latent option with scheduler prediction-type contract, generated alpha metrics and actual A→B cascade; compare clean/predicted/mixed on heldout, thin region recall and TRELLIS consequences. |
| CAN04 | EXPERIMENT | Observation frame remains translation/scale; no inferred rotation. Raw and aligned banks retained. Measure camera/crop convention then angular residual; rotation head only if justified. |
| CAN05 | PARTIAL | Native bind and replay, hard skin/pose courts and qualified independent intervention targets; single view nonidentifiability remains, no proof from inverse cycle alone. |
| CAN06 | EXPERIMENT | Keep canonical-first BODY and qualified local AUX. Same-family-held-out bind-first/BODY/BODY+AUX comparison required; no silent reversion. |
| IR01 | EXPERIMENT | Exact A artifact join for B/TRELLIS, original tokens preserved. Common error is still correlated; controlled perturbation/oracle A and rescue experiment remain. |
| IR02 | PARTIAL | Typed level identity, three nested banks and membership H supervision; level 0 only product condition. Selective lower-bank read is not implemented; evaluate usefulness before enabling. |
| IR03 | EXPERIMENT | Separate RGB and normal input, frozen DINO, actual A/B/H heldout routes. Confidence/gating and normal quality ablation remain. |
| IR04 | PARTIAL | Shared K/V, query-pair budget, codec/MIRA block execution. Full-bank O(QM), raw/aligned token cap and GPU throughput remain; local/global sparse strategy not yet implemented. |
| IR05 | IMPLEMENTED | Live IRIS FLOW with native-only stationary parent, paired H retention, frozen downstream recompute. Real measured fit/retention not yet available. |
| IR06 | PARTIAL | Explicit source/virtual camera frame review, same predicted A identity, observation grid adapter and raw/aligned H. Real camera/normal/grid calibration remains. |

## Native codec and FLOW

| ID | Status | Mechanism / remaining evidence |
|---|---|---|
| N00 | KEEP | Immutable indexed native addresses, oriented faces, no M* donor mapping. |
| N01 | PARTIAL | Actual coupled native reindex court (known vertex/face/corner/joint relabeling, skin/appearance/incidence, record membership, latent/decoder errors). Raw-ID tie-break and slot embeddings remain; actual actor outcomes and stable policy decision pending. No invariance claim. |
| N02 | PARTIAL | Lossless partition and explicit capacity preflight, codec block activations. Local code width/B capacity is empirical; per-record error diagnostics still incomplete. |
| N03 | PARTIAL | Free count and oriented face gate plus optional oracle-count pointer, per-count errors, within/cross recall and raw STOP/first/second prefix diagnostics. Structurally impossible owners force STOP. Actual dense actors and region-stratified metrics remain. |
| N04 | PARTIAL | Exact topology gate retained, independent phase evaluation and per-actor readiness/coverage. Actual family/AUX survival from NATIVE through EDIT not measured. |
| N05 | IMPLEMENTED | Native forest source/encoder/AXIS/MIRA/compiler/runtime representation, independent roots without synthetic skin joint. Real source qualification still required. |
| N06 | EXPERIMENT | Cell partition remains explicit canonical gauge; measure mask/scale perturbation cell churn and same-actor permutation. |
| FLOW00 | KEEP | Coupled D,Z and observation-only generated decode; no source correspondence. |
| FLOW01 | EXPERIMENT | Shifted independent Poisson retained. New structure diagnostic measures expected count/variance and realized count HOLDs. Family-stratified residual calibration/correlation not measured. |
| FLOW02 | EXPERIMENT | IID 8-component mixture retained. New empirical IID oracle, analytic occupancy recall, off-support mass and multiplicity measurements. Need real support/region outcomes before changing distribution. |
| FLOW03 | PARTIAL | Shared private decoder and fixed-D integrator, three diagnostic arms with geometry/behavior. Final edit arm still separate, actual trained checkpoint comparison pending; product entry never accepts oracle D/Z. |
| FLOW04 | EXPERIMENT | Reciprocal exchange/full H/G/P gradient paths retained and optimized. Same-bank intervention/ablation remains. |
| FLOW05 | EXPERIMENT | Existing weighted loss and Euler integration retained. Actual latent normalization/gradient calibration and solver error/step sweep remain. |

## TESSA / AXIS / MIRA

| ID | Status | Mechanism / remaining evidence |
|---|---|---|
| T00 | KEEP | Typed indexed edits, actual mechanics rerun and compiler transaction replay. |
| T01 | PARTIAL | Same-D/Z proposal-carrier recovery for empty/degenerate/static-ineligible free surfaces, product/EDIT policy; fresh mechanics/bind required. No recovery for resource, D/Z or AXIS failure, invalid proposal or bind HOLD. Real recovery rate and behavior remain unmeasured. |
| T02 | IMPLEMENTED | General stable-ID KEEP/EDIT/SPLIT/DELETE/ADD, multiple additions, live projection and retirement. Bounded action vocabulary and search are not arbitrary remeshing. |
| T03 | PARTIAL | Mixed proposal bank and grouped ADD replay, legal face subset search, coverage-gated fusion. Learned mixed-bank pointer transfer quality and source-free actor tests remain. |
| T04 | PARTIAL | Typed static/geometric sibling rejection, budget and trace evidence, accepted child static court and compiler selected replay. Candidate recall/regret, mechanical HOLD and repair requiring invalid intermediate remain. |
| T05 | EXPERIMENT | Independent area quadrature geometry and behavior MMD with action support recall. Regional/small-part error and action probe limitations remain. |
| A01 | KEEP | Independent anatomical role, all-joint BODY/AUX morphology, function masks, native forest, part/instance identity. Final 11 BODY + 14 AUX, not older 11+11. |
| A02 | EXPERIMENT | Articulation proposal and emitted hard AXIS pivots still distinct; exact replay uses emitted frames. Double prediction ablation and coupling remain. |
| A03 | EXPERIMENT | Generated extent adapter and fixed canonical units kept separate from IRIS grid; measure physical quantization error vs extent and thin attachments. |
| A04 | PARTIAL | Instance/category/host separated; directed socket and pin receipts, host-local transport, constraint postconditions. Learned source host/instance correctness and real independent interventions remain. |
| M01 | PARTIAL | Reciprocal coarse/fine attention, native chain partition, exact indexed support and source capacity court. Geodesic leakage/seed ambiguity on heterogeneous shells remains empirical. |
| M02 | PARTIAL | All native influences preserved to <=12 admitted source support; hard K unchanged, top-K irreducible surface TV measured. Actual truncation distribution and policy calibration remain. |
| M03 | PARTIAL | Stationary hard FSQ replay and causal TOKEN evaluator use actual emitted codes; free topology gate retained. Real hard-token/pose quality and failure attribution remain. |
| M04 | PARTIAL | Explicit 32M pair capacity and blocked native loss, STE and coarse scoring. Dense output/geodesic matrices remain; target-scale GPU evidence required. |
| M05 | PARTIAL | Indexed deformation losses, source-authored pose and reviewed probes, response/strain measures, parent-relative DOF court. Synthetic probes not legal DOF; global mixed-operator solver and physics remain incomplete. |

## Factory and runtime

| ID | Status | Mechanism / remaining evidence |
|---|---|---|
| FAC01 | PARTIAL | F00–F16 draft and actual actor-stage readiness binder/capacity report. Real corpus and source rights/independent reviews remain external; no bulk job. |
| FAC02 | PARTIAL | Multi-palette common gauge, rigid host lowering, native forest; unsupported active morph/extension paths HOLD rather than disappear. Actual heterogeneous coverage and supported-scope decision remain. |
| FAC03 | PARTIAL | Independent three-level membership, four SLR roles, partial masks, F05/F06 ray and measurement producers. Real Blender/render/normal parity and actor source reviews remain. |
| FAC04 | PARTIAL | Same as N04; do not weaken exact native topology criterion or count unmeasured actors as failures. |
| FAC05 | IMPLEMENTED | Native-only stationary identity, live FLOW IRIS, raw execution and frozen downstream condition, H retention. Real checkpoint transitions require independent measured reviews. |
| FAC06 | PARTIAL | Actual optimizer, ragged equal-actor accumulation, cursor/RNG/owner checkpoint/resume, phase execution, prefit gates. Strict production entry and end-to-end real fit still need final audit. |
| FAC07 | PARTIAL | Gradient calibration and ownership, loss-only source masks, optional channels, actual objective. Empirical loss-scale/gradient interference and region balance remain. |
| FAC08 | IMPLEMENTED | Surface mass normalized TV replaces J-dependent admission metric; explicit legacy version, hard replay. Thresholds must be measured/independently reviewed. |
| RUN01 | KEEP | Model candidate is not canonical artifact or product proof. |
| RUN02 | IMPLEMENTED | Anatomical→IRIS grid query and support mask, tested nonidentity frame; source and generated appearance separate. |
| RUN03 | PARTIAL | Explicit first-delivery meaningful-original-alpha scope; Shape preflight before model execution, Mesh replay. Opaque/full-frame input remains unsupported; yaw-only camera. Wider scope needs independently derived matte policy, never Stage A alpha as source. |
| RUN04 | PARTIAL | Shared static topology court, stable edit replay, legal subset and retirement. Real source/generation/release survival, candidate sibling legality remain. |
| RUN05 | PARTIAL | RGB raster coverage and separate UV authorities; optional release-owned predicted SLR partition refines drawable addresses, reversible runtime visibility mask retains canonical mesh. Physical removal, actual native intervention/render proof and independent motion remain open. |
| RUN06 | PARTIAL | Learned control relation, host offset bind transport, IK rotation/side branches, long pole, declared DOF and measured constraints. Ordered solver not full simultaneous DOF/physics; real sword/wing/cape intervention, motion and XPBD remain. |
| RUN07 | BLOCKER | Paged UV transport, native runtime fixture and selected model path exist. One exact main/release trace and actual target-scale GPU/CPU/browser residency/latency, real weights and platform parent scheduling remain unqualified. |

## Exit rule

No blanket closed marker. First-delivery engineering work must finish the applicable contract and runnable diagnostic, or explicitly scope unsupported capabilities with HOLD. Empirical architecture choices are frozen for baseline until training evidence, not falsely resolved. Remaining corpus construction/admission/learning/release are separate E07/E08 work; no production teacher or ProductPASS minted. No main merge based solely on this matrix. Next engineering priorities: N01/N03 diagnostics, T01/T04 legality/coverage, RUN03/RUN05/RUN07 scope and active release joins. Exact thresholds, dataset and real checkpoint are not invented.
