# Reference-first mechanism parity gate — 2026-12-02

Status: OPEN. This supersedes any reading of "implemented" as "reference-equivalent".
Do not merge or admit training based on module presence, tensor shape, block count, or a synthetic gradient alone.
No model code is changed by this audit.

## Evidence hierarchy
1. Released implementation at pinned source revision, where available.
2. Published equations, diagrams, capacity and training specifications.
3. Explicit clean-room choices only where neither specifies the implementation.
4. Product divergence only after baseline and measured comparison. Record reason, exact source/target, ablation, resource and quality consequences.

The paper-only reference cannot be certified checkpoint/code identical. Unknown details must remain explicit, not guessed and called parity.

## TailorRig v2 (arXiv:2611.02902), first direct audit
Inspected text sections 3.2--3.5, 4.1, Fig.2 descriptions. Direct PDF/HTML fetch and page screenshot unavailable; use extracted mirror text, visual verification still open. Compare pinned current code on native-surface branch, not a claimed final reference.

| Reference | Current code | Status |
|---|---|---|
| §3.2 continuous PartField-style mesh encoder, global 512 FPS queries and dense vertex field | native_surface_mechanics_v1.py prepare: pooled occupancy anchors, count variable, H240 projection | intentional candidate interface replacement but not measured; separate reference adapter required |
| §4.1 16384 samples, unit ball, D=512 | native surface frame positive similarity scale 1.05; AXIS default hidden 384; body width configurable | baseline capacity/frame not established; no claim current active config equals default |
| §3.2 stage-specific mesh, label, skeleton encoders and classifiers | body/aux/skin do not instantiate complete separate reference paths | open |
| Fourier joint embedding, mesh-context refinement then joint-chain fusion at each stage | humanoid_body_template_alignment_v1.py uses xyz+relative linear MLP; optional skeleton context within fusion blocks | different order and encoding |
| Eq.1 bone queries LN, mesh keys/values F_M | _MeshBoneFusion normalizes mesh separately and accepts surface-mass attention bias | unqualified deviation |
| Eq.2 EdgeConv(LN(F_attn), E_body) then MLP residual | _MeshBoneFusion aggregates children first via mean, parent and child differences; mixes normalized and unnormalized values | not standard per-edge EdgeConv; must implement baseline and compare, exact edge aggregation choice in TailorRig not disclosed |
| §3.3 MLP position output | bounded tanh(ref + 0.4*tanh(head)) | first-party positional restriction, no source support shown |
| L1 position + squared point-to-segment projection + semantic | qualified_body_alignment_losses_v1 returns only pos+projection; root excluded and valid-pair mean | incomplete unified objective, masks product adaptation to be separately validated |
| §3.4 reciprocal pre-norm residual, learned category label query, two distinct label tokens, concatenate aligned mesh/body + 2 | humanoid_label_aware_grounding_v1.py query predicted_category_h, residual on normalized inputs, collapses both outputs into one fusion token; native bridge concat h/body/cat | not equivalent |
| §3.4 DFS quantized skeleton sequence, OPT-350M, conditioning embeddings prepended to causal self-attention | experts/axis/rig_program_model_v6.py default 384 width, 8 layers, 8 heads; causal encoder stack then one scene cross-attention; own JOINT/CHAIN/PART grammar | major deliberate product candidate deviation, no baseline ablation; prefix conditioning not implemented |
| §3.5 maximal unbranched bone chains | native_bone_chain_domain_v1.py parent edge partition | structural test passed; separate root group is first-party |
| 4 coarse + 8 fine reciprocal attention rounds, alternating Q and KV | humanoid_reciprocal_skin_v1.py _ReciprocalLayer computes forward row-softmax then mass-normalized transpose, updates both from pre-update features | NOT equivalent to independent reverse attention |
| chain weights via similarity/geodesic to nearest chain bone; parent-chain weight concatenated into bone features | coarse min-distance present; fine log prior added to logits, explicit probability mixture, component gates | not published concatenation operator; exact scorer/normalization unspecified in paper |
| KL skin, 3 random LBS training poses, coarse chain objective, stage semantic loss | native graph cross entropy, optional external pose tensors, chain KL, no skin semantic classifier; CE gradient equal to KL only under fixed normalized target; no exact random-pose sampler | partial |
| independent skeleton/skinning training AdamW LR 1e-5 WD 0.05 | native stage-II freeze policy only; complete reference optimizer schedules not established | open |

### Deterministic reciprocal counterexample
Logit matrix (3 surface queries, 2 structure keys): S=[[0,0],[2,0],[4,0]].
Current reverse operator at uniform mass = transpose(row_softmax(S) / column_sum(row_softmax(S))).
Reference ordinary independent reverse attention in the equal shared-logit special case = row_softmax(S.T).
Current reverse rows: [[.21161237,.37277511,.41561252],[.78469637,.18707620,.02822743]].
Independent reverse rows: [[.01587624,.11731043,.86681333],[.33333333,.33333333,.33333333]].
Maximum absolute coefficient difference .4513630384377895.
For values [0,1,3], current reverse gives [1.61961268,.27175848], independent reverse [2.71775042,1.33333333].
This proves non-equivalence even before considering separate Q/K/V projections or alternating updates. Not a learned quality comparison.

## Next baseline closure order
A. Reference mesh query interface and independent stage-specific hierarchical encoders/classifiers.
B. TAMB equations and projection/semantic losses with explicit unresolved details.
C. Separate label tokens and DFS/OPT causal prefix path, causality and prefix gradient tests.
D. Independent reciprocal attention and literal parent-chain feature concatenation, reference loss/pose paths.
E. Only then ablate H240, native surface query, causal product grammar, 22-class extension, typed attachment and physics integration.
F. Repeat same source ledger for Meshy T2, Rigel3D and StdGEN++ (including previously accepted IRIS).
G. Resolve production capacity and full graph runtime before teacher admission.


## Reference operator implementation checkpoint
- `reference_mechanical_operators_v1.py` blob 102bf7713868ebac4aac20d4eaf8972aa6a21222: Fourier joint embedding, mesh-conditioned joint/chain encoding, TAMB Eqs.1–2, independent reciprocal attention, two distinct label tokens, body position/projection/11-class semantic objectives. Local exact-blob CPU test (D=32, 4 heads, 3 TAMB layers): edge vectorization vs independent per-edge loop max 1.7881393e-7; reciprocal attention vs explicit Q/K/V and softmax max 1.1920929e-7; prefix permutation max 1.1920929e-7, shape [2,20,32] = 12 mesh + 6 body + 2 label; all body parameters finite gradient. Default feature width 512, unspecified dimensions explicit. Max EdgeConv aggregation, Fourier bands, sequential reciprocal order and root projection policy are clean-room choices, not proven unpublished parity.
- `reference_chain_skin_v1.py` blob e85a6e7ce7e051f968181b826ba8e94490d04fbe: distinct 4/8 independent reciprocal blocks, maximal path pooling, chain min geodesic, literal per-vertex parent-chain probability concatenation, separate chain and bone softmax, 21-way semantic classifier, KL+3 supplied LBS poses+chain KL+semantic losses. Local exact-blob synthetic CPU test D=32, 9 vertices, 6 joints, 4 chain groups, finite gradients across all module parameters and normalized chain/bone rows. Total 3.2320573 under unit diagnostic coefficients (skin .02811492, deformation .006144498, chain .07828087, semantic 3.1195171). This is not an upstream weight reproduction. Pair scorer MLP, chain KL, L1 deformation, root column and supplied transform distribution remain explicit implementation choices. Actual random-pose sampler, exact geodesic, mesh encoder, OPT-350M DFS prefix, stage-wise training and scale benchmarks remain open.
- Added repository regressions in `tests/models/test_rss_vnext_reference_mechanical_operators_v1.py`. Local standalone scripts executed, not whole-repository pytest. Reference modules are intentionally isolated; old native graph not silently replaced and compiler not changed.
- Main remains c0d52dfc4149a3dab97f89c37cd11ba8d805666e; factory base cd641800130fed3cb32f630c7583f3401a09f82a is 85 commits ahead, 0 behind, 86 changed files. User explicitly wants final architecture on main. Keep PR #756 -> main and #758 -> factory base dependency explicit; do not mark final/admit on unverified runs. This is a checkpoint, not completion.
