# BUSTED V127 research gate — skin relation representation and balanced learning
2026-12-15. PR #779. Research and independent CPU measurements only; no production or training admission, no new GPU runner.
## Source evidence
- AniGen, https://arxiv.org/html/2604.08746v1 §3.3.1, §4.6: continuous joint embeddings C=4, GT-weighted vertex embedding, 64-dimensional decoder compatibility and learned temperature, pretrain then freeze SkinAE. Table 4 skin KL 5.138 without pretraining vs 2.919 full. This is approximate field generation, not evidence of exact native indexed replay.
- Rigel3D, https://arxiv.org/html/2605.13129v1 §3.1, appendix C: surface-aware weight-pooled bone features, separate surface/skeleton SLats, self/cross attention and soft CE. Table 5 reports mesh-conditioned precision/recall not exact native equality. Preserve native graph and indexed surface rather than copying voxel topology/transfer.
- TailorRig, https://arxiv.org/abs/2611.02902, available §3.5 extracts: chain-to-bone conditional distribution, direct chain/semantic supervision, KL and random training LBS poses. Full HTML/PDF failed retrieval; claims limited to available extracts and abstract. V125 chain mean is not an equivalent ablation.
- Puppeteer, https://arxiv.org/html/2508.10898v1 §3.3, table4: graph-distance attention bias, joint/point reciprocity, part features, pose augmentation, cosine scores/softmax/CE.
- UniRig, https://arxiv.org/html/2504.12451v1 §6.1–6.2, table7/8: bone-centric loss normalization and indirect physics supervision. Do not import GT-frozen bones into inference.
- Anymate, https://arxiv.org/html/2505.06227v1 appendix D.3: cosine training, average per-pair MAE and support threshold .05; not directly comparable to exact per-row native support or area-weighted TV.
- Sparsemax, https://proceedings.mlr.press/v48/martins16.html: differentiable-almost-everywhere sparse simplex alternative, not established skinning win. SSDR https://graphics.cs.uh.edu/ble/papers/2012sa-ssdr/index.html illustrates pose decomposition as a constrained inverse problem.
## New CPU measurement on V126 C BEST_ROBUST
V126 results SHA f19c2684a11da13b9c08e26a00fc50e1996e46cd301b1a60720eba27e04dcb49; source factors same exact V106 pins and actual skin output hashes verified, source W identity checked. 14 fit states only, no held states used in this new analysis. AUDIT.json SHA256 d807970fa26b1ccc9b17ffb940024334e94b415244d9bd8b271ce725f6390200, audit.py d676f61b87504c36d081617b841d1279ef3391bc0a0a5f22bceba853a50e2d8a, joint_balance.py 6790530f8bbbf7671d514e77ebc33970f07bd641a448f0e91036f20e4446c019.
| metric | Valk | Hat |
|---|---:|---:|
| V/J |15670/130|18830/152|
| positive pairs |29414|28424|
| positive density |1.4439%|.9931%|
| active joints |122|143|
| max source support |4|4|
| min positive source weight |.0100862|.0100225|
| missed pair median source weight |.1000076|.1000076|
| spurious pair median prediction |.1160887|.1435863|
| decoded exact support |11925|16037|
| support at threshold .05 diagnostic |11973|16065|
| smallest active joint quartile macro recall |86.6565%|87.5242%|
| largest quartile macro recall |97.9107%|99.1250%|
| min/max influenced vertex count |2/1935|14/2158|
| expected absent active joints uniform iid batch1024 (not actual mixed sampler) |2.8356|6.8895|
| multi-influence rows |9745|7547|
| source restricted affine operator sigma_min <1e-6 |261|456|
| source restricted sigma_min <1e-4 |738|850|
| fit support-wrong squared error share |57.316%|86.521%|
| fit top1% squared error share |37.506%|68.611%|
| hard decoded area TV |.12878019|.08378303|
| same logits soft gated simplex area TV |.16062320|.11832235|
Operator: stack 14 transformed vertex coordinates, divide by sqrt(14)*reference bbox diagonal, subtract first active column for sum-to-one constraint. Small singular values are scale-dependent diagnostic, not proof of exact degeneracy. Full affine linear operator has at most 42 pose coordinates + one normalization constraint; ambient nullspace dimension >=87/109, but sparse feasible solution can be unique. No target threshold pruning. Near-zero source weights not explanation. Source joint prevalence is associated with recall gap, not yet causal proof. Hard/soft comparison is same logits, not a trained sparsemax alternative. 
## Diagnosis and experiment order
V123 candidate separately maps H+XYZ and joint H+pivot+FSQ to bilinear logits plus local geometry MLP; V125 B adds residual, V126 preserves fixed H/joint H. Current source encoder compresses W primarily through joint influence pooling; no explicit source-weight-derived vertex skin latent in this diagnostic. This may force decoder to relearn local relations, not proof of information absence in full H. V118 actor-fixed oracle demonstrated fitting ability but fragile precision and no variable-J generalization.
V127 A same V126 C optimizer/checkpoint/objective, B bone-balanced sampler/loss (prefer separate sampling-only and loss-only if compute permits), C mechanically weighted support penalties and fit-only error mining as distinct ablations. All preserve unweighted exact support supervision, cap12, normalized hard decode, fixed held eval. Weight error may be mechanically invisible in a single clip: later add documented graph-consistent single-joint excitation as synthetic LBS probe, not claimed real animation or physics. No held selection/mining. Log per-joint macro/micro recall, precision, rare quartile, zero-recall, TV and worst vertex. 
V128 priority representation court: fixed-dimensional vertex skin embedding derived from sparse W and actual joint embeddings, vs capacity-matched control with same extra module and geometry/H-only input; freeze or match codec in both. Compare continuous then quantized bottleneck and perturbation; no raw W, source support or ordinal table passed to decoder. Test 4/8/16 channels only after representation effect established. Source encode/decode is separate from image-conditioned inference, must be generated by actual H/flow later and integrated into existing MIRA owner. Dual latent may have nonunique sparse mixtures; no claim of exact recovery from four channels. Graph-aware attention/true chain supervision separate subsequent arm; use validated causal CHAIN/PART event identities or masked unknowns, not fabricated labels. Compare trainable sparse simplex alternatives later if gate gradients implicated, not change all factors simultaneously. No new GPU notebook in this research turn. All source/teacher, training, production, Factory ABI, actual causal FSQ and shared16/FLOW gates remain open.
