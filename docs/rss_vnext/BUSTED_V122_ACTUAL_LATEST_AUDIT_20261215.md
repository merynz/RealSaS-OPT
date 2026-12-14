# BUSTED V122 — actual GPU result and independent LATEST audit
2026-12-15 TRT. Diagnostic only; no teacher/training/production admission. Review PR #779. V122 runner used historical source pin b3a478b29780bb95def72119dd8e3008451b987e; current branch before evidence write 2aa5ad1b5b234e871a18cf33e2356fa93b0d25a3. No owner/config/ABI/CI/merge/deploy change.

## Immutable run
[Actual Drive run](https://drive.google.com/drive/folders/16oodqOyFqri3YBnqduetz8mPkU6hU_Pn), timestamp 20261214T214432264045Z. [RESULTS.json](https://drive.google.com/file/d/1W7pSOJwZ46KLxt3TLKRYCRETA0CS8YVb/view) SHA 0f649eb74ab52f98c7553a7df5f9653af3bc52375562b1e68e74409434549880 matches STATUS PASS_V122_RUN_ONLY; runner eb62de0f0e52d12534a1e731ee82bfa0bc871545ffac2fbf9fd5e5e3cabfbe9b matches V122 delivery and EXECUTION_PIN; prior V118 result SHA 9941a5815c1b248fdc9dd27d848e57b97029c5c5907456433e103cfe040355b4. 256 gradient steps each, CLEAN_CONTROL / PERTURBATION_OBJECTIVE, 2 independent actors. All 12 best selectors (3 per arm per actor) retain step 0. No promoted V122 checkpoint. Verified actual robust BEST checkpoint hashes against receipt and tensor equality to V118 kernel, exact source factors and V117 support hashes; latest step 256, same frozen source trunk and projection. Robust latest hashes Valkyra 947067c1eb9a331a33f85a861487606e7808244a0b977d5dce2765c839485657 / Hatssut 8b6f06f5f1ef4b54a03334ffa5b44dfa42355accdd66802017479c6bb729ef82. [Valk latest](https://drive.google.com/file/d/1L1sLa0WLtkhR_wTvtz17v5VcaEGHj-Il/view), [Hat latest](https://drive.google.com/file/d/1te3myhGMyZHkiKzf9RMZm_GJ-uKD4rCX/view).

## Actual GPU training history: robust arm
|actor|objective step0 -> step256|kernel norm step0 -> step256|clean max abs step0 -> step256|
|---|---|---|---|
|Valkyra|1.71799165e-5 -> 1.29706305e-5|1482.9603 -> 1487.5001|.0000718832 -> .0251957|
|Hatssut|1.16657306e-4 -> 1.88855756e-5|979.1994 -> 605.5810|.000121087 -> .0153052|
Loss decreases do not establish replay or robustness. Perturbed-only minimax selector also rejected all recorded candidates. Relative clean/perturbed selection anchored to exceptionally small V118 errors penalizes any clean regression; this is a deliberate conservative diagnostic but not a production tolerance or proof of infeasibility. Training objective was centered log-ratio residual on known positive multi-influence rows; all support heads/trunks and projection frozen. No learned conditional joint codes/FSQ or FLOW.

## Independent CPU reload of actual step256 LATEST vs V118
Audit script SHA d60f20d8daf487923c0a3189391d822fc60189d8cc10744c1dd2678d05eaa8d3, results d71bb0ecd799c73ebec844963c755977d5b8a5185064f56f0ea48da1a03faa54. Source actual FP64 LBS verified against saved holdout truths, native predicted support used for combined replay. Same perturbed decoder input but original bind geometry and source world transforms for both. CPU FP32 reload numbers differ slightly from original GPU. Noise seeds123/124 held out from V122 fitting and selection; precision roundtrips are deterministic and not held out. H noise 1e-4 per-channel std; geometry noise 1e-5 bbox diagonal; not measured FLOW noise. No unseen actor test.
|actor/case|max abs V118 -> V122 latest|coordinate LBS RMSE V118 -> V122 latest|decoded exact support both|
|---|---|---|---|
|Valk clean|.00020421 -> .02516261|3.12042e-8 -> 3.30158e-6|15670/15670|
|Valk feature FP16|.10340896 -> .07390583|8.94240e-6 -> 8.67727e-6|15670/15670|
|Valk raw H FP16|.02944142 -> .04368633|7.78112e-6 -> 7.81952e-6|15669/15670|
|Valk H seed123|.01067489 -> .02324247|1.77019e-6 -> 3.82496e-6|15670/15670|
|Valk H seed124|.00844768 -> .02628535|1.85898e-6 -> 3.91999e-6|15670/15670|
|Valk xyz seed123|.26890975 -> .26890975|3.86197e-5 -> 3.79273e-5|15652/15670|
|Valk xyz seed124|.4500038 -> .4500038|4.59864e-5 -> 4.61360e-5|15652/15670|
|Hat clean|.00013673 -> .01532567|1.62203e-7 -> 1.92275e-5|18830/18830|
|Hat feature FP16|.16932577 -> .08974421|1.87534e-4 -> 8.73521e-5|18830/18830|
|Hat raw H FP16|.18324491 -> .06054479|2.71846e-4 -> 8.41141e-5|18830/18830|
|Hat H seed123|.07282156 -> .03827953|9.49080e-5 -> 5.69720e-5|18830/18830|
|Hat H seed124|.06089753 -> .03866565|9.71832e-5 -> 5.66156e-5|18830/18830|
|Hat xyz seed123|.30120265 -> .29385093|1.58313e-5 -> 2.53871e-5|18829/18830|
|Hat xyz seed124|.01493675 -> .01512533|1.60463e-5 -> 2.54123e-5|18830/18830|
Hat xyz seed123 conditional oracle weight max .01365274 -> .01785892 vs combined .30120265 -> .29385093; wrong joint address dominates max. Valk geometry failures same support both by construction. Support frozen; cannot be repaired by weight-only objective. Perturbation strength affects support decisions and weight precision separately. Hat raw-H FP16 improves worst vertex error .03004373 -> .00439456, but clean worst vertex increases 9.33088e-6 -> .00117217. V118 remains clean diagnostic; V122 latest retained negative/partial robustness evidence, not deployed.

## Decision
Stop further fixed actor-column robust-loss sweeps as per prior gate. V122 provides evidence of objective/readout conditioning tradeoff, not a mathematical impossibility theorem for the feature span. Next review actual MIRA joint-conditioned variable-J path, support/magnitude separation, margin and bounded local feature conditioning, existing FSQ code-use vs no-code matched controls, trainable features, cold independent actors and native-order permutation. Do not use source support at inference. Use same actors/inputs for ablations, oracle weight metrics only diagnostic; combined native LBS and held perturbations must determine candidate. No arbitrary product tolerance from V118 near-zero baseline. Do not silently replace existing model, introduce parallel permanent owner, or move to shared-16/FLOW until actual independent decoder evidence and required integration gate; V122 has no new architecture. Prior outstanding TESSA/AXIS obligations unchanged.