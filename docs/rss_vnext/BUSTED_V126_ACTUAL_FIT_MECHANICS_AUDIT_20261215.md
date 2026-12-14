# BUSTED V126 actual fit-mechanics audit — 2026-12-15 TRT
PR #779, prior protocol 9401ea51041dd00ad7efb6959a2fd21507a90e7a. Diagnostic only; no active model dispatch or training admission.
Actual run https://drive.google.com/drive/folders/1gVMSgNlxdw4M8dzfscK_OxUqZmw7Jy4Y (20261214T231706089119Z). First fetch RUNNING with five completed arms; refresh PASS_V126_RUN_ONLY with all six, 12288 steps. Final RESULTS SHA256 f19c2684a11da13b9c08e26a00fc50e1996e46cd301b1a60720eba27e04dcb49 verified against STATUS. Actual runner SHA256 6d96beed247e8f681c27bd072e86951f4ebac447dd713f35e57ec8386e2b6e05 verified against pin. Same warm V125 B checkpoint, optimizer and architecture. Fit-only mechanical objective from source LBS; no independent observed fit geometry. Held poses of same actor, not unseen actor/clip.
| actor/arm BEST_ROBUST | step | raw exact | area TV | conditional TV | fit coordinate RMSE | held coordinate RMSE | held max vertex |
|---|---:|---:|---:|---:|---:|---:|---:|
| Valk A |1664|12030/15670|.130751967|.083785422|.002045032|.001875333|.084925729|
| Valk B |1664|12011/15670|.131304443|.083710268|.002031546|.001882124|.123423221|
| Valk C |2048|11921/15670|.128780201|.083190016|.001874065|.001698523|.058132122|
| Hat A |1664|16112/18830|.085880585|.056645967|.006871567|.007028508|.344942598|
| Hat B |1920|16189/18830|.084291779|.057015881|.004174793|.004362254|.209920560|
| Hat C |1920|16032/18830|.083783023|.056763820|.003660416|.003914787|.219501336|
C vs A held RMSE reduction Valk 9.43%, Hat 44.30%; C vs B Hat 10.26%, but B lower max vertex. C raw exact slightly worse in both, TV slightly better. Max weight abs Valk C .98212445, Hat C 1.0. BEST_COMBINED_TV Valk A .127428353 (better than C .128780201), held RMSE .001840105 (worse than C); BEST_FIT_MECHANICS A .001812911/.006050833 held vs C .001698523/.003914787. C latest Hat .004595727 vs selected .003914787; no monotonicity. No claim of exact skin recovery.
GPU logit gradient calibration mean/tail cosine Valk .111938/.105327, Hat .061392/.056746, coefficients Valk 546.61098/27.83535, Hat 91.26336/4.78693. Same coefficients across matched arms. All six hard ID replay and permutation exact; tiny input perturbations remain tiny at current error scale; zero/rolled FSQ strongly worsens TV. Still source-encoded, not generated hard IDs.
Independent CPU FP64 replay on four A/C BEST_ROBUST arrays: source, SKIN, atlas hashes verified, all source geometry replay <2e-6, exact GPU RMSE reproduced. CPU_AUDIT SHA256 48767f25713db27fa6c9d63e93b3768055d14b71af43557be3e3ddda11fe8b9f. B metrics GPU only. A/C point atlases visually inspected; no textured rendering proof.
| actor/arm | oracle support LBS RMSE | no-overlap vertices | share of held squared displacement in worst 1% vertices | share in decoded support-wrong vertices |
|---|---:|---:|---:|---:|
| Valk A |.001298485|4|48.43%|60.16%|
| Valk C |.001230478|0|40.56%|55.88%|
| Hat A |.001742013|2|79.82%|95.10%|
| Hat C |.001701710|2|67.02%|85.05%|
Top1% by sum of squared Euclidean error over 3 held states, not training signal. Hat A/C support-wrong count 2703/2793, yet coordinate RMSE within those vertices .01809084/.00937439. C mitigates severity despite slightly worse count. Oracle support uses true mask plus predicted magnitude, not a deployable intervention. Mechanical loss is useful, local support errors remain dominant, especially Hat. 
Recommendation for V127 (not implemented): retain V126 C candidate objective as research hypothesis. First diagnose source-only fit-state joint-pair mechanical distinguishability and wrong influence structure, then matched support-focused sampling/intervention vs continuation using fit-only error. Do not use held hot vertices for mining, do not prune small source weights or gate on source support at inference. Consider displacement-aware false-positive/negative severity alongside exact support; quantify mechanical nullspace and conditional magnitude. No width escalation or premature promotion. Existing owner migration, causal FSQ, real CHAIN/PART, Factory, Compiler, shared16 and FLOW remain OPEN.
