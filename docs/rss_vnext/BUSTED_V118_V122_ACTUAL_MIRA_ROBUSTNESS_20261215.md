# BUSTED V118–V122 — actual MIRA R4 retention and robustness gate
2026-12-15 TRT. Review PR #779, source pin b3a478b29780bb95def72119dd8e3008451b987e. Diagnostic only. No teacher/training/production admission, no default/ABI change, no merge or deployment.

## Scope and immutable lineage
V118 actual T4 run [20261214T212030459149Z](https://drive.google.com/drive/folders/1K1w75QG7uvwO1UXa9hdea6PLoldkZgHR), PASS_V118_RUN_ONLY. RESULTS SHA 9941a5815c1b248fdc9dd27d848e57b97029c5c5907456433e103cfe040355b4, runner c6385984ab024959fd54c408c282168703dcb1e9c8f7efd9e452753331533916, 256 steps x 3 arms x 2 actors. V116 and V117 runner bytes match their recorded hashes 8ab6b0c652cf738d649c2fa53de4f9bfa7f582628bac3db7b2a0f12c02f5594c / c69629cc27335e99b7aeea9f7525c97c3682ed65dd2f11fbe698e5aa5780e975. Actual factors, retained support and selected nonlinear weights byte-verified:
- Valkyra factors 41f95f733ef9b6ef182e10b9f0343355f01e23d7bbb5e2e0536f8b01f65b9e25; support 6b84a4af253af329408c20485e1b872b4b2c297b2d21d8dd59d3390d3d62bf1c; V118 best weight 887b3919c2084de82f7f0100a1a8055489d470b09c9173f3e2eab53e5b843fd7 (step256).
- Hatssut factors bc604315760f38cca95405654b78ec27a7f1ef49574d23ad14a8963ac56f8d23; support b0558bd8c3b3f603e2971994cd7d0b87e578e381cbe0a89e4e2d5560e2c42869; V118 best weight b42fff019d58950714ed94ce5ce5ba07582e20e7c984239e995b1e9de966b064 (step160).
Both SKIN arrays independently checked against actual source, nonnegative/normalized/exact support; both actual pose atlases inspected (vertex scatter, not textured mesh). Source holdout transforms only. No source mask in combined decode; conditional source mask in weight-only diagnosis. Fixed actor-local columns and historical H; no FSQ or generated AXIS/FLOW.

## V118 actual retention
|actor|base TV|max abs|input skip TV|max abs|nonlinear TV|max abs|nonlinear holdout coordinate RMSE|
|---|---:|---:|---:|---:|---:|---:|---:|
|Valkyra|.001281137|.08370256|3.091151e-6|.000219464|4.461257e-7|.0000718832|2.577701e-8|
|Hatssut|.000694692|.12466052|6.094944e-6|.000817329|1.273907e-6|.000121087|1.301619e-7|
Exact support 15670/15670 and 18830/18830, zero fallback or cap overflow. Rows within max weight 1e-4: 15670,18827. Retain coherent V117 support + V118 nonlinear weight as CLEAN DIAGNOSTIC, not product. Worst singular condition 464661/9402648 and kernel norms 1482.96/979.20. No source teacher promotion.

## V119 independent CPU perturbation / reload audit
Actual CPU source replay and independently recomputed stored weight/LBS metrics match GPU receipt. CPU reload support exact but max weight .000204206/.000136733, so do NOT claim 1e-4 CPU/GPU weight parity. FP32 compute with isolated quantization roundtrips:
|case|Valk max|Hat max|
|---|---:|---:|
|feature FP16|.103409|.169326|
|kernel FP16|.053395|.030087|
|raw H FP16|.029441|.183245|
|feature BF16|.471403|.887705|
|H std iid noise 1e-4|.009504|.066705|
|XYZ diag iid noise 1e-6|.030224|.001833|
|XYZ diag iid noise 1e-5|1|.300200|
Last geometry intervention exact support 15657/18829 (seed119). Noise scales and seed are diagnostic, not measured FLOW distribution. Holdout RMSE from actual source transforms; geometry perturb only changes decoder input, not source LBS target. Source arrays and checkpoints preserved. V119 script SHA a6dc923df73c185c03905cfe4247b963788c4aac5d81cf4385b7d1d67be874c3; results b20e5fde950a044cb26be814f67cda91b21f15c2f7f84275e06bb711c8f8c568.

## V120–121 cold weight controls (actual CPU)
V120 128 steps per arm, cold zero kernel, SVD relative truncation 1e-3 and 1e-4; stronger truncation produced major clean tail error. 1e-4 clean TV/max/kernel norm: Valk 7.0573e-7/.024713/418.76, Hat 1.88376e-5/.034430/153.45; feature FP16 max .029882/.034708 vs V118 .103409/.169326, but clean error grows. Different seed120, weight-only oracle reported separately; no LBS qualification for V120/121. Do not promote. V120 script 166964e9f16e619c2dc339576c0055715ba595b4fbdfbee3a3b3b9d0b9179511, result 60693856bc84618c9f782faf43c2846f7879301c7dea848009988dcdec1ab482.
V121 matched cold full-rank 1e-7 control completed separately for each actor, 256 steps. Valk BEST step16, clean TV 2.58587e-7, max 1.83582e-5, kernel norm270.66, FP16 feature max .019627 (raw H roundtrip worse than V118). Hat BEST step128, TV7.0835e-6, max .000613213, norm3214.48, feature FP16 max .465628. No common cold winner. V121 robust augmented SVD timed out locally in Valkyra basis construction, NO completed robust arm. Script 35dd26df80f8803ad95296af55b2c57e14ef7917430aee42c45125f446502b43; individual result hashes Valk 2317f3832088a47c5829517bb87f7151515ab6bf48a1971811ca7789c6a32634, Hat 3c4f6e279f7b774490a37c3bdbcde3a4a9ddc10d43669b17bff7c295c0237320. Cold checkpoints 01d9ac075dcf0fb6cbce3bbf66efbd96390c49cf58abc43dbe72e12afdc31741 / 89dea58b707d08a42548b19629513bcbf832b65ea8ed2a0232163ddf177e7f51. Retain as diagnostic alternatives.

## V122 next executable
Prepared BUSTED_V122_MIRA_ROBUST_GRADIENT_T4.ipynb, SHA 2200ccb6890b1a1a6ec9e856b638b198056cc75f5d925b01b0e66c90d9241817; embedded runner eb62de0f0e52d12534a1e731ee82bfa0bc871545ffac2fbf9fd5e5e3cabfbe9b. Final runner CPU smoke Valk 1 step each arm PASS_RUN_ONLY, result SHA 3d4d996059f811003b61e3ce49b2baad830d7332ce9e119a22e289432b70c38c. Full GPU NOT RUN. Same V118 init, clean vs perturbation-aware centered log-ratio loss, clean-only SVD bounded inverse and normalized gradient, independent noise seeds123/124. No expensive augmented SVD. Separate clean-best, perturbation-best, compromise-best and latest; retain initial as candidate, no held noise selection. Smoke robust loss decreased but clean accuracy regressed; no robust claim. Full 256 steps x 2 arms x 2 actors, output MyDrive/BUSTED_V122_MIRA_ROBUST_GRADIENT_COURT/<timestamp>. Diagnostic support remains fixed. If no meaningful clean/perturbed tradeoff, stop frozen field sweeps; address feature conditioning and dynamic J in actual MIRA.

Evidence bundle delivered to Sir: BUSTED_V118_V122_EVIDENCE.zip SHA 81ed30274904934a495d065b393fa1fccada653462f2f49361e96fe1fe195bae, manifest includes CPU scripts, results, cold checkpoints and actual atlases. Raw factors remain pinned Drive sources. Earlier V109–117 lineage remains in V118 full handoff; their actual data not all independently rerun in this session.

## Integration gate (still OPEN)
Actual existing owner checked at pinned HEAD: mira_native_joint_support_field_v1.py still soft prior, not exact hard relation decode. Sparse source FSQ influence pooling candidate retained. native_material_training_v1.py _native_material_fsq_fit_v1, _skin_group_weights_v1 and _stationary_material_replay_v1 call actual hard discrete codec. Do not install V118 actor-column kernel as new owner. Need native joint-conditioned variable-J function, hard FSQ source encoder + predicted code path, joint permutation, cold support, perturbation robustness and source-free inference. Then version config/checkpoint ABI, optimizer/loss, training supervision inventory/Factory, stationary replay, generated compiler/runtime, native LBS and heterogeneous regression before promotion. Keep cap12, unknown masks, native order; no silent defaults. TESSA V70 residual/real trainer integration and AXIS native generated TRS/attachment remain open. Independent 16 then shared unified16 only after actual owner path. No production authority or CI claim from this evidence record.