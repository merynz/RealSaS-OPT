# BUSTED V128 actual dual-skin representation audit — 2026-12-15
PR #779; protocol c859c4388800bd62780e99f3a3ea3e5295058c06. Research only; no admission or active dispatch changes.
Run https://drive.google.com/drive/folders/1vpDJk1CPBOSaZ8qmEJjqZnX1B_trXuNU (20261215T090855240564Z). PASS_V128_RUN_ONLY, all six arms 2048 steps, 12288 total. RESULTS SHA256 61a969e00e72c47384e3bd3708a7edcea76b9e9204d2a81084f916c1ec7e450a matches STATUS; runner 4014ff910a4dbe63b8b9fdada69dfde56177de296d5378e8db05b925eaee2cf3 matches pin. Matched base, extension and B/C dual init, B/C 67090 additional parameters. All start from actual V127 A LATEST. Source W only in C vertex encoder, existing privileged source joint FSQ in all. Same objective and initial optimizer states; model-dependent hard mining may diverge.
## Equal-update LATEST
| Actor/arm | raw exact | area TV | conditional TV | macro recall | micro precision | held coordinate RMSE | held max vertex |
|---|---:|---:|---:|---:|---:|---:|---:|
| Valk A |12574/15670|.11986206|.07813697|.942856|.914061|.001603942|.05193423|
| Valk B |12448/15670|.11516094|.07733449|.948488|.904090|.001526725|.04614571|
| Valk C |13854/15670|.05664241|.0401156|.964001|.953632|.000624088|.02572027|
| Hat A |16555/18830|.07370941|.0538164|.958536|.931710|.003753006|.26943688|
| Hat B |16448/18830|.07287074|.05316012|.966475|.926476|.003366253|.23262407|
| Hat C |17462/18830|.03202340|.02537770|.980120|.959243|.001279026|.06865210|
C vs B TV -50.81%/-56.05%, held RMSE 2.45x/2.63x lower. Raw false positives/negatives B->C Valk 3044/720->1401/600, Hat2228/355->1198/230. C max weight error .749996/.750072; no exact native closure. C BEST_FIT_MECHANICS Hat step1792 held .001202197 max .05689225, selection on fit only. LATEST C both TV still improving: Valk step512 .0871559,1024 .072381,1536 .0621507,2048 .0566424; Hat .0504258,.0402275,.0342337,.0320234. No guarantee future improvement.
## Causal ablations (same fitted model and LATEST checkpoint)
| condition | Valk TV | Hat TV |
|---|---:|---:|
| C clean |.05664241|.03202340|
| zero vertex latent |.43532234|.26555568|
| rolled vertex latent |.16084185|.08044808|
| replace source mixture with geometry |.25898278|.23614135|
| FP16 stored latent roundtrip |.05664013|.03201494|
| noise abs std .001 to both new latents |.05656485|.03200949|
| zero old FSQ (new latents fixed) |.61620814|.50554496|
| rolled old FSQ (new latents fixed) |.59647572|.79768103|
B zero/roll vertex latent changes TV negligibly. B latent mean channel std vertex/joint Valk .004770/.002746, Hat .006093/.004748; C .706164/.683940 and .596582/.565430. Strong evidence of learned use vs near-collapse/bypass in this B control, not proof all geometry-only encoders fail. All LATEST joint permutation and fixed-context J-1 subset logits exact, FSQ replay exact; B/C saved dual latent replay exact per GPU. Encoder permutation max <=2.1e-7. FP16/noise local robustness not generated latent or end-to-end geometry robustness.
## Independent CPU audit
All four B/C LATEST SKIN, DUAL_LATENTS and atlas hashes match; source factors hashes and W identity, normalized rows, raw/decoded support counts, per-joint metrics, area TV, FP64 source/learned holdout replay verified. CPU_AUDIT SHA256 17dbcbd5b3cafaf6fcb3b30a4b79d756cb944a9eb0b9e521600c58f838597c53. All four point atlases visually inspected, no textured render validation. A reported from GPU only.
| actor/arm | oracle source support LBS RMSE | no overlap | wrong-support share of squared held error | worst 1% share |
|---|---:|---:|---:|---:|
| Valk B |.001161965|2|50.74%|41.06%|
| Valk C |.000395118|1|64.82%|51.18%|
| Hat B |.001609358|1|80.51%|67.78%|
| Hat C |.000751638|0|69.98%|62.92%|
C centered vertex latent effective rank (entropy of normalized squared singular values) 5.20/4.96 of 16, joint 5.62/5.18; nonzero singular values throughout. Not evidence that 4/5 dimensions suffice for precise support. Oracle support uses true mask, not deployable.
LATEST C checkpoint pins for next experiment (not downloaded in this audit): Valk Drive 1jKMAx-o0TH4N0gRvbrNagddFNdF4qZ8L SHA cd1ce918df761ce83ff77ef4a23ac55bd4c4aa47c81bf4e37f846637a6362ace; Hat 1bONmyW7diHWAMl4okAChzPSUGVjV7SgO SHA 32e7130d38ca13e54b9c7bf6fe91dc1c2dd54633cb4f62ece02c0880360ba7f8.
## Recommendation (not implemented)
V129 prioritize continuous V128 C continuation vs controlled optimization partition/latent-only readout diagnostics; preserve full owner baseline, assess source-only dual codec dependence on old H/AXIS/FSQ residual branch and conditioning. Test residual contribution removal and explicit latent-only decode as research, do not assume current residual is standalone. Later quantization/latent generation only after reconstruction convergence, with source-free causal generated latents and unseen actors. Consider structured joint excitation and true CHAIN/PART after representation evidence. Current result uses source W in encoder, same-actor same-clip held frames, independent actor fits and one seed. No shared16, FLOW, actual MIRA owner/trainer/ABI/Factory/Compiler/runtime or production admission.