# BUSTED V129 actual continuous readout audit — 2026-12-15 TRT
PR #779; protocol 857841c611e8e7ab4fa8bc26ab8c6f2c75dbae0e. Research only, no production or training admission.
Actual run https://drive.google.com/drive/folders/1IGJSIa__EnDzkaPFDts875PXschRQmaC (20261215T095121235157Z). PASS_V129_RUN_ONLY; six arms x2048, 12288 steps. RESULTS SHA256 a863c94ecda250da6d592931197e27f726a1a8f79b71bd9ef1e8135b2a1fa833 matches STATUS; runner cc4c6b46e3401a9226aa21980b4dbf05741366cf639686654b2a0a7cb29186eb matches pin and result. B/C frozen legacy hashes unchanged. A all 3474253 parameters, B/C 67090 trainable. Same warm V128 C checkpoint, retained optimizer and objective. No held pose selection.
| actor/arm LATEST | raw exact | area TV | conditional TV | held RMSE | held max vertex |
|---|---:|---:|---:|---:|---:|
| Valk A |14479/15670|.038993385|.029674992|.000433873222|.0173857592|
| Valk B |14337/15670|.046289351|.035105862|.000485522484|.0307953155|
| Valk C |286/15670|.905095696|.191454709|.169219021542|1.93330977|
| Hat A |17959/18830|.022582855|.018780649|.000989818307|.0669231664|
| Hat B |18068/18830|.026946729|.023122242|.001250634771|.0865346768|
| Hat C |1390/18830|.464541972|.101374209|.364707383177|2.07784385|
A TV vs V128 C -31.16%/-29.48%; B -18.28%/-15.85%. Hat B improves exact support more than A, but worse TV and mechanics. A max abs weight errors .749996/.75; B .749996/.559758. A rows max error <=1e-4 5719/10885. A BEST_FIT_MECHANICS Valk1920 held .000385364, Hat2048 .000989818; Hat A BEST_COMBINED_TV1920 .0212229 with held .001273613. No selection on held results. C Valk BEST_COMBINED_TV step0 .7938585, Hat step1664 .3185431. C fails standalone under tested conditions; not a capacity impossibility theorem.
## Readout coupling
A LATEST legacy-only TV .35252559/.25108486, dual-only .73805749/.69049746, combined .03899338/.02258286. Branches co-adapt rather than individually learn full target. Zero vertex latent .59249574/.37921876, geometry replacement .31810755/.33002579, zero old FSQ fixed new latents .5717411/.43823358, zero old FSQ re-encode .15946108/.1367442. Ablations are distinct interventions, not equivalent. A stored latent FP16 .03899315/.02258335, abs std .001 noise .03901028/.02257722. All six fixed-context joint permutation/subset and stored latent replay exact on GPU; C direct standalone readout replay exact but wrong reconstruction. Not generated latent robustness.
## New optimization diagnosis
C inherited coefficients from low-error V126 combined readout without re-calibration. First actual batch from RUN_LOG: Valk total71.65664, mean .091333, tail .559711, coefficients546.6109815/27.8353483 => mechanical loss about65.50 (91.4%); Hat total30.51947 mean .203243, tail .964294, coefficients91.2633591/4.78692568 => about23.16 (75.9%). Loss value share not gradient norm; plausible scale mismatch, not proven causal. Warm AdamW moments also correspond to residual task. At LATEST C Valk fallback13089/15670 and overflow504, Hat fallback2412/18830 and overflow2527. C Valk 6 joint latent channels std <.001, Hat none below .001 (one .001456), thus collapse differs by actor. A fallback and overflow zero both. 
## Independent CPU and visual
Four A/C LATEST skin/latent/atlas hashes, pinned source factors, source W identity, exact support and joint counts, normalized rows, FP64 source/learned holdout LBS independently verified. CPU_AUDIT SHA256 c13d815b0d46b94f1ae4dc3abcd40eba2304f0ebaccba1986cb3ca37c8f960b4. Four point pose atlases visually inspected; C severe deformation, not a textured render audit. B reported from actual GPU only.
| output | oracle support LBS RMSE | no overlap | wrong-support share of squared held error | worst1% share |
|---|---:|---:|---:|---:|
| Valk A |.000311568|0|52.60%|44.28%|
| Valk C |.002897646|13013|99.9999%|11.09%|
| Hat A |.000588351|0|66.91%|71.33%|
| Hat C |.004099123|3808|99.9989%|8.25%|
A max per-row weight abs >=.5: 3 Valk,6 Hat; >=.7:1 each; >=.1:345/344. Exact repeated H, H+XYZ and stored vertex latent collisions absent (not evidence against near collisions). A mean vertex/joint channel std Valk .722504/.709175, Hat .609171/.579718; C .250311/.164647, .588453/.507358. A effective rank vertex/joint 5.647/6.096 and 5.977/6.445.
## Next recommended V130 (not implemented)
Preserve A full continuation as primary control and do not discard legacy path. Diagnose standalone bottleneck with frozen V129 A latent tensors, newly initialized explicit readout, exact source weight/support objective first, then calibrated mechanics ramp. Separate frozen-latent probe from encoder-adaptive standalone and gradual legacy handoff; reset AdamW for changed task, measure actual gradient norms before ramp. If fixed latent probe succeeds, residual optimization was a contributor; if not, test capacity/encoding separately. Do not conclude insufficient representation from abrupt residual removal alone. Quantization later, generated hard IDs, shared 16, actual owner/trainer/teacher ABI/Factory/Compiler/runtime and FLOW remain OPEN. Same-actor same-clip held frames only. 
A LATEST checkpoint pins (not fetched in this audit): Valk Drive 185jGJOzE301Jf-z2WolKUZEmgfH705ME SHA 8ed526e810c4542294e7ad9f803861f32eca04437a72696da6d9dbe9b6cf5b1d; Hat Drive 16vRzLYjXHIPGgds72DqK7DOLcj4kcFEM SHA 02934ee2ea59f923a96929c6e0ae7b6ca788c52def0d25d86fb1d1b2ce1428da.