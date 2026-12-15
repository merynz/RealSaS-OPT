# BUSTED V131 actual local relation audit — 2026-12-15 TRT
PR #779, protocol 59f715d0161ec96a0b2fb701cf6c29f4ec21ac68. Research only, no admission or owner dispatch changes.
Actual run https://drive.google.com/drive/folders/1BYr3ngcroVKHy2hJ_niOTubPjOqfKx_W (20261215T111858963832Z). PASS_V131_RUN_ONLY; eight arms x2048 =16384. RESULTS SHA256 685913d29c9367b4f113634e41eca3a98b612516601e5cef4aa3c7851ccdf0b1 matches STATUS; runner df6957e0527d4332ab0749a07361030cae6b5ae8b9d4d5a0fce8b6c1bbb8a5d2 matches pin and result. C/D legacy hashes unchanged, 16 calibrations each. All LATEST fixed-context permutation and stored latent replay exact, C/D direct standalone replay exact. Native source W encoder still required. 
| Actor/arm LATEST | raw exact | area TV | conditional TV | held RMSE | held max vertex |
|---|---:|---:|---:|---:|---:|
| Valk A |15032/15670|.023771336|.019357234|.000247366514|.013640911|
| Valk B |14980/15670|.023429535|.019108979|.000266865054|.026252781|
| Valk C |13194/15670|.053476177|.036474623|.001010557709|.071403832|
| Valk D |13767/15670|.047733173|.034939792|.000589964036|.035841916|
| Hat A |18565/18830|.012563811|.011527364|.000722514064|.079294265|
| Hat B |18532/18830|.013596680|.012224024|.000833634263|.074378679|
| Hat C |17887/18830|.023368098|.018189466|.001762862924|.174876477|
| Hat D |17363/18830|.026114447|.018496992|.004139232361|.229096818|
A TV vs V130 A -20.15%/-24.25%. B LATEST does not reduce support regressions: A300/122, B314/176. B combined mining+margin intervention, not isolated. D vs C LATEST improves Valk TV ~10.74%, held RMSE ~41.62%, regressed935->411; Hat TV worsens ~11.75%, RMSE ~2.35x, regressions179->661. No uniform bilinear benefit, also +512 params and recalibrated mechanics.
## Fit-only selected checkpoint comparison
| actor/arm BEST_FIT_MECHANICS | step | TV | raw exact | held RMSE | held max vertex |
|---|---:|---:|---:|---:|---:|
| Valk A |2048|.023771336|15032|.000247366514|.013640911|
| Valk B |1920|.022757925|15123|.000224372187|.009320221|
| Valk C |1920|.049431812|13730|.000453768875|.018743775|
| Valk D |1664|.048474789|13527|.000476497319|.029472047|
| Hat A |1536|.013644392|18522|.000539148928|.038597025|
| Hat B |1920|.012215459|18565|.000496515893|.042321971|
| Hat C |1792|.023244264|17680|.001210353226|.074593914|
| Hat D |1664|.022038806|17910|.001394326263|.073976942|
B fit-selected RMSE better both than A fit-selected; Hat max slightly worse. B also BEST_COMBINED_TV at1920 both. No holdout selection. C/D fit-selected favors C in held RMSE both despite D TV improvement. A FP16/noise abs .001 TV near clean, stored codes only; no generated robustness. 
## Independent CPU/visual
Six actual outputs A LATEST both, B BEST_FIT both, Valk D LATEST, Hat C LATEST. Verified source factor and output/latent/atlas hashes, source W identity, normalization, support and joint counts, area TV, FP64 source/learned same-clip holdout replay; atlas images visually inspected, not textured rendering. CPU_AUDIT SHA256 96d62af211e986ebd62ca437684699fffa92dd6544f0726d12d5b16a8cdab06c. Others GPU report only.
| output | oracle support RMSE | no overlap | wrong-support share squared held error | worst1% share |
|---|---:|---:|---:|---:|
| Valk A |.000186213|0|46.30%|45.81%|
| Valk B fit |.000183417|0|35.87%|44.18%|
| Hat A |.000395652|0|71.20%|84.26%|
| Hat B fit |.000367589|0|46.78%|69.41%|
| Valk D |.000351522|0|71.83%|50.84%|
| Hat C |.000586585|0|91.41%|88.29%|
Oracle support is diagnostic, not deployable. B fit Hat max weight error .650238 despite better mean mechanics, three rows max error >=.5; A .529337 and one row >=.5. Valk A max .25. Valk D still two active joints zero recall. 
## Signed-margin audit from actual V130 A and V131 arrays
MARGIN_AUDIT SHA256 b38cfac6ea6789f84ba24c4f8c4257160f95717dda51e383591e843b121655aa. Define minimum per-row signed support logit min_j ((2*1[W>0]-1)*s_vj). All comparisons exact source W. A LATEST regressed rows had warm median margin .271588/.325695 (Valk/Hat), retained-correct median1.452468/2.589993. Of 300/122 regressions, 234/77 had warm margin <.5. Of final 638/265 wrong rows, 399/128 current min margin >=-.25, 540/211 >=-.5. Near-boundary association, no proof of LR cause. B fit regressed159/143, persistent388/122; 138/106 regressions had warm margin <.5. Rows max weight error>=.1 A104/87, B fit92/56. 
## V132 recommendation (not implemented)
Primary combined path. Both actors start V131 B BEST_FIT_MECHANICS step1920 (chosen by fit-only rule, no held selection); compare unchanged continuation, lower LR/annealing preserving optimizer moments, source-label margin-stratified protection emphasizing weak correct rows, and separate fit-error mining. Do not combine untested changes; use same initialization, fit-only objectives, robust/fit selectors. Compare support regression and tails not only TV. C/D standalone research remains open, do not force promotion; D mixed evidence. Quantization/causal generated latents, shared 16, actual MIRA owner/trainer/ABI/Factory/Compiler/runtime and FLOW remain open.
Checkpoint pins (not downloaded in audit): Valk B BEST_FIT 1PpAul5buPzbTjUPTv7ywWQQ2uqM3TSPV SHA 5adfbffe2d7f128f36294ea74afa499b40a8cbe60909a9d820d2be4f24935d7d; Hat B BEST_FIT 17ljsxNW6P3rEacZKfVJcfoNsZZ-iguMw SHA dd475001e44b6762213d2b0e1bb018703f58ad8115c14d959496c7b131969186. Valk A LATEST 1oZdYrTstu63fvu9B3pD9PAngZI86h0ui SHA b68f7af38f8c14059c2ff4e65486602ab40192a241a3bc97061342ec71dcb878; Hat A LATEST 1z3SsYyzIsLKdXaNu5LnX-brqjzQUJ6yB SHA e3da5ee7c03536a73888b058c81e32d65340cfe07fb4d80bacb88d7167d08c55. Valk D LATEST 1HblU7jvCfS3NfzorB4Sv3bLbs3BrKhPw SHA 423097356203515587eec6e8e87d693689d65fd7c4574bc9f57639dd07ba59de; Hat C LATEST 1WTDGqnVltZkTfO0JBbFSUKV2I9p4QPxx SHA 90bddde6922412e2625ea1ad9b84225d5849434d8d6b4abd39c3f3346173c985.